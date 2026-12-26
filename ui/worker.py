"""Tek bir algoritmayı kendi branch'inin koduyla çalıştıran alt süreç.

Branch'lerdeki wordle_env.py / baselines.py aynı adı taşıyıp farklı içerik barındırdığı için
her algoritma ayrı süreçte, yalnızca kendi worktree'si sys.path'te olacak şekilde çalışır.

Protokol: stdin'den satır başına bir JSON istek, stdout'a satır başına bir JSON yanıt.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TREES = ROOT / ".worktrees"


class Runner:
    """Algoritmalara ortak kısım: ortam kurma, oyun oynatma, test kümesini değerlendirme."""
    folder = ""

    def __init__(self):
        self.path = TREES / self.folder
        os.chdir(self.path)                    # config.json / words.txt göreli okunuyor
        sys.path.insert(0, str(self.path))
        self.envs, self.agents = {}, {}

    # --- branch'e göre değişen parçalar
    def make_env(self, seed):
        from wordle_env import EnvConfig, WordleEnv
        return WordleEnv(config=EnvConfig.from_json("config.json"), split="test", seed=seed)

    def test_pool(self, env):
        return env.test_indices

    def pattern(self, info):
        return [int(x) for x in info["pattern"]]

    def load(self, seed, env):
        raise NotImplementedError

    def choose(self, agent, obs, env):
        """-> (aksiyon, kullanıcıya gösterilecek kısa açıklama)"""
        raise NotImplementedError

    # --- ortak
    def get(self, seed):
        if seed not in self.agents:
            self.envs[seed] = self.make_env(seed)
            self.agents[seed] = self.load(seed, self.envs[seed])
        return self.envs[seed], self.agents[seed]

    def play(self, env, agent, secret):
        obs, _ = env.reset(options={"secret": int(secret)})
        steps, done, info = [], False, {}
        while not done:
            before = env.n_candidates
            action, note = self.choose(agent, obs, env)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
            steps.append({"word": env.words[action], "pattern": self.pattern(info),
                          "before": before, "after": env.n_candidates, "note": note})
        return {"secret": env.words[int(secret)], "solved": bool(info["solved"]), "steps": steps}

    def handle(self, req):
        env, agent = self.get(int(req.get("seed", 0)))
        pool = self.test_pool(env)
        if req["cmd"] == "words":
            return {"words": sorted(env.words)}
        if req["cmd"] == "play":
            word = (req.get("word") or "").strip().lower()
            if not word:
                secret = int(np.random.default_rng().choice(pool))
            elif word in env.words:
                secret = env.words.index(word)
            else:
                return {"error": f"“{word}” bu algoritmanın {env.n_words} kelimelik listesinde yok."}
            return {**self.play(env, agent, secret), "in_test": secret in set(pool.tolist())}
        if req["cmd"] == "evaluate":
            max_turns = env.config.max_turns
            dist = [0] * (max_turns + 1)       # son eleman: çözülemeyenler
            for s in pool:
                g = self.play(env, agent, s)
                dist[len(g["steps"]) - 1 if g["solved"] else max_turns] += 1
            n = sum(dist)
            return {"n": n, "dist": dist, "solve_rate": 1 - dist[-1] / n,
                    "mean": sum((i + 1) * c for i, c in enumerate(dist)) / n}
        return {"error": "Bilinmeyen komut"}


class QLearning(Runner):
    folder = "q-learning"

    def load(self, seed, env):
        """Branch'teki results/q_policy.csv dosyasından Q tablosunu geri kurar."""
        from meta_controller import MetaControllerAgent
        agent = MetaControllerAgent(seed=seed)
        with open("results/q_policy.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                state = (r["aday_kovasi"], int(r["tur"]), int(r["bilinen_yesil"]))
                q = dict(p.split(":") for p in r["q_degerleri"].split(", "))
                agent.q_table[state] = np.array([float(q[n]) for n in agent.STRATEGY_NAMES])
        return agent

    def choose(self, agent, obs, env):
        state = agent.get_state(obs, env)
        known = state in agent.q_table
        i = agent.select_strategy_idx(state, explore=False)
        note = f"Strateji: {agent.STRATEGY_NAMES[i]}"
        note += f" (Q={agent.q_table[state][i]:.2f})" if known else " (eğitimde görülmemiş durum, rastgele)"
        action = agent.strategies[i].act(obs, env)
        if not known:
            del agent.q_table[state]           # defaultdict'in eklediği sıfır satırı tabloyu kirletmesin
        return int(action), note


class DQN(Runner):
    folder = "masked-dqn/dqn"

    def make_env(self, seed):
        from wordle_env import WordleEnv
        return WordleEnv(split="test", seed=seed)

    def test_pool(self, env):
        return env.secret_indices

    def pattern(self, info):
        from wordle_env import decode_pattern
        return list(decode_pattern(info["pattern"]))

    def load(self, seed, env):
        from watch_play import load_dqn
        return load_dqn(ROOT / "ui" / "models" / f"dqn_word_features_seed{seed}.pt", env)

    def choose(self, agent, obs, env):
        import torch
        action = agent.act(obs, env)
        with torch.no_grad():
            q = agent.online(torch.as_tensor(obs, dtype=torch.float32)[None])[0, action]
        return action, f"Q değeri: {float(q):.2f}"


class PPO(Runner):
    """MaskablePPO modelleri için ortak: seçilen kelimenin politika olasılığını gösterir."""

    def features(self, agent, obs, env):
        return obs

    def choose(self, agent, obs, env):
        import torch
        action = agent.act(obs, env)
        policy = agent.model.policy
        x, _ = policy.obs_to_tensor(self.features(agent, obs, env))
        with torch.no_grad():
            p = policy.get_distribution(x, action_masks=env.action_masks()).distribution.probs[0, action]
        return action, f"Olasılık: %{100 * float(p):.1f}"


class MaskPPO(PPO):
    folder = "maskppo"

    def load(self, seed, env):
        from sb3_contrib import MaskablePPO
        from train_maskable_ppo import RichPPOAgent
        path = ROOT / "runs" / "mask1_ent0.01" / f"seed_{seed}" / "best_model.zip"
        return RichPPOAgent(MaskablePPO.load(path, device="cpu"))

    def features(self, agent, obs, env):
        from train_maskable_ppo import build_rich_obs
        return build_rich_obs(env, agent._get_pres(env))


class BCPPO(PPO):
    folder = "behavior-cloning"

    def load(self, seed, env):
        from sb3_contrib import MaskablePPO
        from wordle_env import ModelAgent
        return ModelAgent(MaskablePPO.load(f"results/bc_ppo_models/bc_ppo_seed{seed}.zip", device="cpu"))


RUNNERS = {"qlearning": QLearning, "dqn": DQN, "maskppo": MaskPPO, "bcppo": BCPPO}


def main():
    # Kütüphanelerin print'leri protokolü bozmasın: gerçek stdout'u ayır, gerisini stderr'e yönlendir
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    runner = RUNNERS[sys.argv[1]]()
    if "torch" in sys.modules or sys.argv[1] != "qlearning":
        import torch
        torch.set_num_threads(1)
    for line in sys.stdin:
        try:
            res = runner.handle(json.loads(line))
        except Exception as e:  # hata arayüzde görünsün, süreç yaşamaya devam etsin
            import traceback
            traceback.print_exc()
            res = {"error": f"{type(e).__name__}: {e}"}
        out.write(json.dumps(res, ensure_ascii=False) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
