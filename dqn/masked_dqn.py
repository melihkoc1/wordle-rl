"""
Aksiyon maskeli Dueling Double DQN (saf PyTorch).

SB3'ün DQN'i aksiyon maskelemeyi desteklemediği için kendi uygulamamız:
    ReplayBuffer     : (s, a, r, s', done, mask(s')) saklar
    QNetwork         : ortak gövde (256-256) + ayrı Value / Advantage kafaları (dueling)
    MaskedDQNAgent   : epsilon-greedy (rastgele seçim de sadece geçerli aksiyonlardan),
                       Double DQN hedefi, Huber loss, Adam, gradient clipping,
                       soft (tau) veya periyodik (hard) hedef ağ güncellemesi
    train()          : tek seed / tek varyant eğitimi + öğrenme eğrisi kaydı

Ablation (config.DQN_ABLATIONS): full, no_double, no_dueling  -> 3 çalıştırma x 5 seed.

Öğrenme eğrisi CSV formatı (PPO ile ortak; plot_curves.py ikisini aynı grafiğe çizer):
    algo, variant, seed, timesteps, episodes, train_reward_mean,
    eval_mean_reward, eval_mean_guesses, eval_solve_rate, eval_worst_guesses, epsilon, wall_time
  - x ekseni: timesteps (ortam adımı)
  - eval_*  : her eval_freq adımda evaluate(agent, WordleEnv(split="test", seed=seed)) sonucu
  PPO tarafı aynı sütunları bir SB3 callback'inde `append_curve_rows()` ile yazabilir
  (algo="MaskablePPO", diğer sütunlar aynı anlamda; epsilon boş bırakılabilir).

Çalıştırma:
    python masked_dqn.py                                   # 3 varyant x 5 seed
    python masked_dqn.py --variants full --seeds 0 --timesteps 10000
    python masked_dqn.py --workers 8                       # çalıştırmaları paralel yap
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (DQN_ABLATIONS, DQN_CONFIG, DQN_EXTRA_VARIANTS, ENV_CONFIG, RESULTS_DIR, SEEDS,
                    DQNConfig, EnvConfig)
from run_baselines import save_csv
from wordle_env import WordleEnv, evaluate

CURVE_FIELDS = [
    "algo", "variant", "seed", "timesteps", "episodes", "train_reward_mean",
    "eval_mean_reward", "eval_mean_guesses", "eval_solve_rate", "eval_worst_guesses",
    "epsilon", "wall_time",
]
CURVES_DIR = RESULTS_DIR / "curves"
ALL_VARIANTS = {**DQN_ABLATIONS, **DQN_EXTRA_VARIANTS}


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """Sabit kapasiteli dairesel deney belleği (NumPy dizileri).

    next_mask: s' durumunda geçerli aksiyonlar. Hedef hesaplanırken
    geçersiz aksiyonların Q değeri -inf yapılır, böylece max/argmax sadece
    tutarlı kelimeler arasından alınır.
    """

    def __init__(self, capacity: int, obs_dim: int, n_actions: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=bool)
        self.next_masks = np.zeros((capacity, n_actions), dtype=bool)
        self.pos = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, done, next_mask) -> None:
        i = self.pos
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.dones[i] = done
        # Güvenlik: tamamen boş maske -inf satırı (NaN) üretmesin
        self.next_masks[i] = next_mask if next_mask.any() else True
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator, device: torch.device) -> dict[str, torch.Tensor]:
        idx = rng.integers(0, self.size, size=batch_size)

        def t(x):
            return torch.as_tensor(x[idx], device=device)

        return {
            "obs": t(self.obs), "actions": t(self.actions), "rewards": t(self.rewards),
            "next_obs": t(self.next_obs), "dones": t(self.dones), "next_masks": t(self.next_masks),
        }

    def __len__(self) -> int:
        return self.size


# ---------------------------------------------------------------------------
# Q ağı
# ---------------------------------------------------------------------------

def word_features(words: list[str]) -> np.ndarray:
    """Her kelime için sabit harf özellikleri (N, 5*26 + 26 = 156).

    [pozisyonel one-hot (5x26) | harf içeriyor mu (26)]
    Kelime indeksi yerine bu özellikler kullanılınca, eğitimde hiç gizli kelime
    olmamış (test) kelimeler de benzer harfli kelimelerden öğrenilen değeri paylaşır.
    """
    L = len(words[0])
    feats = np.zeros((len(words), L * 26 + 26), dtype=np.float32)
    for i, w in enumerate(words):
        for k, ch in enumerate(w):
            c = ord(ch) - ord("a")
            feats[i, k * 26 + c] = 1.0
            feats[i, L * 26 + c] = 1.0
    return feats


class QNetwork(nn.Module):
    """MLP Q ağı. dueling=True ise Q(s,a) = V(s) + A(s,a) - mean_a A(s,a).

    Ortalama tüm aksiyonlar üzerinden alınır (Wang ve ark., 2016); maske
    yalnızca aksiyon seçiminde ve hedef hesaplamada uygulanır.

    Aksiyon kafası iki türlüdür:
      action_features=None : her aksiyon için ayrı çıkış (Linear(gövde, N))
      action_features=X    : çift kule; durum kulesi φ(s) ∈ R^d, kelime kulesi
                             ψ(a) = MLP(X[a]) ∈ R^d, skor(s, a) = <φ(s), ψ(a)>
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes=(256, 256), dueling: bool = True,
                 action_features: np.ndarray | None = None, embed_dim: int = 64) -> None:
        super().__init__()
        self.dueling = dueling

        layers, in_dim = [], obs_dim
        for h in hidden_sizes:                      # ortak gövde
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        self.body = nn.Sequential(*layers)

        if action_features is None:
            self.word_feats = None
            # Katman oluşturma sırası başlangıç ağırlıklarını (dolayısıyla seed'li
            # sonuçları) belirler; results/ altındaki ablation bu sırayla üretildi.
            if dueling:
                self.value_head = nn.Linear(in_dim, 1)
            self.action_head = nn.Linear(in_dim, n_actions)
        else:
            # Kelime özellikleri sabit bir buffer (state_dict ile kaydedilir, eğitilmez)
            self.register_buffer("word_feats", torch.as_tensor(action_features, dtype=torch.float32))
            self.state_proj = nn.Linear(in_dim, embed_dim)
            self.word_tower = nn.Sequential(
                nn.Linear(action_features.shape[1], 128), nn.ReLU(), nn.Linear(128, embed_dim)
            )
            if dueling:
                self.value_head = nn.Linear(in_dim, 1)

    def action_scores(self, z: torch.Tensor) -> torch.Tensor:
        """Her aksiyon için skor (dueling'de avantaj, değilse doğrudan Q): (B, A)."""
        if self.word_feats is None:
            return self.action_head(z)
        return self.state_proj(z) @ self.word_tower(self.word_feats).T

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        z = self.body(obs)
        scores = self.action_scores(z)                      # (B, A)
        if not self.dueling:
            return scores
        value = self.value_head(z)                          # (B, 1)
        return value + scores - scores.mean(dim=1, keepdim=True)


# ---------------------------------------------------------------------------
# Ajan
# ---------------------------------------------------------------------------

class MaskedDQNAgent:
    """Maskeli (Double/Dueling) DQN ajanı.

    act(obs, env) metodu evaluate() arayüzüne uyar (açgözlü, maskeli).
    """

    name = "MaskedDQN"

    def __init__(self, obs_dim: int, n_actions: int, cfg: DQNConfig = DQN_CONFIG,
                 device: str | torch.device = "cpu", seed: int = 0,
                 action_features: np.ndarray | None = None) -> None:
        self.cfg = cfg
        self.n_actions = n_actions
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

        def make_net() -> QNetwork:
            return QNetwork(obs_dim, n_actions, cfg.hidden_sizes, cfg.dueling,
                            action_features, cfg.action_embed_dim).to(self.device)

        self.online = make_net()
        self.target = make_net()
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.learning_rate)

    # ----- aksiyon seçimi ------------------------------------------------

    @torch.no_grad()
    def greedy_action(self, obs: np.ndarray, mask: np.ndarray) -> int:
        """Geçerli aksiyonlar arasında en yüksek Q değerli aksiyon."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        q = self.online(obs_t).squeeze(0)
        q = q.masked_fill(~torch.as_tensor(mask, device=self.device), float("-inf"))
        return int(q.argmax().item())

    def select_action(self, obs: np.ndarray, mask: np.ndarray, epsilon: float) -> int:
        """Epsilon-greedy; keşif adımında da SADECE geçerli aksiyonlardan rastgele seçer."""
        if self.rng.random() < epsilon:
            return int(self.rng.choice(np.flatnonzero(mask)))
        return self.greedy_action(obs, mask)

    def act(self, obs: np.ndarray, env: WordleEnv) -> int:
        """evaluate() arayüzü: açgözlü, maskeli politika."""
        return self.greedy_action(obs, env.action_masks())

    # ----- öğrenme -------------------------------------------------------

    def compute_targets(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """TD hedefi: r + gamma * Q_target(s', a*), geçersiz aksiyonlar -inf.

        Double DQN : a* = argmax_a Q_online(s', a)   (seçim online, değer hedef ağdan)
        Vanilla    : max_a Q_target(s', a)
        """
        with torch.no_grad():
            invalid = ~batch["next_masks"]
            next_q_target = self.target(batch["next_obs"]).masked_fill(invalid, float("-inf"))
            if self.cfg.double:
                next_q_online = self.online(batch["next_obs"]).masked_fill(invalid, float("-inf"))
                next_actions = next_q_online.argmax(dim=1, keepdim=True)
                next_value = next_q_target.gather(1, next_actions).squeeze(1)
            else:
                next_value = next_q_target.max(dim=1).values
            # Terminal durumlarda bootstrap yok (ve -inf*0 = NaN riskini önler)
            next_value = torch.where(batch["dones"], torch.zeros_like(next_value), next_value)
            return batch["rewards"] + self.cfg.gamma * next_value

    def update(self, batch: dict[str, torch.Tensor]) -> float:
        """Tek gradyan adımı: Huber loss + Adam + gradient clipping."""
        targets = self.compute_targets(batch)
        q_taken = self.online(batch["obs"]).gather(1, batch["actions"].unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q_taken, targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()
        return float(loss.item())

    def update_target(self, step: int) -> None:
        """Soft: θ' ← τθ + (1-τ)θ'  her çağrıda.  Hard: her target_update_interval adımda kopya."""
        if self.cfg.target_update == "soft":
            with torch.no_grad():
                for p_t, p in zip(self.target.parameters(), self.online.parameters()):
                    p_t.mul_(1.0 - self.cfg.tau).add_(p, alpha=self.cfg.tau)
        elif step % self.cfg.target_update_interval == 0:
            self.target.load_state_dict(self.online.state_dict())

    # ----- kaydetme ------------------------------------------------------

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"online": self.online.state_dict(), "cfg": dataclasses.asdict(self.cfg)}, path)

    def load(self, path: Path) -> None:
        state = torch.load(path, map_location=self.device)
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["online"])


# ---------------------------------------------------------------------------
# Eğitim döngüsü
# ---------------------------------------------------------------------------

def linear_epsilon(step: int, cfg: DQNConfig) -> float:
    """eps_start -> eps_end, toplam adımların eps_decay_fraction kadarında doğrusal."""
    decay_steps = max(1, int(cfg.eps_decay_fraction * cfg.total_timesteps))
    frac = min(1.0, step / decay_steps)
    return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def append_curve_rows(path: Path, rows: list[dict]) -> None:
    """Öğrenme eğrisi satırlarını ortak CSV formatında yazar (PPO tarafı da kullanabilir)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CURVE_FIELDS)
        if new_file:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in CURVE_FIELDS})


def train(seed: int, variant: str = "full", cfg: DQNConfig = DQN_CONFIG,
          env_cfg: EnvConfig = ENV_CONFIG, device: str = "cpu",
          verbose: bool = True) -> tuple[MaskedDQNAgent, list[dict], dict]:
    """Tek bir (varyant, seed) eğitimi.

    Dönüş: (ajan, öğrenme eğrisi satırları, test kümesindeki son değerlendirme)
    """
    set_global_seed(seed)
    train_env = WordleEnv(env_cfg, split="train", seed=seed)
    eval_env = WordleEnv(env_cfg, split="test", seed=seed)
    obs_dim = train_env.observation_space.shape[0]
    if cfg.action_head not in ("index", "word_features"):
        raise ValueError(f"Bilinmeyen action_head: {cfg.action_head!r}")
    feats = word_features(train_env.words) if cfg.action_head == "word_features" else None
    agent = MaskedDQNAgent(obs_dim, train_env.n_words, cfg, device=device, seed=seed, action_features=feats)
    buffer = ReplayBuffer(cfg.buffer_size, obs_dim, train_env.n_words)
    sample_rng = np.random.default_rng(seed + 10_000)

    curve: list[dict] = []
    recent_rewards: deque[float] = deque(maxlen=100)
    episodes, ep_reward = 0, 0.0
    start_time = time.perf_counter()

    def log_eval(step: int, epsilon: float) -> None:
        m = evaluate(agent, eval_env, n_episodes=cfg.n_eval_episodes, seed=seed)
        curve.append({
            "algo": "MaskedDQN", "variant": variant, "seed": seed, "timesteps": step,
            "episodes": episodes,
            "train_reward_mean": round(float(np.mean(recent_rewards)), 4) if recent_rewards else "",
            "eval_mean_reward": round(m["mean_reward"], 4),
            "eval_mean_guesses": round(m["mean_guesses"], 4),
            "eval_solve_rate": round(m["solve_rate"], 4),
            "eval_worst_guesses": m["worst_guesses"],
            "epsilon": round(epsilon, 4),
            "wall_time": round(time.perf_counter() - start_time, 2),
        })
        if verbose:
            r = curve[-1]
            print(f"[{variant} s{seed}] adım {step:>6}  eps={epsilon:.2f}  "
                  f"eğitim ödülü={r['train_reward_mean'] or '-':>7}  test ort.tahmin={r['eval_mean_guesses']:.3f}  "
                  f"çözme={r['eval_solve_rate']:.3f}", flush=True)

    log_eval(0, cfg.eps_start)  # eğitimsiz başlangıç noktası
    obs, _ = train_env.reset(seed=seed)
    mask = train_env.action_masks()

    for step in range(1, cfg.total_timesteps + 1):
        epsilon = linear_epsilon(step, cfg)
        action = agent.select_action(obs, mask, epsilon)
        next_obs, reward, terminated, truncated, _ = train_env.step(action)
        next_mask = train_env.action_masks()
        buffer.add(obs, action, reward, next_obs, terminated, next_mask)
        ep_reward += reward

        if terminated or truncated:
            recent_rewards.append(ep_reward)
            episodes, ep_reward = episodes + 1, 0.0
            obs, _ = train_env.reset()
            mask = train_env.action_masks()
        else:
            obs, mask = next_obs, next_mask

        # Öğrenme ve hedef ağ güncellemesi
        if step >= cfg.learning_starts and step % cfg.train_freq == 0:
            for _ in range(cfg.gradient_steps):
                agent.update(buffer.sample(cfg.batch_size, sample_rng, agent.device))
            agent.update_target(step)

        if step % cfg.eval_freq == 0 or step == cfg.total_timesteps:
            if not curve or curve[-1]["timesteps"] != step:
                log_eval(step, epsilon)

    final = evaluate(agent, eval_env, n_episodes=None, seed=seed)
    return agent, curve, final


# ---------------------------------------------------------------------------
# Deney koşucusu (ablation x seed)
# ---------------------------------------------------------------------------

def _run_one(job: tuple) -> tuple[list[dict], dict]:
    """Paralel çalıştırma için tek iş: (variant, seed, cfg, device, save_models)."""
    variant, seed, cfg, device, save_models = job
    torch.set_num_threads(1)  # küçük ağ: süreç başına tek thread daha verimli
    start = time.perf_counter()
    agent, curve, final = train(seed, variant, cfg, device=device)
    if save_models:
        agent.save(RESULTS_DIR / "models" / f"dqn_{variant}_seed{seed}.pt")
    final_row = {"agent": f"MaskedDQN-{variant}", "seed": seed, **final,
                 "seconds": round(time.perf_counter() - start, 1)}
    print(f"==> {variant} seed={seed}: ort.tahmin={final['mean_guesses']:.3f}  "
          f"çözme={final['solve_rate']:.3f}  en kötü={final['worst_guesses']}", flush=True)
    return curve, final_row


def run_experiments(variants: list[str], seeds: list[int], base_cfg: DQNConfig,
                    device: str = "cpu", workers: int = 1, save_models: bool = False) -> None:
    jobs = [(v, s, dataclasses.replace(base_cfg, **ALL_VARIANTS[v]), device, save_models)
            for v in variants for s in seeds]

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_run_one, jobs))
    else:
        results = [_run_one(job) for job in jobs]

    # Her çalıştırmanın eğrisi ayrı dosyaya (aynı varyant+seed varsa üzerine yazılır)
    for (variant, seed, *_), (curve, _) in zip(jobs, results):
        per_run = CURVES_DIR / f"dqn_{variant}_seed{seed}.csv"
        if per_run.exists():
            per_run.unlink()
        append_curve_rows(per_run, curve)

    # Birleşik eğri dosyası: curves/ altındaki TÜM DQN çalıştırmalarından yeniden oluşturulur,
    # böylece sadece bir varyantı tekrar çalıştırmak diğerlerinin sonuçlarını silmez.
    combined = RESULTS_DIR / "dqn_learning_curves.csv"
    if combined.exists():
        combined.unlink()
    for path in sorted(CURVES_DIR.glob("dqn_*.csv")):
        with open(path, encoding="utf-8") as f:
            append_curve_rows(combined, list(csv.DictReader(f)))

    # Son sonuçlar: önceki satırlarla birleştir, aynı (ajan, seed) satırını güncelle
    final_path = RESULTS_DIR / "dqn_final.csv"
    new_rows = [row for _, row in results]
    new_keys = {(r["agent"], str(r["seed"])) for r in new_rows}
    old_rows = []
    if final_path.exists():
        with open(final_path, encoding="utf-8") as f:
            old_rows = [r for r in csv.DictReader(f) if (r["agent"], r["seed"]) not in new_keys]
    save_csv(old_rows + new_rows, final_path)   # baselines.csv ile aynı sütunlar
    print_summary(new_rows)
    print(f"\nKaydedildi: {os.path.relpath(combined)}, {os.path.relpath(CURVES_DIR)}/, "
          f"{os.path.relpath(RESULTS_DIR / 'dqn_final.csv')}")


def print_summary(rows: list[dict]) -> None:
    print("\nAblation özeti (test kümesi, seed'ler üzerinden ortalama ± std)")
    print(f"{'Varyant':<22} {'Ort. tahmin':>15} {'Çözme oranı':>15} {'En kötü':>8}")
    for name in dict.fromkeys(r["agent"] for r in rows):
        sub = [r for r in rows if r["agent"] == name]
        g = np.array([r["mean_guesses"] for r in sub])
        s = np.array([r["solve_rate"] for r in sub])
        print(f"{name:<22} {g.mean():>8.3f} ± {g.std():.3f} {s.mean():>8.3f} ± {s.std():.3f} "
              f"{max(r['worst_guesses'] for r in sub):>8}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", default=list(DQN_ABLATIONS), choices=list(ALL_VARIANTS),
                        help="varsayılan: 3 ablation varyantı; ek deney için: --variants word_features")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--timesteps", type=int, default=None, help="config'teki total_timesteps'i ezer")
    parser.add_argument("--eval-freq", type=int, default=None, help="config'teki eval_freq'i ezer")
    parser.add_argument("--target-update", choices=["soft", "hard"], default=None)
    parser.add_argument("--device", default="cpu", help="cpu / cuda")
    parser.add_argument("--workers", type=int, default=1, help="paralel süreç sayısı")
    parser.add_argument("--save-models", action="store_true", help="results/models/ altına ağırlıkları kaydet")
    args = parser.parse_args()

    overrides = {k: v for k, v in {"total_timesteps": args.timesteps, "eval_freq": args.eval_freq,
                                   "target_update": args.target_update}.items() if v is not None}
    cfg = dataclasses.replace(DQN_CONFIG, **overrides)
    run_experiments(args.variants, args.seeds, cfg, args.device, args.workers, args.save_models)


if __name__ == "__main__":
    main()
