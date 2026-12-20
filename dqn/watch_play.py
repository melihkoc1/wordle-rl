"""
Ajanların Wordle oynayışını terminalde adım adım, renkli karelerle izleme.

Çalıştırma:
    python watch_play.py                          # tüm ajanlar, 3 rastgele test kelimesi
    python watch_play.py --word kebab             # belirli bir kelime
    python watch_play.py --agent expert --n-games 5
    python watch_play.py --agent dqn              # kaydedilmiş DQN modeli gerekir
    python watch_play.py --delay 0                # beklemeden

DQN modeli için önce:  python masked_dqn.py --variants word_features --seeds 0 --save-models
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from baselines import EntropySolver, LetterFrequency, Minimax, RandomConsistent, RuleBasedExpert
from config import RESULTS_DIR, DQNConfig
from masked_dqn import MaskedDQNAgent, word_features
from wordle_env import GREEN, YELLOW, WordleEnv, decode_pattern

DEFAULT_MODEL = RESULTS_DIR / "models" / "dqn_word_features_seed0.pt"

# ANSI renkleri: yeşil / sarı / gri arka plan
_COLORS = {GREEN: "\033[1;97;42m", YELLOW: "\033[1;30;43m", 0: "\033[1;97;100m"}
_RESET = "\033[0m"


def colored_word(word: str, pattern: tuple[int, ...]) -> str:
    """Kelimeyi Wordle kareleri gibi renkli yazar."""
    return " ".join(f"{_COLORS[f]} {ch.upper()} {_RESET}" for ch, f in zip(word, pattern))


def load_dqn(path: Path, env: WordleEnv) -> MaskedDQNAgent:
    """masked_dqn.py --save-models ile kaydedilmiş modeli yükler."""
    state = torch.load(path, map_location="cpu")
    raw = dict(state["cfg"])
    raw["hidden_sizes"] = tuple(raw["hidden_sizes"])
    cfg = DQNConfig(**raw)
    feats = word_features(env.words) if cfg.action_head == "word_features" else None
    agent = MaskedDQNAgent(env.observation_space.shape[0], env.n_words, cfg, action_features=feats)
    agent.load(path)
    agent.name = f"MaskedDQN ({cfg.action_head})"
    return agent


def make_agents(choice: str, env: WordleEnv, model_path: Path, seed: int) -> list:
    factories = {
        "random": lambda: RandomConsistent(seed),
        "frequency": LetterFrequency,
        "entropy": EntropySolver,
        "minimax": Minimax,
        "expert": RuleBasedExpert,
    }
    if choice == "dqn":
        return [load_dqn(model_path, env)]
    if choice != "all":
        return [factories[choice]()]
    agents = [f() for f in factories.values()]
    if model_path.exists():
        agents.append(load_dqn(model_path, env))
    else:
        print(f"(DQN modeli bulunamadı: {os.path.relpath(model_path)} -> DQN atlanıyor)\n")
    return agents


def explain(agent, env: WordleEnv, action: int) -> str:
    """Tahminin kısa açıklaması (uzman sistemde tetiklenen kural)."""
    if isinstance(agent, RuleBasedExpert):
        return agent.last_rule
    if not env.candidates[action]:
        return "tutarsız kelime (bilgi toplamak için)"
    return ""


def watch_game(agent, env: WordleEnv, secret: str, delay: float) -> int:
    """Tek oyunu adım adım gösterir; tahmin sayısını döndürür (çözülemezse 7)."""
    obs, _ = env.reset(options={"secret": secret})
    if hasattr(agent, "reset"):
        agent.reset()
    print(f"\n  \033[1m{agent.name}\033[0m")
    done, info = False, {}
    while not done:
        before = env.n_candidates
        action = agent.act(obs, env)
        note = explain(agent, env, action)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        pattern = decode_pattern(info["pattern"], env.config.word_length)
        line = f"    Tur {env.turn}  {colored_word(env.words[action], pattern)}   aday: {before:>3} -> {env.n_candidates:<3}"
        print(line + (f"  ({note})" if note else ""), flush=True)
        time.sleep(delay)

    if info["solved"]:
        print(f"    \033[32m✔ {env.turn} tahminde çözdü\033[0m")
        return env.turn
    print(f"    \033[31m✘ {env.config.max_turns} tahminde çözemedi\033[0m")
    return env.config.max_turns + 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", default="all",
                        choices=["all", "random", "frequency", "entropy", "minimax", "expert", "dqn"])
    parser.add_argument("--word", help="gizli kelime (words.txt içinden); verilmezse test kümesinden rastgele")
    parser.add_argument("--n-games", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0, help="test kümesi bölmesi ve kelime seçimi")
    parser.add_argument("--delay", type=float, default=0.7, help="tahminler arası bekleme (sn)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()

    env = WordleEnv(split="test", seed=args.seed)
    if args.word:
        if args.word.lower() not in env.word_to_idx:
            sys.exit(f"'{args.word}' words.txt içinde yok.")
        secrets = [args.word.lower()]
    else:
        rng = np.random.default_rng(args.seed)
        picks = rng.choice(env.secret_indices, size=args.n_games, replace=False)
        secrets = [env.words[i] for i in picks]

    if args.agent == "dqn" and not args.model.exists():
        sys.exit(f"DQN modeli yok: {os.path.relpath(args.model)}\nÖnce: python masked_dqn.py --variants word_features "
                 f"--seeds 0 --save-models")
    agents = make_agents(args.agent, env, args.model, args.seed)

    totals = {a.name: [] for a in agents}
    for g, secret in enumerate(secrets, 1):
        print(f"\n\033[1m═══ Oyun {g}/{len(secrets)} · gizli kelime: {secret.upper()} ═══\033[0m")
        for agent in agents:
            totals[agent.name].append(watch_game(agent, env, secret, args.delay))

    if len(secrets) > 1 or len(agents) > 1:
        print("\n\033[1mÖzet (ortalama tahmin, çözülemeyen = 7)\033[0m")
        for name, gs in totals.items():
            print(f"  {name:<28} {np.mean(gs):.2f}   {gs}")


if __name__ == "__main__":
    main()
