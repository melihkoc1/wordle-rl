"""
Tüm baseline ajanlarını 5 seed üzerinde değerlendirir ve sonuçları kaydeder.

Çalıştırma:
    python run_baselines.py                      # 5 seed, tüm test kelimeleri
    python run_baselines.py --seeds 0 1 --n-episodes 50

Çıktı: results/baselines.csv  (her satır = bir ajan x bir seed)
Her seed farklı bir %80/%20 eğitim/test bölmesi demektir; DQN/PPO aynı seed'lerle
aynı test kümesinde değerlendirildiği için sonuçlar doğrudan karşılaştırılabilir.
"""

from __future__ import annotations

import argparse
import os
import csv
import time
from pathlib import Path

import numpy as np

from baselines import make_baselines
from config import ENV_CONFIG, RESULTS_DIR, SEEDS
from wordle_env import WordleEnv, evaluate

CSV_FIELDS = ["agent", "seed", "mean_guesses", "solve_rate", "worst_guesses",
              "mean_reward", "n_episodes", "seconds"]


def run(seeds: list[int], n_episodes: int | None, split: str) -> list[dict]:
    """Her seed ve her ajan için evaluate() çalıştırır, satır listesi döndürür."""
    rows = []
    for seed in seeds:
        env = WordleEnv(ENV_CONFIG, split=split, seed=seed)
        for agent in make_baselines(seed):
            start = time.perf_counter()
            metrics = evaluate(agent, env, n_episodes=n_episodes, seed=seed)
            elapsed = time.perf_counter() - start
            row = {"agent": agent.name, "seed": seed, **metrics, "seconds": round(elapsed, 2)}
            rows.append(row)
            print(f"seed={seed}  {agent.name:<17} ort.tahmin={metrics['mean_guesses']:.3f}  "
                  f"çözme={metrics['solve_rate']:.3f}  en kötü={metrics['worst_guesses']}  ({elapsed:.1f}s)")
    return rows


def save_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in CSV_FIELDS})


def print_summary(rows: list[dict]) -> None:
    """Seed'ler üzerinden ortalama ± standart sapma tablosu."""
    print("\nÖzet (seed'ler üzerinden ortalama ± std)")
    print(f"{'Ajan':<17} {'Ort. tahmin':>15} {'Çözme oranı':>15} {'En kötü':>8}")
    for name in dict.fromkeys(r["agent"] for r in rows):
        sub = [r for r in rows if r["agent"] == name]
        g = np.array([r["mean_guesses"] for r in sub])
        s = np.array([r["solve_rate"] for r in sub])
        w = max(r["worst_guesses"] for r in sub)
        print(f"{name:<17} {g.mean():>8.3f} ± {g.std():.3f} {s.mean():>8.3f} ± {s.std():.3f} {w:>8}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--n-episodes", type=int, default=None,
                        help="seed başına oyun sayısı (varsayılan: test kümesindeki tüm kelimeler)")
    parser.add_argument("--split", default="test", choices=["train", "test", "all"])
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "baselines.csv")
    args = parser.parse_args()

    rows = run(args.seeds, args.n_episodes, args.split)
    save_csv(rows, args.out)
    print_summary(rows)
    print(f"\nKaydedildi: {os.path.relpath(args.out)}")


if __name__ == "__main__":
    main()
