"""
Ortak formattaki öğrenme eğrisi CSV'lerini (DQN, PPO, ...) aynı grafiğe çizer.

Her (algo, variant) için seed'ler üzerinden ortalama ± std gösterilir; x ekseni timesteps.
Baseline'lar (results/baselines.csv) yatay kesikli çizgi olarak eklenir.

Çalıştırma:
    python plot_curves.py                                   # results/curves/*.csv
    python plot_curves.py results/curves/*.csv results/ppo_curves/*.csv
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from config import RESULTS_DIR  # noqa: E402

METRICS = [("eval_mean_guesses", "Test: ortalama tahmin (↓)"), ("eval_solve_rate", "Test: çözme oranı (↑)")]
BASELINES_TO_SHOW = ["RandomConsistent", "EntropySolver"]


def read_rows(paths: list[Path]) -> list[dict]:
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    return rows


def aggregate(rows: list[dict], metric: str) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """{etiket: (timesteps, ortalama, std)} -- seed'ler aynı timesteps noktalarında birleşir."""
    by_label: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get(metric, "") == "":
            continue
        label = f"{r['algo']} ({r['variant']})" if r.get("variant") else r["algo"]
        by_label[label][int(float(r["timesteps"]))].append(float(r[metric]))
    out = {}
    for label, points in by_label.items():
        ts = np.array(sorted(points))
        out[label] = (ts, np.array([np.mean(points[t]) for t in ts]), np.array([np.std(points[t]) for t in ts]))
    return out


def baseline_levels(path: Path) -> dict[str, dict[str, float]]:
    """baselines.csv'den ajan başına ortalama metrikler (eğri metrik adlarıyla)."""
    if not path.exists():
        return {}
    rows = read_rows([path])
    levels = {}
    for name in BASELINES_TO_SHOW:
        sub = [r for r in rows if r["agent"] == name]
        if sub:
            levels[name] = {
                "eval_mean_guesses": float(np.mean([float(r["mean_guesses"]) for r in sub])),
                "eval_solve_rate": float(np.mean([float(r["solve_rate"]) for r in sub])),
            }
    return levels


def plot(rows: list[dict], baselines: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, len(METRICS), figsize=(12, 4.5))
    for ax, (metric, title) in zip(axes, METRICS):
        for label, (ts, mean, std) in aggregate(rows, metric).items():
            line, = ax.plot(ts, mean, label=label, linewidth=2)
            ax.fill_between(ts, mean - std, mean + std, color=line.get_color(), alpha=0.15, linewidth=0)
        for name, vals in baselines.items():
            ax.axhline(vals[metric], linestyle="--", linewidth=1, color="gray")
            ax.annotate(name, xy=(1, vals[metric]), xycoords=("axes fraction", "data"),
                        ha="right", va="bottom", fontsize=8, color="gray")
        ax.set_title(title)
        ax.set_xlabel("timesteps")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Kaydedildi: {os.path.relpath(out)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="*", type=Path, help="eğri CSV'leri (varsayılan: results/curves/*.csv)")
    parser.add_argument("--baselines", type=Path, default=RESULTS_DIR / "baselines.csv")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "learning_curves.png")
    args = parser.parse_args()

    paths = args.csv or sorted((RESULTS_DIR / "curves").glob("*.csv"))
    if not paths:
        raise SystemExit("Eğri CSV'si bulunamadı; önce masked_dqn.py çalıştırın.")
    plot(read_rows(paths), baseline_levels(args.baselines), args.out)


if __name__ == "__main__":
    main()
