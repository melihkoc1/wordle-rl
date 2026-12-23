"""
run_baselines.py
================
Tüm baseline ajanları 5 seed üzerinde evaluate() ile karşılaştırır.

Her seed için: eğitim/test bölünmesi o seed'e göre yapılır, ajanlar TEST kümesindeki
gizli kelimelerle değerlendirilir. Sonuçlar results/baselines.csv (seed başına satır) ve
results/baselines_summary.csv (ajan başına ortalama ± std) dosyalarına yazılır.

Kullanım:
    python run_baselines.py [--seeds 0 1 2 3 4] [--episodes 200] [--config config.json]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from baselines import default_agents
from wordle_env import EnvConfig, WordleEnv, evaluate

# Özetlenecek değerlendirme metrikleri
METRICS = ["mean_guesses", "solve_rate", "worst_case", "mean_reward"]


def run(config: EnvConfig, seeds: list[int], episodes: int, split: str) -> list[dict]:
    """Her (seed, ajan) çifti için evaluate() sonucunu satır sözlüğü olarak döndürür."""
    rows = []
    for seed in seeds:
        env = WordleEnv(config=config, split=split, seed=seed)
        for agent in default_agents(seed):
            res = evaluate(agent, env, n_episodes=episodes, seed=seed)
            rows.append({"agent": agent.name, "seed": seed, "split": split, **res})
            print(f"  seed={seed} {agent.name:<17} guesses={res['mean_guesses']:.3f} "
                  f"solve={res['solve_rate']:.3f} worst={res['worst_case']}")
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    """Ajan başına seed'ler arası ortalama, standart sapma ve en kötü durumu hesaplar."""
    summary = []
    for name in dict.fromkeys(r["agent"] for r in rows):         # eklenme sırası korunur
        sub = [r for r in rows if r["agent"] == name]
        row = {"agent": name, "n_seeds": len(sub)}
        for m in METRICS:
            vals = np.array([r[m] for r in sub], dtype=float)
            row[f"{m}_mean"] = float(vals.mean())
            row[f"{m}_std"] = float(vals.std())
        row["worst_case_max"] = max(r["worst_case"] for r in sub)
        summary.append(row)
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    """Satır sözlüklerini başlık satırıyla birlikte CSV dosyasına yazar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(summary: list[dict]) -> None:
    """Özet tabloyu terminale okunabilir biçimde yazdırır."""
    print("\n=== Özet (5 seed ortalaması ± std, test kümesi) ===")
    print(f"{'Ajan':<18}{'Ort. tahmin':>16}{'6 tahminde çözme':>20}{'En kötü durum':>15}")
    for s in summary:
        print(f"{s['agent']:<18}"
              f"{s['mean_guesses_mean']:>9.3f} ± {s['mean_guesses_std']:.3f}"
              f"{s['solve_rate_mean']:>13.3f} ± {s['solve_rate_std']:.3f}"
              f"{s['worst_case_max']:>11d}")


def main() -> None:
    """Komut satırı argümanlarını ayrıştırır, deneyleri çalıştırır ve CSV'lere kaydeder."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--episodes", type=int, default=200, help="seed başına episode sayısı")
    p.add_argument("--split", choices=["train", "test", "all"], default="test")
    p.add_argument("--out", default="results/baselines.csv")
    args = p.parse_args()

    config = EnvConfig.from_json(args.config)
    rows = run(config, args.seeds, args.episodes, args.split)
    out = Path(args.out)
    write_csv(out, rows)
    summary = summarize(rows)
    write_csv(out.with_name(out.stem + "_summary.csv"), summary)
    print_summary(summary)
    print(f"\nKaydedildi: {out} ve {out.with_name(out.stem + '_summary.csv')}")


if __name__ == "__main__":
    main()