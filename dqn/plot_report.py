"""
Rapor grafikleri: baseline ajanlar ve maskeli DQN, 5 seed'in test kümelerinde.

İki aşama:
  1) --replay : her ajan her seed'in 100 test kelimesini oynar, tüm oyunlar
                results/game_log.csv dosyasına yazılır (DQN için kayıtlı modeller gerekir).
  2) çizim    : dört grafik yalnızca bu günlükten üretilir; model gerekmez.

Grafikler (results/figures/):
  mean_guesses.png         ortalama tahmin sayısı (seed ort. ± std)
  guess_distribution.png   oyunların kaç tahminde çözüldüğü (%)
  candidate_narrowing.png  her tahminden sonra kalan ortalama aday sayısı
  boards.png               aynı gizli kelimeyi her ajanın oynayışı

Çalıştırma:
    python plot_report.py                 # mevcut günlükten çiz
    python plot_report.py --word drill    # tahta grafiği için başka bir test kelimesi
    python plot_report.py --replay        # oyunları yeniden oynat, sonra çiz

Modelleri üretmek için (results/models/ git'e eklenmez):
    python masked_dqn.py --variants word_features --timesteps 60000 --workers 5 --save-models
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from config import ENV_CONFIG, RESULTS_DIR, SEEDS  # noqa: E402
from wordle_env import GRAY, GREEN, YELLOW, WordleEnv, feedback, load_words  # noqa: E402

LOG_PATH = RESULTS_DIR / "game_log.csv"
FIG_DIR = RESULTS_DIR / "figures"
LOG_FIELDS = ["agent", "seed", "secret", "solved", "guesses", "candidates"]
MAX_TURNS = ENV_CONFIG.max_turns

DQN = "MaskedDQN"
DQN_VARIANT = "word_features"   # kelime özellikli kafa, 60k adım

# Renk ajana aittir; tüm grafiklerde aynıdır. Gri = rastgele referans.
# Komşu çiftler renk körlüğü (protan/deutan) benzetiminde de ayrışır.
COLORS = {
    "RandomConsistent": "#9c9c9c",
    "LetterFrequency": "#257de0",
    "EntropySolver": "#008a17",
    "Minimax": "#ec4647",
    "RuleBasedExpert": "#6a4ce2",
    DQN: "#f47230",
}
MARKERS = dict(zip(COLORS, "osD^vP"))
AGENTS = list(COLORS)

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TILE = {GREEN: ("#6aaa64", "white"), YELLOW: ("#c9b458", INK), GRAY: ("#787c7e", "white")}


# ---------------------------------------------------------------------------
# 1) Oyunları oynatma ve günlük
# ---------------------------------------------------------------------------

def replay_games(seeds: list[int]) -> list[dict]:
    """Tüm ajanlara her seed'in test kelimelerini oynatır; oyun başına bir satır döndürür."""
    from baselines import make_baselines
    from watch_play import load_dqn

    rows = []
    for seed in seeds:
        env = WordleEnv(ENV_CONFIG, split="test", seed=seed)
        agents = [(a.name, a) for a in make_baselines(seed)]
        path = RESULTS_DIR / "models" / f"dqn_{DQN_VARIANT}_seed{seed}.pt"
        if not path.exists():
            sys.exit(f"Model yok: {os.path.relpath(path)} (üretme komutu: python plot_report.py --help)")
        agents.append((DQN, load_dqn(path, env)))

        for name, agent in agents:
            # evaluate() ile aynı kelime sırası: rastgele ajanın sonuçları da CSV'lerle birebir tutar
            for secret in np.random.default_rng(seed).permutation(env.secret_indices):
                obs, _ = env.reset(options={"secret": int(secret)})
                if hasattr(agent, "reset"):
                    agent.reset()
                candidates, done, info = [], False, {}
                while not done:
                    obs, _, done, _, info = env.step(agent.act(obs, env))
                    candidates.append(info["n_candidates"])
                rows.append({
                    "agent": name, "seed": seed, "secret": info["secret"], "solved": int(info["solved"]),
                    "guesses": " ".join(env.words[g] for g, _ in env.history),
                    "candidates": " ".join(map(str, candidates)),
                })
        print(f"seed {seed}: {len(agents)} ajan x {len(env.secret_indices)} kelime oynandı", flush=True)
    return rows


def write_log(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_log(path: Path) -> list[dict]:
    """Günlüğü okur ve her oyuna n_guesses ekler (çözülemeyen oyun = max_turns + 1)."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["seed"], r["solved"] = int(r["seed"]), r["solved"] == "1"
        r["guesses"] = r["guesses"].split()
        r["candidates"] = [int(c) for c in r["candidates"].split()]
        r["n_guesses"] = len(r["guesses"]) if r["solved"] else MAX_TURNS + 1
    return rows


def games_of(rows: list[dict], agent: str) -> list[dict]:
    return [r for r in rows if r["agent"] == agent]


def seed_stats(rows: list[dict], agent: str) -> tuple[float, float]:
    """Seed başına ortalama tahminlerin ortalaması ve standart sapması."""
    games = games_of(rows, agent)
    means = [np.mean([g["n_guesses"] for g in games if g["seed"] == s]) for s in sorted({g["seed"] for g in games})]
    return float(np.mean(means)), float(np.std(means))


# ---------------------------------------------------------------------------
# 2) Grafikler
# ---------------------------------------------------------------------------

def style_axes(ax, title: str, subtitle: str, grid_axis: str = "y") -> None:
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=26)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=9.5, color=INK_2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(which="both", colors=INK_2, length=0)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Kaydedildi: {os.path.relpath(path)}")


def plot_mean_guesses(rows: list[dict], scope: str) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for i, agent in enumerate(AGENTS):
        mean, std = seed_stats(rows, agent)
        ax.bar(i, mean, width=0.6, color=COLORS[agent])
        ax.errorbar(i, mean, yerr=std, color=INK, capsize=5, linewidth=1.3)
        ax.text(i, mean + std + 0.06, f"{mean:.2f}", ha="center", va="bottom", fontweight="bold", color=INK)
    ax.set_xticks(range(len(AGENTS)), AGENTS, fontsize=9)
    ax.set_ylim(0, 4.2)
    ax.set_ylabel("Ortalama tahmin sayısı (düşük = iyi)")
    style_axes(ax, "Ortalama tahmin sayısı", f"{scope}; çubuk = seed ortalaması, çizgi = ± std")
    save(fig, "mean_guesses.png")


def plot_guess_distribution(rows: list[dict], scope: str) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    bins = np.arange(1, MAX_TURNS + 2)          # son kutu = çözülemedi
    slot = 0.84 / len(AGENTS)
    for i, agent in enumerate(AGENTS):
        n = np.array([g["n_guesses"] for g in games_of(rows, agent)])
        share = [100 * np.mean(n == b) for b in bins]
        ax.bar(bins + (i - (len(AGENTS) - 1) / 2) * slot, share, width=slot * 0.86,
               color=COLORS[agent], label=agent)
    ax.set_xticks(bins, [str(b) for b in bins[:-1]] + ["çözülemedi"])
    ax.set_xlabel("Çözmek için gereken tahmin sayısı")
    ax.set_ylabel("Oyunların yüzdesi (%)")
    ax.legend(facecolor="white", edgecolor="none", framealpha=1, labelcolor=INK_2, loc="upper right")
    style_axes(ax, "Oyunlar kaç tahminde çözülüyor?", scope)
    save(fig, "guess_distribution.png")


def plot_candidate_narrowing(rows: list[dict], scope: str) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5))
    n_words = len(load_words(ENV_CONFIG.word_file))
    turns = np.arange(MAX_TURNS + 1)
    for agent in AGENTS:
        # Erken biten oyunlar son aday sayısıyla (çözülünce 1) uzatılır: her nokta tüm oyunların ortalaması
        padded = [[n_words] + g["candidates"] + [g["candidates"][-1]] * (MAX_TURNS - len(g["candidates"]))
                  for g in games_of(rows, agent)]
        # LetterFrequency, RuleBasedExpert ile neredeyse çakışır (aynı açılış ve sezgisel);
        # altta kaybolmasın diye daha kalın çizilir
        under = agent == "LetterFrequency"
        ax.plot(turns, np.mean(padded, axis=0), color=COLORS[agent], linewidth=6 if under else 2,
                marker=MARKERS[agent], markersize=13 if under else 8, markeredgecolor="white", markeredgewidth=1, label=agent)
    ax.set_yscale("log")
    ax.set_yticks([1, 10, 100, 500], ["1", "10", "100", "500"])
    ax.minorticks_off()
    ax.set_xticks(turns)
    ax.set_xlabel("Tahmin sayısı")
    ax.set_ylabel("Kalan ortalama aday sayısı (log ölçek)")
    ax.legend(facecolor="white", edgecolor="none", framealpha=1, labelcolor=INK_2, loc="upper right")
    style_axes(ax, "Her tahminden sonra aday kümesi ne kadar daralıyor?", scope)
    save(fig, "candidate_narrowing.png")


def plot_boards(rows: list[dict], word: str) -> None:
    """Aynı gizli kelimeyi (test kümesinde olduğu ilk seed'de) her ajanın oynayışı."""
    seeds = sorted({r["seed"] for r in rows if r["secret"] == word})
    if not seeds:
        sys.exit(f"'{word}' hiçbir seed'in test kümesinde yok.")
    seed = seeds[0]
    games = {a: next(r for r in games_of(rows, a) if r["secret"] == word and r["seed"] == seed) for a in AGENTS}
    n_rows = max(len(g["guesses"]) for g in games.values())

    fig, axes = plt.subplots(1, len(games), figsize=(2.75 * len(games), 0.37 * n_rows + 0.5))
    for ax, (agent, game) in zip(axes, games.items()):
        for r, (guess, left) in enumerate(zip(game["guesses"], game["candidates"])):
            for c, (letter, f) in enumerate(zip(guess, feedback(guess, word))):
                fill, ink = TILE[f]
                ax.add_patch(Rectangle((c + 0.04, r + 0.04), 0.92, 0.92, color=fill, linewidth=0))
                ax.text(c + 0.5, r + 0.52, letter.upper(), ha="center", va="center",
                        color=ink, fontweight="bold", fontsize=13)
            ax.text(5.25, r + 0.52, str(left), va="center", fontsize=9, color=INK_2)
        result = f"{len(game['guesses'])} tahmin" if game["solved"] else "çözülemedi"
        ax.set_title(f"{agent}\n{result}", fontsize=10, color=INK)
        ax.set_xlim(0, 6.1)
        ax.set_ylim(n_rows, 0)
        ax.set_aspect("equal", anchor="N")
        ax.axis("off")
    fig.suptitle(f"Aynı gizli kelime: {word.upper()}   (sağdaki sayı = kalan aday; seed {seed} test kümesi)",
                 fontsize=12, color=INK, y=1.26)
    save(fig, "boards.png")


def print_table(rows: list[dict]) -> None:
    """Grafiklerdeki sayıların tablo hali."""
    print(f"\n{'Ajan':<24}{'Ort. tahmin':>15}   " + "".join(f"{b:>7}" for b in range(1, MAX_TURNS + 1)) + f"{'çözülemedi':>12}")
    for agent in AGENTS:
        mean, std = seed_stats(rows, agent)
        n = np.array([g["n_guesses"] for g in games_of(rows, agent)])
        shares = [100 * np.mean(n == b) for b in range(1, MAX_TURNS + 2)]
        print(f"{agent:<24}{mean:>7.3f} ± {std:.3f}   " + "".join(f"{s:>6.1f}%" for s in shares[:-1]) + f"{shares[-1]:>11.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay", action="store_true", help="oyunları yeniden oynat ve günlüğü güncelle")
    parser.add_argument("--word", default="cliff", help="tahta grafiğindeki gizli kelime (bir test kümesinde olmalı)")
    args = parser.parse_args()

    if args.replay:
        write_log(replay_games(list(SEEDS)), LOG_PATH)
    elif not LOG_PATH.exists():
        sys.exit(f"{os.path.relpath(LOG_PATH)} yok; önce: python plot_report.py --replay")

    rows = read_log(LOG_PATH)
    n_seeds = len({r["seed"] for r in rows})
    scope = f"Test kümesi, {n_seeds} seed, ajan başına {len(games_of(rows, AGENTS[0]))} oyun"
    plot_mean_guesses(rows, scope)
    plot_guess_distribution(rows, scope)
    plot_candidate_narrowing(rows, scope)
    plot_boards(rows, args.word.lower())
    print_table(rows)


if __name__ == "__main__":
    main()
