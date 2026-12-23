"""
visualize.py
============
Baseline ajanlar + MaskablePPO (659-boyutlu zengin gözlem) sonuçlarını görselleştirir
(results/figures/run_YYYYMMDD_HHMMSS_maskppo/ altına 5 PNG yazar):
  fig1_mean_guesses.png        - ajan başına ortalama tahmin (5 seed ort. ± std)
  fig2_guess_distribution.png  - kaç tahminde çözüldü dağılımı
  fig3_candidates_per_turn.png - her turdan sonra kalan ortalama aday sayısı (symlog ölçek)
  fig4_example_game.png        - aynı gizli kelimede ajanların oyunu (Wordle karoları)
  fig5_ppo_learning_curve.png  - MaskablePPO öğrenme eğrisi (seed ort. ± std, timestep)

Bilal'in q-learning branch'indeki visualize.py şablonunun MaskablePPO'ya uyarlanmış halidir.
Her çalıştırmada yeni bir zaman damgalı alt klasör oluşturur; eski grafiklerin üzerine yazmaz.

Kullanım:
  python visualize.py [--episodes 200] [--seeds 0 1 2 3 4] [--secret cliff] [--tag maskppo]
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sb3_contrib import MaskablePPO

from baselines import default_agents
from train_maskable_ppo import (
    RichPPOAgent,
    load_config,
    load_curves,
    load_env_config,
    run_dir,
)
from wordle_env import EnvConfig, WordleEnv

COLORS = {0: "#787c7e", 1: "#c9b458", 2: "#6aaa64"}     # Wordle karo renkleri: gri / sarı / yeşil
AGENT_COLORS = ["#9aa0a6", "#4e79a7", "#59a14f", "#e15759", "#b07aa1", "#f28e2b"]


def make_run_dir(base_outdir: str, tag: str | None = None) -> Path:
    """Üzerine yazmayı önlemek için zaman damgalı yeni çıktı klasörü oluşturur."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_name = f"run_{timestamp}_{tag}" if tag else f"run_{timestamp}"
    out = Path(base_outdir) / folder_name
    counter = 1
    while out.exists():
        out = Path(base_outdir) / f"{folder_name}_{counter}"
        counter += 1
    out.mkdir(parents=True, exist_ok=False)
    return out


def load_ppo_agent(cfg: dict, seed: int, use_mask: bool = True, ent_coef: float | None = None) -> RichPPOAgent:
    """Eğitilmiş MaskablePPO modelini (best_model.zip) yükler."""
    ent = cfg["ppo"]["ent_coef"] if ent_coef is None else ent_coef
    model_path = run_dir(cfg, use_mask, ent, seed) / "best_model.zip"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Eğitilmiş model bulunamadı: {model_path}\n"
            f"Önce 'python train_maskable_ppo.py --mode train' çalıştırın."
        )
    model = MaskablePPO.load(model_path)
    return RichPPOAgent(model, use_mask=use_mask, deterministic=True, name="MaskablePPO")


def collect(env_cfg: EnvConfig, ppo_cfg: dict, seeds: list[int], episodes: int):
    """Her ajan (baseline + MaskablePPO) için tahmin ve kalan aday sayılarını toplar."""
    data: dict = {}

    for seed in seeds:
        print(f"seed={seed} değerlendiriliyor (baseline'lar + MaskablePPO)...")
        ppo_agent = load_ppo_agent(ppo_cfg, seed=seed)
        env = WordleEnv(config=env_cfg, split="test", seed=seed)
        agents = default_agents(seed) + [ppo_agent]

        for agent in agents:
            name = getattr(agent, "name", type(agent).__name__)
            d = data.setdefault(name, {"guesses": [], "cands": [], "per_seed": {}})
            seed_g = []
            for ep in range(episodes):
                ep_seed = int(np.random.SeedSequence([seed, ep]).generate_state(1)[0])
                obs, _ = env.reset(seed=ep_seed)
                if hasattr(agent, "reset"):
                    agent.reset()
                cands, done = [env.n_words], False
                while not done:
                    obs, _, done, _, info = env.step(agent.act(obs, env))
                    cands.append(0 if info["solved"] else info["n_candidates"])
                g = env.turn if info["solved"] else env_cfg.max_turns + 1
                d["guesses"].append(g)
                seed_g.append(g)
                pad_val = 0 if info["solved"] else cands[-1]
                d["cands"].append(cands + [pad_val] * (env_cfg.max_turns + 1 - len(cands)))
            d["per_seed"][seed] = float(np.mean(seed_g))

    return data


def fig_means(data: dict, out: Path):
    """Ajan başına seed'ler arası ortalama tahmin ve standart sapmayı çubuk grafik olarak çizer."""
    names = list(data)
    means = [np.mean(list(data[n]["per_seed"].values())) for n in names]
    stds = [np.std(list(data[n]["per_seed"].values())) for n in names]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(names, means, yerr=stds, capsize=5, color=AGENT_COLORS[: len(names)])
    for b, m, sd in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, m + sd + 0.07, f"{m:.2f}", ha="center", fontweight="bold")
    ax.set_ylabel("Ortalama tahmin sayısı (düşük = iyi)")
    ax.set_title("Baseline ajanlar vs MaskablePPO: ortalama tahmin (seed ort. ± std, test kümesi)")
    ax.set_ylim(0, max(means) + 0.8)
    plt.setp(ax.get_xticklabels(), rotation=15)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_distribution(data: dict, out: Path, max_turns: int):
    """Kaç tahminde çözüldüğünün yüzdelik dağılım grafiğini çizer."""
    names = list(data)
    xs = np.arange(1, max_turns + 2)
    width = 0.85 / len(names)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, n in enumerate(names):
        g = np.array(data[n]["guesses"])
        pct = [100 * np.mean(g == x) for x in xs]
        ax.bar(
            xs + (i - len(names) / 2 + 0.5) * width,
            pct,
            width,
            label=n,
            color=AGENT_COLORS[i % len(AGENT_COLORS)],
        )
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs[:-1]] + ["başarısız"])
    ax.set_xlabel("Çözmek için gereken tahmin sayısı")
    ax.set_ylabel("Episode yüzdesi (%)")
    ax.set_title("Çözüm süresi dağılımı (MaskablePPO dahil)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_candidates(data: dict, out: Path, max_turns: int):
    """Her tahminden sonra kalan ortalama aday sayısını symlog ölçekte çizer (0 dahil)."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, n in enumerate(data):
        m = np.mean(data[n]["cands"], axis=0)[: max_turns + 1]
        ax.plot(range(len(m)), m, marker="o", label=n, color=AGENT_COLORS[i % len(AGENT_COLORS)])
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Tahmin sayısı")
    ax.set_ylabel("Kalan ortalama aday sayısı (symlog)")
    ax.set_title("Her tahminden sonra aday kümesi ne kadar daralıyor?")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_learning_curve(ppo_cfg: dict, env_cfg: EnvConfig, out: Path):
    """MaskablePPO için seed'ler arası ortalama öğrenme eğrisini (ortalama ± std) çizer."""
    ent = ppo_cfg["ppo"]["ent_coef"]
    ts, ys = load_curves(ppo_cfg, True, ent, max_turns=env_cfg.max_turns)
    if ts is None:
        print("Uyarı: MaskablePPO öğrenme eğrisi için evaluations.npz bulunamadı.")
        return

    mu = ys.mean(axis=0)
    sd = ys.std(axis=0)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i in range(len(ys)):
        ax.plot(ts, ys[i], alpha=0.22, color="#f28e2b")
    ax.plot(ts, mu, color="#d65f00", linewidth=2.2, label=f"Ortalama ({len(ys)} seed)")
    ax.fill_between(ts, mu - sd, mu + sd, alpha=0.2, color="#f28e2b", label="± 1 std")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Ortalama tahmin sayısı (düşük = iyi)")
    ax.set_title("MaskablePPO (659-boyutlu) Öğrenme Eğrisi (test kümesi)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def play(agent, env: WordleEnv, secret: str):
    """Gizli kelimeyi sabitleyip oyunu oynar; (kelime, kalıp, kalan aday) listesi döndürür."""
    obs, _ = env.reset(options={"secret": secret})
    if hasattr(agent, "reset"):
        agent.reset()
    rows, done = [], False
    while not done:
        a = agent.act(obs, env)
        obs, _, done, _, info = env.step(a)
        n_cand = 0 if info["solved"] else info["n_candidates"]
        rows.append((env.words[a], info["pattern"], n_cand))
    return rows


def draw_row(ax, y: float, word: str, pattern, x0: float = 0.0):
    """Tek bir Wordle tahmin satırını renkli karolar ve harflerle çizer."""
    for i, (ch, st) in enumerate(zip(word, pattern)):
        ax.add_patch(plt.Rectangle((x0 + i * 1.1, y), 1, 1, color=COLORS[st]))
        ax.text(
            x0 + i * 1.1 + 0.5,
            y + 0.5,
            ch.upper(),
            color="white",
            ha="center",
            va="center",
            fontsize=15,
            fontweight="bold",
        )


def fig_example(env_cfg: EnvConfig, ppo_cfg: dict, seed: int, secret: str, out: Path):
    """Aynı gizli kelimede tüm ajanların tahminlerini yan yana Wordle tahtaları olarak çizer."""
    ppo_agent = load_ppo_agent(ppo_cfg, seed=seed)
    env = WordleEnv(config=env_cfg, split="all", seed=seed)
    agents = default_agents(seed) + [ppo_agent]
    games = [(getattr(a, "name", type(a).__name__), play(a, env, secret)) for a in agents]
    rows_max = max(len(g) for _, g in games)
    fig, axes = plt.subplots(1, len(games), figsize=(3.2 * len(games), 0.62 * rows_max + 1.1))
    for ax, (name, rows) in zip(np.atleast_1d(axes), games):
        for r, (w, p, k) in enumerate(rows):
            y = rows_max - 1 - r
            draw_row(ax, y * 1.1, w, p)
            ax.text(5.8, y * 1.1 + 0.5, f"{k}", va="center", fontsize=10, color="#333")
        ax.set_xlim(-0.1, 6.6)
        ax.set_ylim(-0.1, rows_max * 1.1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{name}\n{len(rows)} tahmin", fontsize=11)
    fig.suptitle(f"Aynı gizli kelime: {secret.upper()}   (sağdaki sayı = kalan aday)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    """Komut satırı argümanlarını okur, verileri toplar ve 5 grafiği kaydeder."""
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--secret", default="cliff")
    p.add_argument("--outdir", default="results/figures")
    p.add_argument("--tag", default="maskppo", help="Çıktı klasörü sonuna eklenecek etiket")
    a = p.parse_args()

    ppo_cfg = load_config(a.config)
    if a.seeds:
        ppo_cfg["seeds"] = a.seeds
    seeds = ppo_cfg["seeds"]
    env_cfg = load_env_config(ppo_cfg)

    out = make_run_dir(a.outdir, a.tag)
    data = collect(env_cfg, ppo_cfg, seeds, a.episodes)
    fig_means(data, out / "fig1_mean_guesses.png")
    fig_distribution(data, out / "fig2_guess_distribution.png", env_cfg.max_turns)
    fig_candidates(data, out / "fig3_candidates_per_turn.png", env_cfg.max_turns)
    fig_example(env_cfg, ppo_cfg, seeds[0], a.secret, out / "fig4_example_game.png")
    fig_learning_curve(ppo_cfg, env_cfg, out / "fig5_ppo_learning_curve.png")
    print("Kaydedildi:", *sorted(str(p) for p in out.glob("*.png")), sep="\n  ")


if __name__ == "__main__":
    main()
