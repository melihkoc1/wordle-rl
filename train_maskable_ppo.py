"""MaskablePPO ile Wordle eğitimi, ablation'lar, öğrenme eğrileri ve demo.

Kullanım:
    python train_maskable_ppo.py --mode train       # ana deney: 5 seed, mask açık
    python train_maskable_ppo.py --mode ablation    # mask açık/kapalı + ent_coef {0, 0.01, 0.05}
    python train_maskable_ppo.py --mode plot        # eğrileri yeniden çiz (eğitim yapmaz)
    python train_maskable_ppo.py --mode demo        # eğitilmiş ajanın 5 oyunu
    python train_maskable_ppo.py --mode all         # hepsi
    python train_maskable_ppo.py --mode all --seeds 0 1 --timesteps 20000   # hızlı duman testi

Notlar
  * "Geçerli aksiyon" = o ana kadarki geri bildirimlerle tutarlı kelime (hard mode).
    Maske açıkken ajan yalnızca aday kelimeleri seçebilir; kapalıyken tüm kelimeler seçilebilir,
    tutarsız bir kelime seçmek bir turu yakar ve `invalid_action_penalty` kadar ceza getirir.
  * Eğri y ekseni: eval bölümü başına kullanılan tahmin sayısı (kazanılan = tahmin sayısı,
    kaybedilen = max_turns; maskesiz ablation'da boşa yakılan turlar da sayılır).
  * Aynı (mask, ent_coef) yapılandırması bir kez eğitilir; ablation'lar ana deneyi yeniden kullanır.
"""
from __future__ import annotations

import argparse
import copy
import csv
import logging
import time
from pathlib import Path

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from wordle_env import WORD_LEN, WordleEnv, decode_feedback, load_words

log = logging.getLogger("train")
SQUARES = {"G": "🟩", "Y": "🟨", ".": "⬜", "?": "❌"}


# --------------------------------------------------------------------------- #
# Gözlem özellikleri (MlpPolicy düz bir Box vektörü ister)
# --------------------------------------------------------------------------- #
class FeatureObs(gym.ObservationWrapper):
    """Dict gözlemi -> düz float32 vektör:
    [aday maskesi (N) | aday oranı | log aday oranı | tur/max_turns |
     konum×harf frekansı (5*26) | harf bulunma frekansı (26)]  — frekanslar adaylar üzerinden."""

    def __init__(self, env):
        super().__init__(env)
        n = env.unwrapped.n_words
        self.observation_space = spaces.Box(0.0, 1.0, (n + 3 + WORD_LEN * 26 + 26,), np.float32)

    def observation(self, obs):
        u = self.env.unwrapped
        cand, n = u.candidates, u.n_words
        k = max(len(cand), 1)
        letters = u.letters[cand]
        pos = np.stack([np.bincount(letters[:, j], minlength=26) for j in range(WORD_LEN)]) / k
        pres = u.presence[cand].mean(0)
        head = np.array([k / n, np.log1p(k) / np.log1p(n), u.turn / u.max_turns], dtype=np.float32)
        return np.concatenate(
            [obs["candidate_mask"].astype(np.float32), head, pos.ravel().astype(np.float32), pres.astype(np.float32)]
        )


def build_env(cfg, words, answer_pool, use_mask: bool):
    env = WordleEnv(
        words=words,
        max_turns=cfg["max_turns"],
        win_reward=cfg["win_reward"],
        step_penalty=cfg["step_penalty"],
        answer_pool=answer_pool,
        invalid_action_penalty=None if use_mask else -abs(cfg["invalid_action_penalty"]),
    )
    env = FeatureObs(env)
    if use_mask:
        env = ActionMasker(env, lambda e: e.unwrapped.action_masks())
    return Monitor(env)


def split_answers(cfg, n_words):
    perm = np.random.default_rng(cfg["split_seed"]).permutation(n_words)
    n_test = max(1, int(round(cfg["test_fraction"] * n_words)))
    return np.sort(perm[n_test:]), np.sort(perm[:n_test])  # train, test


def load_config(path, args=None):
    cfg = yaml.safe_load(open(path))
    if args is not None:
        if args.seeds:
            cfg["seeds"] = args.seeds
        if args.timesteps:
            cfg["ppo"]["total_timesteps"] = args.timesteps
    return cfg


def exp_name(use_mask: bool, ent_coef: float) -> str:
    return f"mask{int(use_mask)}_ent{ent_coef:g}"


def run_dir(cfg, use_mask, ent_coef, seed) -> Path:
    return Path(cfg["runs_dir"]) / exp_name(use_mask, ent_coef) / f"seed_{seed}"


# --------------------------------------------------------------------------- #
# Eğitim
# --------------------------------------------------------------------------- #
def train_one(cfg, seed: int, use_mask: bool, ent_coef: float, force: bool = False) -> float | None:
    """Tek (yapılandırma, seed) eğitimi. En iyi model test kümesinde EvalCallback ile kaydedilir.
    Dakika cinsinden süreyi döndürür (zaten eğitilmişse None)."""
    out = run_dir(cfg, use_mask, ent_coef, seed)
    if (out / "best_model.zip").exists() and (out / "evaluations.npz").exists() and not force:
        log.info("[%s seed=%d] mevcut, atlanıyor", exp_name(use_mask, ent_coef), seed)
        return None
    out.mkdir(parents=True, exist_ok=True)

    words = load_words(cfg["words_path"])
    train_pool, test_pool = split_answers(cfg, len(words))
    p = cfg["ppo"]
    n_envs = cfg["n_envs"]

    train_env = DummyVecEnv([lambda: build_env(cfg, words, train_pool, use_mask) for _ in range(n_envs)])
    eval_env = DummyVecEnv([lambda: build_env(cfg, words, test_pool, use_mask)])
    eval_env.seed(cfg["eval"]["seed"])

    model = MaskablePPO(
        "MlpPolicy",
        train_env,
        learning_rate=p["learning_rate"],
        n_steps=p["n_steps"],
        batch_size=p["batch_size"],
        gamma=p["gamma"],
        ent_coef=ent_coef,
        policy_kwargs=dict(net_arch=dict(pi=list(cfg["net_arch"]), vf=list(cfg["net_arch"]))),
        seed=seed,
        verbose=0,
    )
    eval_cb = MaskableEvalCallback(
        eval_env,
        n_eval_episodes=cfg["eval"]["n_episodes"],
        eval_freq=max(cfg["eval"]["freq"] // n_envs, 1),  # çağrı sayısı cinsinden
        best_model_save_path=str(out),
        log_path=str(out),
        deterministic=True,
        use_masking=use_mask,
    )
    name = exp_name(use_mask, ent_coef)
    log.info("[%s seed=%d] eğitim başlıyor: %d timestep, %d eğitim / %d test cevabı",
             name, seed, p["total_timesteps"], len(train_pool), len(test_pool))
    t0 = time.perf_counter()
    model.learn(total_timesteps=p["total_timesteps"], callback=eval_cb, use_masking=use_mask)
    minutes = (time.perf_counter() - t0) / 60
    model.save(out / "final_model")
    log.info("[%s seed=%d] tamamlandı: %.2f dakika", name, seed, minutes)

    times = Path(cfg["runs_dir"]) / "training_times.csv"
    new = not times.exists()
    with open(times, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["experiment", "seed", "timesteps", "minutes"])
        w.writerow([name, seed, p["total_timesteps"], round(minutes, 3)])
    train_env.close(), eval_env.close()
    return minutes


def train_many(cfg, configs, force=False):
    t0 = time.perf_counter()
    total = 0.0
    for use_mask, ent in configs:
        for seed in cfg["seeds"]:
            m = train_one(cfg, seed, use_mask, ent, force)
            total += m or 0.0
    log.info("Toplam eğitim süresi: %.2f dakika (duvar saati %.2f dk)", total, (time.perf_counter() - t0) / 60)


# --------------------------------------------------------------------------- #
# Öğrenme eğrileri
# --------------------------------------------------------------------------- #
def load_curves(cfg, use_mask, ent_coef):
    """-> timesteps (T,), mean_guesses (S, T) tüm seed'ler için."""
    ts, ys = None, []
    for seed in cfg["seeds"]:
        f = run_dir(cfg, use_mask, ent_coef, seed) / "evaluations.npz"
        if not f.exists():
            continue
        d = np.load(f)
        ys.append(d["ep_lengths"].mean(axis=1))
        ts = d["timesteps"] if ts is None else ts
    if not ys:
        return None, None
    T = min(len(y) for y in ys)
    return ts[:T], np.stack([y[:T] for y in ys])


def plot_curves(cfg, series: dict[str, tuple[bool, float]], title: str, out: Path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, (use_mask, ent) in series.items():
        ts, ys = load_curves(cfg, use_mask, ent)
        if ts is None:
            log.warning("Eğri bulunamadı: %s", label)
            continue
        mu, sd = ys.mean(0), ys.std(0)
        ax.plot(ts, mu, label=f"{label} (n={len(ys)})")
        ax.fill_between(ts, mu - sd, mu + sd, alpha=0.2)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Ortalama tahmin sayısı (test kümesi)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info("Grafik kaydedildi: %s", out)


def make_plots(cfg):
    res = Path(cfg["results_dir"])
    ent = cfg["ppo"]["ent_coef"]
    plot_curves(cfg, {"MaskablePPO": (True, ent)}, "Öğrenme eğrisi (ortalama ± std, seed'ler arası)",
                res / "learning_curve.png")
    plot_curves(cfg, {"Maske açık": (True, ent), "Maske kapalı (ceza)": (False, ent)},
                "Ablation 1: action masking", res / "ablation_masking.png")
    plot_curves(cfg, {f"ent_coef={e:g}": (True, e) for e in cfg["ablation"]["ent_coefs"]},
                "Ablation 2: entropi katsayısı", res / "ablation_ent_coef.png")


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def demo(cfg, model_path: str | Path | None = None, n_games: int = 5, seed: int = 0,
         use_mask: bool = True, ent_coef: float | None = None):
    """Eğitilmiş ajanın n_games oyununu (test cevapları) okunabilir biçimde yazdırır."""
    ent_coef = cfg["ppo"]["ent_coef"] if ent_coef is None else ent_coef
    if model_path is None:  # son eval skoru en iyi seed'in en iyi modeli
        best, best_seed = np.inf, None
        for s in cfg["seeds"]:
            f = run_dir(cfg, use_mask, ent_coef, s) / "evaluations.npz"
            if f.exists():
                v = np.load(f)["ep_lengths"].mean(axis=1).min()
                if v < best:
                    best, best_seed = v, s
        if best_seed is None:
            raise FileNotFoundError("Eğitilmiş model bulunamadı; önce --mode train çalıştırın.")
        model_path = run_dir(cfg, use_mask, ent_coef, best_seed) / "best_model.zip"
    print(f"Model: {model_path}")

    words = load_words(cfg["words_path"])
    _, test_pool = split_answers(cfg, len(words))
    env = build_env(cfg, words, test_pool, use_mask)
    u = env.unwrapped
    model = MaskablePPO.load(model_path)
    obs, _ = env.reset(seed=seed)
    wins = 0
    for g in range(n_games):
        if g > 0:
            obs, _ = env.reset()
        print(f"\n=== Oyun {g + 1}  |  gizli kelime: {u.answer.upper()} ===")
        done = False
        while not done:
            masks = env.get_wrapper_attr("action_masks")() if use_mask else None
            action, _ = model.predict(obs, action_masks=masks, deterministic=True)
            before = len(u.candidates)
            obs, r, term, trunc, info = env.step(int(action))
            pat = info["pattern"]
            squares = "".join(SQUARES.get(c, "?") for c in pat)
            note = "geçersiz tahmin!" if info["invalid"] else f"kalan aday: {info['n_candidates']} (önce {before})"
            print(f"  {u.turn}. {u.words[int(action)].upper()}  {squares}  {pat}   {note}")
            done = term or trunc
        wins += info["solved"]
        print("  -> " + (f"ÇÖZÜLDÜ ({u.turn} tahmin)" if info["solved"] else "ÇÖZÜLEMEDİ"))
    print(f"\n{wins}/{n_games} oyun çözüldü.")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mode", choices=["train", "ablation", "plot", "demo", "all"], default="train")
    ap.add_argument("--seeds", type=int, nargs="+", help="config'teki seed listesini geçersiz kıl")
    ap.add_argument("--timesteps", type=int, help="config'teki total_timesteps'i geçersiz kıl")
    ap.add_argument("--force", action="store_true", help="mevcut koşuların üstüne yeniden eğit")
    ap.add_argument("--model", default=None, help="demo için model yolu")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config, args)
    ent = cfg["ppo"]["ent_coef"]

    if args.mode in ("train", "all"):
        train_many(cfg, [(True, ent)], args.force)
    if args.mode in ("ablation", "all"):
        configs = [(True, ent), (False, ent)] + [(True, e) for e in cfg["ablation"]["ent_coefs"]]
        train_many(cfg, list(dict.fromkeys(configs)), args.force)  # tekrarlananlar bir kez
    if args.mode in ("train", "ablation", "plot", "all"):
        make_plots(cfg)
    if args.mode in ("demo", "all"):
        demo(cfg, args.model)


if __name__ == "__main__":
    main()
