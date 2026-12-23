"""MaskablePPO ile Wordle eğitimi (659-boyutlu zengin gözlem), CSV çıktıları,
ablation'lar, öğrenme eğrileri ve demo.

Ortak ortam (wordle_env.py, config.json, words.txt) ve değerlendirme (evaluate())
ile birebir uyumludur; bu dosyalara dokunmaz.

Kullanım:
    python train_maskable_ppo.py --mode train       # ana deney: 5 seed, mask açık + CSV'ler
    python train_maskable_ppo.py --mode evaluate    # mevcut modellerden CSV'leri yeniden üret
    python train_maskable_ppo.py --mode ablation    # mask açık/kapalı + ent_coef {0, 0.01, 0.05}
    python train_maskable_ppo.py --mode plot        # eğrileri yeniden çiz (eğitim yapmaz)
    python train_maskable_ppo.py --mode demo        # eğitilmiş ajanın 5 oyunu
    python train_maskable_ppo.py --mode all         # hepsi
    python train_maskable_ppo.py --mode all --seeds 0 1 --timesteps 20000   # hızlı duman testi
"""
from __future__ import annotations

import argparse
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

from baselines import letter_presence
from wordle_env import EnvConfig, WORD_LEN, WordleEnv, evaluate

log = logging.getLogger("train")
SQUARES = {2: "🟩", 1: "🟨", 0: "⬜"}
METRICS = ["mean_guesses", "solve_rate", "worst_case", "mean_reward"]


# --------------------------------------------------------------------------- #
# Zengin 659-boyutlu gözlem özellikleri
# --------------------------------------------------------------------------- #
def build_rich_obs(u: WordleEnv, pres_mat: np.ndarray) -> np.ndarray:
    """Ortak WordleEnv'den 659-boyutlu düz float32 gözlem vektörü üretir:
      [aday maskesi (N=500) | aday oranı | log aday oranı | tur/max_turns |
       konum×harf frekansı (5*26=130) | harf bulunma frekansı (26)]
    """
    cand = u.candidate_indices
    n = u.n_words
    k = max(len(cand), 1)
    letters = u.word_array[cand]
    pos = np.stack([np.bincount(letters[:, j], minlength=26) for j in range(WORD_LEN)]) / k
    pres = pres_mat[cand].mean(axis=0)
    head = np.array(
        [k / n, np.log1p(k) / np.log1p(n), u.turn / u.config.max_turns],
        dtype=np.float32,
    )
    return np.concatenate([
        u.action_masks().astype(np.float32),
        head,
        pos.ravel().astype(np.float32),
        pres.astype(np.float32),
    ])


class FeatureObs(gym.ObservationWrapper):
    """Ortak WordleEnv'in 80-boyutlu gözlemini 659-boyutlu zengin vektöre dönüştürür."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        u = env.unwrapped
        self._pres_mat = letter_presence(u).astype(np.float32)
        n = u.n_words
        self.observation_space = spaces.Box(0.0, 1.0, (n + 3 + WORD_LEN * 26 + 26,), np.float32)

    def observation(self, obs):
        return build_rich_obs(self.env.unwrapped, self._pres_mat)


class InvalidActionPenaltyWrapper(gym.Wrapper):
    """Maskesiz ablation için: aday olmayan kelime seçilirse ödülden ceza düşer."""

    def __init__(self, env: gym.Env, penalty: float):
        super().__init__(env)
        self.penalty = abs(float(penalty))

    def step(self, action):
        valid = bool(self.env.unwrapped.action_masks()[int(action)])
        obs, reward, term, trunc, info = self.env.step(int(action))
        info = dict(info)
        info["invalid"] = not valid
        if not valid:
            reward -= self.penalty
        return obs, float(reward), term, trunc, info


class RichPPOAgent:
    """Eğitilmiş 659-boyutlu MaskablePPO modelini ortak act(obs, env) arayüzüne sarar."""

    def __init__(
        self,
        model: MaskablePPO,
        use_mask: bool = True,
        deterministic: bool = True,
        name: str = "MaskablePPO",
    ):
        self.model = model
        self.use_mask = use_mask
        self.deterministic = deterministic
        self.name = name
        self._pres_cache: dict[int, np.ndarray] = {}

    def _get_pres(self, env: WordleEnv) -> np.ndarray:
        key = id(env.word_array)
        mat = self._pres_cache.get(key)
        if mat is None:
            mat = letter_presence(env).astype(np.float32)
            self._pres_cache[key] = mat
        return mat

    def act(self, obs, env: WordleEnv) -> int:
        feat = build_rich_obs(env, self._get_pres(env))
        masks = env.action_masks() if self.use_mask else None
        action, _ = self.model.predict(feat, action_masks=masks, deterministic=self.deterministic)
        return int(action)


def load_env_config(cfg: dict) -> EnvConfig:
    env_cfg_path = cfg.get("env_config", "config.json")
    return EnvConfig.from_json(env_cfg_path)


def build_env(env_cfg: EnvConfig, split: str, seed: int, use_mask: bool, invalid_penalty: float = 5.0):
    env: gym.Env = WordleEnv(config=env_cfg, split=split, seed=seed)
    if not use_mask:
        env = InvalidActionPenaltyWrapper(env, invalid_penalty)
    env = FeatureObs(env)
    if use_mask:
        env = ActionMasker(env, lambda e: e.unwrapped.action_masks())
    return Monitor(env)


def load_config(path: str | Path, args=None) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args is not None:
        if getattr(args, "seeds", None):
            cfg["seeds"] = args.seeds
        if getattr(args, "timesteps", None):
            cfg["ppo"]["total_timesteps"] = args.timesteps
    return cfg


def exp_name(use_mask: bool, ent_coef: float) -> str:
    return f"mask{int(use_mask)}_ent{ent_coef:g}"


def run_dir(cfg: dict, use_mask: bool, ent_coef: float, seed: int) -> Path:
    return Path(cfg["runs_dir"]) / exp_name(use_mask, ent_coef) / f"seed_{seed}"


# --------------------------------------------------------------------------- #
# Eğitim
# --------------------------------------------------------------------------- #
def train_one(cfg: dict, seed: int, use_mask: bool, ent_coef: float, force: bool = False) -> float | None:
    """Tek (yapılandırma, seed) eğitimi. En iyi model test kümesinde EvalCallback ile kaydedilir.
    Dakika cinsinden süreyi döndürür (zaten eğitilmişse None)."""
    out = run_dir(cfg, use_mask, ent_coef, seed)
    if (out / "best_model.zip").exists() and (out / "evaluations.npz").exists() and not force:
        log.info("[%s seed=%d] mevcut, atlanıyor", exp_name(use_mask, ent_coef), seed)
        return None
    out.mkdir(parents=True, exist_ok=True)

    env_cfg = load_env_config(cfg)
    p = cfg["ppo"]
    n_envs = cfg["n_envs"]
    inv_pen = float(cfg.get("invalid_action_penalty", 5.0))

    train_env = DummyVecEnv([
        (lambda i=i: build_env(env_cfg, "train", seed, use_mask, inv_pen))
        for i in range(n_envs)
    ])
    eval_env = DummyVecEnv([lambda: build_env(env_cfg, "test", seed, use_mask, inv_pen)])
    eval_env.seed(cfg["eval"]["seed"] + seed)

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
        eval_freq=max(cfg["eval"]["freq"] // n_envs, 1),
        best_model_save_path=str(out),
        log_path=str(out),
        deterministic=True,
        use_masking=use_mask,
    )
    name = exp_name(use_mask, ent_coef)
    log.info(
        "[%s seed=%d] eğitim başlıyor: %d timestep (659-boyutlu gözlem)",
        name, seed, p["total_timesteps"],
    )
    t0 = time.perf_counter()
    model.learn(total_timesteps=p["total_timesteps"], callback=eval_cb, use_masking=use_mask)
    minutes = (time.perf_counter() - t0) / 60
    model.save(out / "final_model")
    log.info("[%s seed=%d] tamamlandı: %.2f dakika", name, seed, minutes)

    times = Path(cfg["runs_dir"]) / "training_times.csv"
    times.parent.mkdir(parents=True, exist_ok=True)
    new = not times.exists()
    with open(times, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["experiment", "seed", "timesteps", "minutes"])
        w.writerow([name, seed, p["total_timesteps"], round(minutes, 3)])
    train_env.close()
    eval_env.close()
    return minutes


def train_many(cfg: dict, configs: list[tuple[bool, float]], force: bool = False):
    t0 = time.perf_counter()
    total = 0.0
    for use_mask, ent in configs:
        for seed in cfg["seeds"]:
            m = train_one(cfg, seed, use_mask, ent, force)
            total += m or 0.0
    log.info("Toplam eğitim süresi: %.2f dakika (duvar saati %.2f dk)", total, (time.perf_counter() - t0) / 60)


# --------------------------------------------------------------------------- #
# Ortak evaluate() ile final değerlendirme & CSV çıktıları
# --------------------------------------------------------------------------- #
def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_rows(rows: list[dict]) -> list[dict]:
    """run_baselines.py ile birebir aynı özet şeması."""
    summary = []
    for name in dict.fromkeys(r["agent"] for r in rows):
        sub = [r for r in rows if r["agent"] == name]
        row = {"agent": name, "n_seeds": len(sub)}
        for m in METRICS:
            vals = np.array([r[m] for r in sub], dtype=float)
            row[f"{m}_mean"] = float(vals.mean())
            row[f"{m}_std"] = float(vals.std())
        row["worst_case_max"] = max(r["worst_case"] for r in sub)
        summary.append(row)
    return summary


def evaluate_and_export(
    cfg: dict,
    configs: list[tuple[str, bool, float]],
    n_episodes: int = 200,
    split: str = "test",
) -> tuple[list[dict], list[dict]]:
    """Eğitilmiş modelleri ortak WordleEnv.evaluate() ile test eder ve CSV'leri yazar."""
    env_cfg = load_env_config(cfg)
    rows: list[dict] = []

    for label, use_mask, ent in configs:
        for seed in cfg["seeds"]:
            model_path = run_dir(cfg, use_mask, ent, seed) / "best_model.zip"
            if not model_path.exists():
                log.warning("Model bulunamadı, atlanıyor: %s", model_path)
                continue
            model = MaskablePPO.load(model_path)
            agent = RichPPOAgent(model, use_mask=use_mask, deterministic=True, name=label)
            env = WordleEnv(config=env_cfg, split=split, seed=seed)
            res = evaluate(agent, env, n_episodes=n_episodes, seed=seed)
            rows.append({"agent": label, "seed": seed, "split": split, **res})
            log.info(
                "  seed=%d %-22s guesses=%.3f solve=%.3f worst=%d reward=%.3f",
                seed, label, res["mean_guesses"], res["solve_rate"], res["worst_case"], res["mean_reward"],
            )

    if not rows:
        log.warning("Değerlendirilecek model bulunamadı.")
        return [], []

    res_dir = Path(cfg["results_dir"])
    summary = summarize_rows(rows)
    write_csv(res_dir / "maskable_ppo.csv", rows)
    write_csv(res_dir / "maskable_ppo_summary.csv", summary)
    log.info("CSV kaydedildi: %s ve %s", res_dir / "maskable_ppo.csv", res_dir / "maskable_ppo_summary.csv")

    # Öğrenme eğrisi CSV'si (ana MaskablePPO deneyi)
    ent = cfg["ppo"]["ent_coef"]
    ts, ys = load_curves(cfg, True, ent, max_turns=env_cfg.max_turns)
    if ts is not None:
        curve_rows = [
            {
                "timestep": int(t),
                "mean_guesses_mean": float(mu),
                "mean_guesses_std": float(sd),
                "n_seeds": int(len(ys)),
            }
            for t, mu, sd in zip(ts, ys.mean(axis=0), ys.std(axis=0))
        ]
        write_csv(res_dir / "maskable_ppo_learning_curve.csv", curve_rows)
        log.info("Öğrenme eğrisi CSV kaydedildi: %s", res_dir / "maskable_ppo_learning_curve.csv")

    return rows, summary


# --------------------------------------------------------------------------- #
# Öğrenme eğrileri
# --------------------------------------------------------------------------- #
def load_curves(cfg: dict, use_mask: bool, ent_coef: float, max_turns: int = 6):
    """-> timesteps (T,), mean_guesses (S, T) tüm seed'ler için.
    Çözülemeyen episode'lar evaluate() ile tutarlı olarak max_turns + 1 (7) sayılır.
    """
    ts, ys = None, []
    for seed in cfg["seeds"]:
        f = run_dir(cfg, use_mask, ent_coef, seed) / "evaluations.npz"
        if not f.exists():
            continue
        d = np.load(f)
        ep_len = d["ep_lengths"]
        results = d["results"]
        if use_mask:
            guesses = np.where(results > 0, ep_len, max_turns + 1)
        else:
            guesses = np.where((ep_len < max_turns) | (results > 0), ep_len, max_turns + 1)
        ys.append(guesses.mean(axis=1))
        ts = d["timesteps"] if ts is None else ts
    if not ys:
        return None, None
    T = min(len(y) for y in ys)
    return ts[:T], np.stack([y[:T] for y in ys])


def plot_curves(cfg: dict, series: dict[str, tuple[bool, float]], title: str, out: Path):
    env_cfg = load_env_config(cfg)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    any_plotted = False
    for label, (use_mask, ent) in series.items():
        ts, ys = load_curves(cfg, use_mask, ent, max_turns=env_cfg.max_turns)
        if ts is None:
            log.warning("Eğri bulunamadı: %s", label)
            continue
        mu, sd = ys.mean(0), ys.std(0)
        ax.plot(ts, mu, label=f"{label} (n={len(ys)})")
        ax.fill_between(ts, mu - sd, mu + sd, alpha=0.2)
        any_plotted = True
    if not any_plotted:
        plt.close(fig)
        return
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


def make_plots(cfg: dict):
    res = Path(cfg["results_dir"])
    ent = cfg["ppo"]["ent_coef"]
    plot_curves(
        cfg,
        {"MaskablePPO": (True, ent)},
        "Öğrenme eğrisi (ortalama ± std, seed'ler arası)",
        res / "learning_curve.png",
    )
    plot_curves(
        cfg,
        {"Maske açık": (True, ent), "Maske kapalı (ceza)": (False, ent)},
        "Ablation 1: action masking",
        res / "ablation_masking.png",
    )
    plot_curves(
        cfg,
        {f"ent_coef={e:g}": (True, e) for e in cfg["ablation"]["ent_coefs"]},
        "Ablation 2: entropi katsayısı",
        res / "ablation_ent_coef.png",
    )


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def demo(
    cfg: dict,
    model_path: str | Path | None = None,
    n_games: int = 5,
    seed: int = 0,
    use_mask: bool = True,
    ent_coef: float | None = None,
):
    """Eğitilmiş ajanın n_games oyununu (test cevapları) okunabilir biçimde yazdırır."""
    ent_coef = cfg["ppo"]["ent_coef"] if ent_coef is None else ent_coef
    env_cfg = load_env_config(cfg)
    if model_path is None:
        best, best_seed = np.inf, None
        for s in cfg["seeds"]:
            f = run_dir(cfg, use_mask, ent_coef, s) / "evaluations.npz"
            if f.exists():
                d = np.load(f)
                g = np.where(d["results"] > 0, d["ep_lengths"], env_cfg.max_turns + 1)
                v = g.mean(axis=1).min()
                if v < best:
                    best, best_seed = v, s
        if best_seed is None:
            raise FileNotFoundError("Eğitilmiş model bulunamadı; önce --mode train çalıştırın.")
        model_path = run_dir(cfg, use_mask, ent_coef, best_seed) / "best_model.zip"
        seed = best_seed
    print(f"Model: {model_path}")

    env = WordleEnv(config=env_cfg, split="test", seed=seed)
    model = MaskablePPO.load(model_path)
    agent = RichPPOAgent(model, use_mask=use_mask, deterministic=True, name="MaskablePPO")
    wins = 0
    for g in range(n_games):
        ep_seed = int(np.random.SeedSequence([seed, g]).generate_state(1)[0])
        obs, _ = env.reset(seed=ep_seed)
        print(f"\n=== Oyun {g + 1}  |  gizli kelime: {env.words[env._secret].upper()} ===")
        done = False
        while not done:
            before = env.n_candidates
            action = agent.act(obs, env)
            obs, _, term, trunc, info = env.step(action)
            pat = info["pattern"]
            squares = "".join(SQUARES[c] for c in pat)
            print(f"  {env.turn}. {env.words[action].upper()}  {squares}   kalan aday: {info['n_candidates']} (önce {before})")
            done = term or trunc
        wins += int(info["solved"])
        print("  -> " + (f"ÇÖZÜLDÜ ({env.turn} tahmin)" if info["solved"] else "ÇÖZÜLEMEDİ"))
    print(f"\n{wins}/{n_games} oyun çözüldü.")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mode", choices=["train", "evaluate", "ablation", "plot", "demo", "all"], default="train")
    ap.add_argument("--seeds", type=int, nargs="+", help="config'teki seed listesini geçersiz kıl")
    ap.add_argument("--timesteps", type=int, help="config'teki total_timesteps'i geçersiz kıl")
    ap.add_argument("--episodes", type=int, default=200, help="final evaluate() episode sayısı")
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
        train_many(cfg, list(dict.fromkeys(configs)), args.force)
    if args.mode in ("train", "evaluate", "ablation", "all"):
        eval_cfgs = [("MaskablePPO", True, ent)]
        if args.mode in ("ablation", "all"):
            eval_cfgs.append(("MaskablePPO (maskesiz)", False, ent))
            for e in cfg["ablation"]["ent_coefs"]:
                if e != ent:
                    eval_cfgs.append((f"MaskablePPO (ent={e:g})", True, e))
        evaluate_and_export(cfg, eval_cfgs, n_episodes=args.episodes, split="test")
    if args.mode in ("train", "ablation", "plot", "all"):
        make_plots(cfg)
    if args.mode in ("demo", "all"):
        demo(cfg, args.model)


if __name__ == "__main__":
    main()
