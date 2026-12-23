"""
meta_controller.py
==================
Kelime yerine strateji (EntropySolver, Minimax, LetterFrequency, RandomConsistent)
seçen Tabular Q-Learning Meta-Kontrolcü ajanı.

Özellikler
----------
* Ayrıklaştırılmış durum: (kalan aday sayısı kovası, tur numarası 1-6, bilinen yeşil sayısı 0-5)
* Epsilon-greedy keşif/sömürü (üstel veya lineer decay)
* Öğrenme eğrisi kaydı (results/learning_curve.csv)
* Q-tablosunu CSV ve okunabilir Türkçe metin olarak dışa aktarma (results/q_policy.csv / .txt)
* Ablation çalışması (tur numarası çıkarılmış durum temsili)
* 5 seed üzerinde stratejilerin tek başına vs Meta-Kontrolcü karşılaştırması
* Hiperparametre taraması (alpha ve epsilon_decay için küçük grid search)
"""
import csv
import json
import os
from collections import defaultdict
from itertools import product
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Mevcut proje modüllerinden içe aktarmalar
from wordle_env import EnvConfig, WordleEnv, evaluate
from baselines import (
    EntropySolver,
    LetterFrequency,
    Minimax,
    RandomConsistent,
)


def load_config(config_path: str = "config.json") -> Tuple[EnvConfig, Dict[str, Any]]:
    """config.json dosyasından hem EnvConfig hem de Q-learning hiperparametrelerini okur."""
    rl_defaults: Dict[str, Any] = {
        "alpha": 0.1,
        "gamma": 0.95,
        "epsilon_start": 1.0,
        "epsilon_min": 0.05,
        "epsilon_decay": 0.995,
        "n_episodes": 2000,
        "eval_episodes": 100,
        "seeds": [0, 1, 2, 3, 4],
        "opening_word": "raise",
    }
    env_cfg = EnvConfig()
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        # EnvConfig alanları ile RL alanlarını ayır
        env_fields = {
            "step_reward",
            "win_reward",
            "lose_reward",
            "max_turns",
            "train_ratio",
            "words_path",
        }
        env_kwargs = {k: v for k, v in raw.items() if k in env_fields}
        env_cfg = EnvConfig(**env_kwargs)
        for k, v in raw.items():
            if k not in env_fields:
                rl_defaults[k] = v
    return env_cfg, rl_defaults


def get_candidate_bucket(n_candidates: int) -> str:
    """Kalan aday sayısını tabular Q-learning için ayrık kovalara böler."""
    if n_candidates <= 1:
        return "1"
    elif n_candidates == 2:
        return "2"
    elif 3 <= n_candidates <= 5:
        return "3-5"
    elif 6 <= n_candidates <= 15:
        return "6-15"
    elif 16 <= n_candidates <= 50:
        return "16-50"
    elif 51 <= n_candidates <= 200:
        return "51-200"
    else:
        return "200+"


def count_known_greens(obs: np.ndarray) -> int:
    """26x3 binary harf matrisinden bilinen yeşil (doğru yerde) harf sayısını çıkarır.

    Gözlem vektörünün ilk 78 elemanı 26x3'lük (yok, yanlış yer, doğru yer) matrisidir.
    """
    letter_matrix = obs[:78].reshape(26, 3)
    return int(np.sum(letter_matrix[:, 2] > 0.5))


class MetaControllerAgent:
    """Kelime yerine 4 temel stratejiden birini seçen Tabular Q-Learning ajanı.

    evaluate(agent, env, n_episodes, seed) ile uyumlu act(obs, env) arayüzüne sahiptir.
    """

    STRATEGY_NAMES = [
        "EntropySolver",
        "Minimax",
        "LetterFrequency",
        "RandomConsistent",
    ]

    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        decay_type: str = "exp",
        use_turn_in_state: bool = True,
        opening_word: Optional[str] = "raise",
        seed: int = 0,
    ):
        self.alpha = alpha                      # Öğrenme oranı
        self.gamma = gamma                      # İndirgeme faktörü
        self.epsilon = epsilon_start            # Güncel keşif oranı
        self.epsilon_start = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.decay_type = decay_type            # "exp" (üstel) veya "linear" (lineer)
        self.use_turn_in_state = use_turn_in_state  # False ise ablation modu
        self.rng = np.random.default_rng(seed)

        # baselines.py içindeki kurucu imzalarına uygun strateji nesneleri
        self.strategies = [
            EntropySolver(opening=opening_word),
            Minimax(),
            LetterFrequency(),
            RandomConsistent(seed=seed),
        ]
        self.n_actions = len(self.strategies)

        # Q-tablosu: state_tuple -> np.ndarray(4) (her strateji için Q değeri)
        self.q_table: Dict[Tuple, np.ndarray] = defaultdict(
            lambda: np.zeros(self.n_actions, dtype=np.float64)
        )

    def reset(self) -> None:
        """evaluate() çağrısı öncesi arayüz uyumluluğu için boş kanca."""
        pass

    def get_state(self, obs: np.ndarray, env: WordleEnv) -> Tuple:
        """Ortam ve gözlemden ayrıklaştırılmış durumu oluşturur.

        Normal   : (aday_kovası, tur_numarası, bilinen_yeşil_sayısı)
        Ablation : (aday_kovası, bilinen_yeşil_sayısı)
        """
        cand_bucket = get_candidate_bucket(env.n_candidates)

        # Tur numarası (1-6 aralığında sınırlandırılmış)
        turn = max(1, min(6, env.turn + 1))

        # Bilinen yeşil sayısı (0-5 aralığında sınırlandırılmış)
        n_greens = min(5, count_known_greens(obs))

        if self.use_turn_in_state:
            return (cand_bucket, turn, n_greens)
        return (cand_bucket, n_greens)

    def select_strategy_idx(self, state: Tuple, explore: bool = True) -> int:
        """Epsilon-greedy politikasıyla strateji indeksini (0-3) seçer."""
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        q_vals = self.q_table[state]
        max_q = np.max(q_vals)
        # Eşitlik durumunda rastgele seçim yaparak yanlılığı önle
        best_actions = np.flatnonzero(np.isclose(q_vals, max_q))
        return int(self.rng.choice(best_actions))

    def act(self, obs: np.ndarray, env: WordleEnv) -> int:
        """evaluate() fonksiyonu için deterministik (exploit) aksiyon seçimi."""
        state = self.get_state(obs, env)
        strat_idx = self.select_strategy_idx(state, explore=False)
        return self.strategies[strat_idx].act(obs, env)

    def update(
        self,
        state: Tuple,
        action_idx: int,
        reward: float,
        next_state: Tuple,
        done: bool,
    ) -> None:
        """Standart Tabular Q-Learning güncelleme kuralı (TD hatası ile)."""
        best_next_q = 0.0 if done else float(np.max(self.q_table[next_state]))
        td_target = reward + self.gamma * best_next_q
        td_error = td_target - self.q_table[state][action_idx]
        self.q_table[state][action_idx] += self.alpha * td_error

    def decay_epsilon(self, episode: int, total_episodes: int) -> None:
        """Epsilon değerini üstel veya lineer olarak minimum seviyeye kadar azaltır."""
        if self.decay_type == "linear":
            frac = min(1.0, episode / max(1, total_episodes))
            self.epsilon = max(
                self.epsilon_min,
                self.epsilon_start - frac * (self.epsilon_start - self.epsilon_min),
            )
        else:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def train(
        self, env: WordleEnv, n_episodes: int = 2000, verbose: bool = True
    ) -> List[int]:
        """Q-Learning eğitim döngüsü. Her episode'daki tahmin sayısını döndürür."""
        guesses_per_ep: List[int] = []

        for ep in range(1, n_episodes + 1):
            obs, _ = env.reset()
            done = False
            steps = 0

            while not done:
                state = self.get_state(obs, env)
                strat_idx = self.select_strategy_idx(state, explore=True)
                # Seçilen stratejinin önerdiği kelimeyi ortama uygula
                word_action = self.strategies[strat_idx].act(obs, env)

                next_obs, reward, terminated, truncated, _ = env.step(word_action)
                done = terminated or truncated
                steps += 1

                next_state = self.get_state(next_obs, env)
                self.update(state, strat_idx, float(reward), next_state, done)
                obs = next_obs

            guesses_per_ep.append(steps)
            self.decay_epsilon(ep, n_episodes)

            if verbose and ep % 500 == 0:
                avg_100 = float(np.mean(guesses_per_ep[-100:]))
                print(
                    f"Episode {ep:4d}/{n_episodes} | "
                    f"Son 100 Ort. Tahmin: {avg_100:.3f} | "
                    f"Epsilon: {self.epsilon:.3f} | "
                    f"Durum Sayısı: {len(self.q_table)}"
                )

        return guesses_per_ep

    def export_policy(
        self,
        csv_path: str = "results/q_policy.csv",
        txt_path: str = "results/q_policy.txt",
    ) -> None:
        """Öğrenilen Q tablosunu CSV ve hocaya sunulabilir okunabilir metin dosyasına döker."""
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        sorted_states = sorted(self.q_table.keys())

        with open(csv_path, "w", newline="", encoding="utf-8") as cf, open(
            txt_path, "w", encoding="utf-8"
        ) as tf:
            writer = csv.writer(cf)
            if self.use_turn_in_state:
                writer.writerow(
                    ["aday_kovasi", "tur", "bilinen_yesil", "secilen_strateji", "q_degerleri"]
                )
            else:
                writer.writerow(
                    ["aday_kovasi", "bilinen_yesil", "secilen_strateji", "q_degerleri"]
                )

            tf.write("=== Q-LEARNING META-KONTROLCÜ POLİTİKASI ===\n\n")
            for state in sorted_states:
                q_vals = self.q_table[state]
                best_idx = int(np.argmax(q_vals))
                best_name = self.STRATEGY_NAMES[best_idx]
                q_str = ", ".join(
                    f"{n}:{v:.2f}" for n, v in zip(self.STRATEGY_NAMES, q_vals)
                )

                if self.use_turn_in_state:
                    cand_bucket, turn, greens = state
                    writer.writerow([cand_bucket, turn, greens, best_name, q_str])
                    tf.write(
                        f"tur {turn}, {cand_bucket} aday, {greens} yeşil -> {best_name}\n"
                    )
                else:
                    cand_bucket, greens = state
                    writer.writerow([cand_bucket, greens, best_name, q_str])
                    tf.write(f"{cand_bucket} aday, {greens} yeşil -> {best_name}\n")


def save_learning_curve(
    guesses: List[int],
    out_path: str = "results/learning_curve.csv",
    window: int = 100,
) -> None:
    """Episode başına tahmin sayısını ve hareketli ortalamasını CSV dosyasına kaydeder."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "guesses", f"moving_avg_{window}"])
        for i, g in enumerate(guesses, start=1):
            start_idx = max(0, i - window)
            ma = float(np.mean(guesses[start_idx:i]))
            writer.writerow([i, g, round(ma, 4)])


def run_comparison(
    env_cfg: EnvConfig,
    meta_agent: MetaControllerAgent,
    ablation_agent: MetaControllerAgent,
    seeds: List[int],
    eval_episodes: int = 100,
    opening_word: Optional[str] = "raise",
    out_path: str = "results/meta_comparison.csv",
) -> None:
    """Tek başına stratejiler, Tam Meta-Kontrolcü ve Ablation ajanını 5 seed üzerinde karşılaştırır."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    agents: Dict[str, Any] = {
        "EntropySolver": EntropySolver(opening=opening_word),
        "Minimax": Minimax(),
        "LetterFrequency": LetterFrequency(),
        "RandomConsistent": RandomConsistent(seed=seeds[0]),
        "MetaController (Full)": meta_agent,
        "MetaController (No-Turn Ablation)": ablation_agent,
    }

    rows = []
    print("\n=== TEST KÜMESİ KARŞILAŞTIRMASI (5 SEED) ===")
    for name, agent in agents.items():
        avg_guesses_list, solve_rates, worst_cases = [], [], []
        for s in seeds:
            test_env = WordleEnv(config=env_cfg, split="test", seed=s)
            res = evaluate(agent, test_env, n_episodes=eval_episodes, seed=s)
            avg_guesses_list.append(res["mean_guesses"])
            solve_rates.append(res["solve_rate"])
            worst_cases.append(res["worst_case"])

        mean_g = float(np.mean(avg_guesses_list))
        std_g = float(np.std(avg_guesses_list))
        mean_sr = float(np.mean(solve_rates))
        max_worst = int(np.max(worst_cases))

        print(
            f"{name:34s} | Ort. Tahmin: {mean_g:.3f} ± {std_g:.3f} | "
            f"Çözme Oranı: %{mean_sr*100:.1f} | En Kötü: {max_worst}"
        )
        rows.append([name, round(mean_g, 4), round(std_g, 4), round(mean_sr, 4), max_worst])

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["agent", "mean_guesses", "std_guesses", "solve_rate", "worst_case"])
        writer.writerows(rows)


def run_grid_search(
    train_env: WordleEnv,
    test_env: WordleEnv,
    alphas: List[float] = [0.05, 0.1, 0.2],
    decays: List[float] = [0.99, 0.995, 0.998],
    n_episodes: int = 800,
    eval_episodes: int = 50,
    seed: int = 0,
    opening_word: Optional[str] = "raise",
    out_path: str = "results/grid_search.csv",
) -> Tuple[float, float]:
    """alpha ve epsilon_decay kombinasyonları üzerinde küçük bir grid search yapar."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    print("\n=== HİPERPARAMETRE TARAMASI (GRID SEARCH) ===")
    best_score = float("inf")
    best_params = (alphas[0], decays[0])
    rows = []

    for alpha, decay in product(alphas, decays):
        agent = MetaControllerAgent(
            alpha=alpha,
            epsilon_decay=decay,
            opening_word=opening_word,
            seed=seed,
        )
        agent.train(train_env, n_episodes=n_episodes, verbose=False)
        res = evaluate(agent, test_env, n_episodes=eval_episodes, seed=seed)
        avg_g, solve_r, worst = res["mean_guesses"], res["solve_rate"], res["worst_case"]
        print(
            f"alpha={alpha:.2f}, decay={decay:.3f} -> "
            f"Ort. Tahmin: {avg_g:.3f} | Çözme: %{solve_r*100:.1f}"
        )
        rows.append([alpha, decay, round(avg_g, 4), round(solve_r, 4), worst])
        if avg_g < best_score:
            best_score = avg_g
            best_params = (alpha, decay)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["alpha", "epsilon_decay", "avg_guesses", "solve_rate", "worst_case"])
        writer.writerows(rows)

    print(f"En iyi parametreler: alpha={best_params[0]}, epsilon_decay={best_params[1]}")
    return best_params


def main() -> None:
    """Ana akış: eğitim, politika çıktısı, ablation, karşılaştırma ve grid search."""
    env_cfg, rl_cfg = load_config("config.json")
    os.makedirs("results", exist_ok=True)

    base_seed = rl_cfg["seeds"][0]
    opening = rl_cfg.get("opening_word", "raise")

    # Ortamları oluştur (wordle_env.py ile tam uyumlu: config, split, seed)
    train_env = WordleEnv(config=env_cfg, split="train", seed=base_seed)
    test_env = WordleEnv(config=env_cfg, split="test", seed=base_seed)

    # 1. Tam Meta-Kontrolcü Eğitimi
    print(">>> Tam Meta-Kontrolcü eğitiliyor (durum: aday, tur, yeşil)...")
    meta_agent = MetaControllerAgent(
        alpha=rl_cfg["alpha"],
        gamma=rl_cfg["gamma"],
        epsilon_start=rl_cfg["epsilon_start"],
        epsilon_min=rl_cfg["epsilon_min"],
        epsilon_decay=rl_cfg["epsilon_decay"],
        use_turn_in_state=True,
        opening_word=opening,
        seed=base_seed,
    )
    guesses_log = meta_agent.train(train_env, n_episodes=rl_cfg["n_episodes"])
    save_learning_curve(guesses_log, "results/learning_curve.csv", window=100)
    meta_agent.export_policy("results/q_policy.csv", "results/q_policy.txt")

    # 2. Ablation Eğitimi (tur numarası çıkarılmış)
    print("\n>>> Ablation Meta-Kontrolcü eğitiliyor (tur numarası yok)...")
    ablation_agent = MetaControllerAgent(
        alpha=rl_cfg["alpha"],
        gamma=rl_cfg["gamma"],
        epsilon_start=rl_cfg["epsilon_start"],
        epsilon_min=rl_cfg["epsilon_min"],
        epsilon_decay=rl_cfg["epsilon_decay"],
        use_turn_in_state=False,
        opening_word=opening,
        seed=base_seed,
    )
    ablation_agent.train(train_env, n_episodes=rl_cfg["n_episodes"])
    ablation_agent.export_policy(
        "results/q_policy_ablation.csv", "results/q_policy_ablation.txt"
    )

    # 3. 5 Seed Karşılaştırma
    run_comparison(
        env_cfg,
        meta_agent,
        ablation_agent,
        seeds=rl_cfg["seeds"],
        eval_episodes=rl_cfg["eval_episodes"],
        opening_word=opening,
        out_path="results/meta_comparison.csv",
    )

    # 4. Küçük Grid Search
    run_grid_search(
        train_env,
        test_env,
        seed=base_seed,
        opening_word=opening,
    )


if __name__ == "__main__":
    main()