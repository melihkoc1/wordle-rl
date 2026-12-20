"""
Projenin tüm ayarları tek yerde.

Ödül parametreleri, kelime dosyası, eğitim/test oranı ve DQN hiperparametreleri
buradan okunur. Bir deneyi değiştirmek için kodu değil bu dosyayı düzenleyin
(ya da `dataclasses.replace(ENV_CONFIG, win_reward=20)` gibi kopyasını oluşturun).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"

# Tüm deneylerde kullanılan 5 seed (baseline'lar, DQN, PPO aynı listeyi kullanmalı).
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)


@dataclass(frozen=True)
class EnvConfig:
    """WordleEnv ayarları."""

    word_file: str = str(PROJECT_DIR / "words.txt")
    word_length: int = 5
    max_turns: int = 6
    # Ödüller: her adımda step_reward, çözülünce ek olarak win_reward,
    # max_turns içinde çözülemezse ek olarak lose_reward.
    step_reward: float = -1.0
    win_reward: float = 10.0
    lose_reward: float = -10.0
    # Gizli kelimelerin test kümesine ayrılan oranı (%80 eğitim / %20 test).
    test_fraction: float = 0.2


@dataclass(frozen=True)
class BaselineConfig:
    """Baseline ajan ayarları."""

    # EntropySolver ve RuleBasedExpert'in sabit açılış kelimesi.
    # words.txt içinde ilk turda beklenen bilgi kazancı en yüksek kelime (~5.88 bit).
    opening_word: str = "alert"


@dataclass(frozen=True)
class DQNConfig:
    """Maskeli Dueling Double DQN hiperparametreleri."""

    total_timesteps: int = 30_000
    buffer_size: int = 50_000
    batch_size: int = 64
    learning_rate: float = 5e-4
    gamma: float = 0.99
    hidden_sizes: tuple[int, ...] = (256, 256)
    learning_starts: int = 1_000      # bu adımdan önce sadece veri toplanır
    train_freq: int = 1               # kaç ortam adımında bir güncelleme
    gradient_steps: int = 1           # her güncellemede kaç gradyan adımı
    max_grad_norm: float = 10.0       # gradient clipping eşiği

    # Hedef ağ: "soft" -> her güncellemede Polyak (tau), "hard" -> periyodik kopya.
    target_update: str = "soft"
    tau: float = 0.005
    target_update_interval: int = 1_000  # sadece "hard" modda kullanılır

    # Epsilon-greedy: eps_start'tan eps_end'e,
    # toplam adımların eps_decay_fraction kadarında doğrusal azalır.
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_fraction: float = 0.5

    # Ablation anahtarları.
    double: bool = True
    dueling: bool = True

    # Aksiyon kafası:
    #   "index"         -> her kelime için ayrı çıkış nöronu (kelimeleri ezberleyebilir)
    #   "word_features" -> Q(s,a) = <φ(s), ψ(harf özellikleri(a))>; kelimeler arası genelleme
    action_head: str = "index"
    action_embed_dim: int = 64

    # Öğrenme eğrisi: her eval_freq adımda test kümesinde değerlendirme.
    eval_freq: int = 2_000
    n_eval_episodes: int | None = None  # None -> tüm test kelimeleri


ENV_CONFIG = EnvConfig()
BASELINE_CONFIG = BaselineConfig()
DQN_CONFIG = DQNConfig()

# Ablation: tam model + her bileşeni tek tek kapatan 2 varyant = 3 çalıştırma.
DQN_ABLATIONS: dict[str, dict] = {
    "full": {"double": True, "dueling": True},
    "no_double": {"double": False, "dueling": True},
    "no_dueling": {"double": True, "dueling": False},
}

# Ablation dışı ek deney: kelime özellikli aksiyon kafası (genelleme sorunu için).
DQN_EXTRA_VARIANTS: dict[str, dict] = {
    # lr=1e-4: seed 0 üzerinde denenen 6 ayar içinde en iyisi; 60k adımla çalıştırın.
    "word_features": {"double": True, "dueling": True, "action_head": "word_features", "learning_rate": 1e-4},
}
