"""
Wordle ortamı (Gymnasium) ve ortak yardımcı fonksiyonlar.

Ortak arayüz:
    - feedback(guess, secret)       : standart Wordle geri bildirimi (tekrarlı harfler dahil)
    - WordleEnv(gym.Env)            : Discrete(N) aksiyon, 80 boyutlu gözlem, action_masks()
    - evaluate(agent, env, n, seed) : ortalama tahmin, çözme oranı, en kötü durum

Geri bildirim kodlaması (ternary):
    Her pozisyon için 0 = gri (yok), 1 = sarı (var, yanlış yer), 2 = yeşil (doğru yer).
    5 pozisyon -> kod = sum(f[i] * 3**i), 0..242 aralığı, uint8'e sığar.
    242 = tüm harfler yeşil = çözüldü.

Verimlilik:
    Tüm (tahmin, gizli) çiftleri için geri bildirim kodu bir kez NumPy ile
    hesaplanır: F[g, s] (N x N, uint8). Aday filtreleme tek satırdır:
        candidates &= (F[g] == code)
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Protocol, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config import ENV_CONFIG, EnvConfig

GRAY, YELLOW, GREEN = 0, 1, 2
N_LETTERS = 26


# ---------------------------------------------------------------------------
# Geri bildirim (feedback) fonksiyonları
# ---------------------------------------------------------------------------

def feedback(guess: str, secret: str) -> tuple[int, ...]:
    """Standart Wordle kurallarıyla geri bildirim döndürür.

    İki geçişli algoritma (tekrarlı harfleri doğru işler):
      1) Doğru yerdeki harfler yeşil olur ve gizli kelimedeki o harf "tüketilir".
      2) Kalan harfler soldan sağa gezilir; gizli kelimede tüketilmemiş aynı
         harf varsa sarı olur (ve tüketilir), yoksa gri kalır.

    Örnek: feedback("speed", "abide") -> (0, 0, 1, 0, 1)
           (ilk 'e' sarı, ikinci 'e' gri çünkü gizli kelimede tek 'e' var)
    """
    if len(guess) != len(secret):
        raise ValueError(f"Uzunluklar farklı: {guess!r} / {secret!r}")

    result = [GRAY] * len(guess)
    remaining: dict[str, int] = {}  # gizli kelimede henüz eşleşmemiş harf sayıları

    # 1. geçiş: yeşiller
    for i, (g, s) in enumerate(zip(guess, secret)):
        if g == s:
            result[i] = GREEN
        else:
            remaining[s] = remaining.get(s, 0) + 1

    # 2. geçiş: sarılar (soldan sağa, stok bitene kadar)
    for i, g in enumerate(guess):
        if result[i] == GRAY and remaining.get(g, 0) > 0:
            result[i] = YELLOW
            remaining[g] -= 1

    return tuple(result)


def encode_pattern(pattern: Sequence[int]) -> int:
    """(0/1/2, ...) geri bildirimini tek bir ternary tamsayıya çevirir."""
    return int(sum(int(f) * 3**i for i, f in enumerate(pattern)))


def decode_pattern(code: int, length: int = 5) -> tuple[int, ...]:
    """encode_pattern'in tersi."""
    return tuple((int(code) // 3**i) % 3 for i in range(length))


def pattern_to_emoji(pattern: Sequence[int]) -> str:
    """Geri bildirimi ekranda göstermek için emojiye çevirir."""
    return "".join("⬛🟨🟩"[f] for f in pattern)


# ---------------------------------------------------------------------------
# Kelime listesi ve ön hesaplanmış geri bildirim matrisi
# ---------------------------------------------------------------------------

def load_words(path: str, length: int = 5) -> list[str]:
    """Kelime dosyasını okur; küçük harfe çevirir, tekrarları atar, uzunluğu doğrular."""
    with open(path, encoding="utf-8") as f:
        words = [w.strip().lower() for w in f if w.strip()]
    words = list(dict.fromkeys(words))  # sırayı koruyarak tekrarları sil
    bad = [w for w in words if len(w) != length or not w.isascii() or not w.isalpha()]
    if bad:
        raise ValueError(f"Geçersiz kelimeler: {bad[:10]}")
    return words


def compute_feedback_matrix(words: Sequence[str], chunk: int = 256) -> np.ndarray:
    """F[g, s] = encode_pattern(feedback(words[g], words[s])) matrisini vektörel hesaplar.

    feedback() ile aynı kuralları NumPy ile uygular:
      - yeşil[k]  : guess[k] == secret[k]
      - avail[k]  : guess[k] harfinin gizli kelimenin yeşil OLMAYAN pozisyonlarındaki sayısı
      - prior[k]  : guess'te k'dan önce gelen, aynı harfli ve yeşil olmayan pozisyon sayısı
      - sarı[k]   : yeşil değil ve prior[k] < avail[k]
    Bellek için tahminler `chunk`'lar halinde işlenir.
    """
    W = np.array([[ord(c) - ord("a") for c in w] for w in words], dtype=np.int8)
    n, L = W.shape
    powers = (3 ** np.arange(L)).astype(np.int32)
    earlier = np.tril(np.ones((L, L), dtype=bool), k=-1)  # earlier[k, k'] = k' < k
    out = np.empty((n, n), dtype=np.uint8)

    for start in range(0, n, chunk):
        G = W[start:start + chunk]                       # (g, L)
        green = G[:, None, :] == W[None, :, :]           # (g, n, L)
        not_green = ~green

        # same[g, s, k, m]: guess harfi k == secret harfi m
        same = G[:, None, :, None] == W[None, :, None, :]
        avail = (same & not_green[:, :, None, :]).sum(-1)        # (g, n, L)

        # gsame[g, k, k']: guess harfi k == guess harfi k', k' < k
        gsame = (G[:, :, None] == G[:, None, :]) & earlier       # (g, L, L)
        prior = (gsame[:, None, :, :] & not_green[:, :, None, :]).sum(-1)  # (g, n, L)

        yellow = not_green & (prior < avail)
        codes = (green.astype(np.int32) * GREEN + yellow.astype(np.int32) * YELLOW) @ powers
        out[start:start + chunk] = codes.astype(np.uint8)

    return out


@lru_cache(maxsize=4)
def get_feedback_matrix(words: tuple[str, ...]) -> np.ndarray:
    """Aynı kelime listesi için matrisi bir kez hesaplayıp önbellekte tutar.

    (Eğitim ve test ortamları aynı matrisi paylaşır.)
    """
    matrix = compute_feedback_matrix(words)
    matrix.setflags(write=False)
    return matrix


def split_secrets(n_words: int, seed: int, test_fraction: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Gizli kelime indekslerini seed'e bağlı olarak eğitim/test kümelerine ayırır.

    Aynı seed her zaman aynı bölmeyi verir; böylece baseline'lar, DQN ve PPO
    aynı seed için aynı test kelimeleriyle değerlendirilir.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_words)
    n_test = int(round(n_words * test_fraction))
    return np.sort(perm[n_test:]), np.sort(perm[:n_test])


# ---------------------------------------------------------------------------
# Ortam
# ---------------------------------------------------------------------------

class WordleEnv(gym.Env):
    """Wordle'ı çözmeyi öğrenmek için Gymnasium ortamı.

    Aksiyon  : Discrete(N) -> words[action] tahmin edilir (N = tüm kelimeler).
    Gözlem   : float32, boyut 26*3 + 2 = 80
               [0:78]  her harf için 3 bit: [yok, var-yanlış-yerde, doğru-yerde]
               [78]    tur numarası / max_turns
               [79]    log(kalan aday sayısı) / log(N)
    Maske    : action_masks() -> şimdiye kadarki ipuçlarıyla tutarlı kelimeler True.
               (Maske tavsiye niteliğindedir; step() maskesiz aksiyonu da kabul eder,
               çünkü EntropySolver gibi ajanlar bilinçli olarak tutarsız kelime seçebilir.)
    Ödül     : her adım step_reward (-1); çözülürse +win_reward (+10);
               max_turns içinde çözülemezse +lose_reward (-10).
    split    : "train" / "test" / "all" -> gizli kelimenin çekildiği küme.
    seed     : hem eğitim/test bölmesini hem de gizli kelime seçimini belirler.
    """

    metadata = {"render_modes": ["ansi", "human"]}

    def __init__(
        self,
        config: EnvConfig = ENV_CONFIG,
        split: str = "train",
        seed: int = 0,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if split not in ("train", "test", "all"):
            raise ValueError(f"split 'train', 'test' veya 'all' olmalı, verilen: {split!r}")

        self.config = config
        self.split = split
        self.render_mode = render_mode

        self.words: list[str] = load_words(config.word_file, config.word_length)
        self.word_to_idx = {w: i for i, w in enumerate(self.words)}
        self.n_words = len(self.words)
        self.feedback_matrix = get_feedback_matrix(tuple(self.words))
        self.win_code = 3**config.word_length - 1  # tüm yeşil

        train_idx, test_idx = split_secrets(self.n_words, seed, config.test_fraction)
        self.secret_indices = {
            "train": train_idx,
            "test": test_idx,
            "all": np.arange(self.n_words),
        }[split]

        self.action_space = spaces.Discrete(self.n_words)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(N_LETTERS * 3 + 2,), dtype=np.float32
        )

        # Bölüm durumu (reset() içinde doldurulur)
        self.secret: int = -1
        self.turn: int = 0
        self.candidates = np.ones(self.n_words, dtype=bool)
        self.letter_state = np.zeros((N_LETTERS, 3), dtype=np.float32)
        self.history: list[tuple[int, int]] = []  # (tahmin indeksi, geri bildirim kodu)
        self.done = False

        # İlk reset'ten önce de tekrarlanabilir RNG
        self._np_random, _ = gym.utils.seeding.np_random(seed)

    # ----- Gymnasium API -------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """Yeni bölüm başlatır. options={"secret": "crane" veya indeks} ile gizli kelime sabitlenebilir."""
        super().reset(seed=seed)

        secret = (options or {}).get("secret")
        if secret is None:
            self.secret = int(self.np_random.choice(self.secret_indices))
        elif isinstance(secret, str):
            self.secret = self.word_to_idx[secret.lower()]
        else:
            self.secret = int(secret)

        self.turn = 0
        self.candidates = np.ones(self.n_words, dtype=bool)
        self.letter_state.fill(0.0)
        self.history = []
        self.done = False
        return self._get_obs(), self._get_info()

    def step(self, action):
        if self.done:
            raise RuntimeError("Bölüm bitti; step()'ten önce reset() çağırın.")
        guess = int(action)
        if not 0 <= guess < self.n_words:
            raise ValueError(f"Geçersiz aksiyon: {action}")

        was_consistent = bool(self.candidates[guess])
        code = int(self.feedback_matrix[guess, self.secret])

        # Durumu güncelle: tur, aday kümesi, harf bilgisi
        self.turn += 1
        self.history.append((guess, code))
        self.candidates &= self.feedback_matrix[guess] == code
        self._update_letter_state(self.words[guess], decode_pattern(code, self.config.word_length))

        # Ödül ve bitiş koşulu
        solved = code == self.win_code
        reward = self.config.step_reward
        if solved:
            reward += self.config.win_reward
        elif self.turn >= self.config.max_turns:
            reward += self.config.lose_reward
        terminated = solved or self.turn >= self.config.max_turns
        self.done = terminated

        info = self._get_info()
        info.update(guess=self.words[guess], pattern=code, solved=solved, consistent_guess=was_consistent)
        if self.render_mode == "human":
            print(self.render())
        # Wordle kuralı gereği 6. tur gerçek bir bitiştir (zaman sınırı değil) -> truncated=False
        return self._get_obs(), float(reward), terminated, False, info

    def action_masks(self) -> np.ndarray:
        """Önceki ipuçlarıyla tutarlı kelimeler için True (sb3-contrib MaskablePPO uyumlu)."""
        return self.candidates.copy()

    def render(self) -> str:
        lines = [
            f"{self.words[g].upper()}  {pattern_to_emoji(decode_pattern(c, self.config.word_length))}"
            for g, c in self.history
        ]
        lines.append(f"tur={self.turn}  aday={self.n_candidates}")
        return "\n".join(lines)

    # ----- Yardımcılar (baseline'lar da kullanır) ------------------------

    @property
    def n_candidates(self) -> int:
        return int(self.candidates.sum())

    def candidate_indices(self) -> np.ndarray:
        """Hâlâ gizli kelime olabilecek kelimelerin indeksleri."""
        return np.flatnonzero(self.candidates)

    def _update_letter_state(self, word: str, pattern: tuple[int, ...]) -> None:
        """26x3 harf bilgisini yeni geri bildirimle günceller.

        Tekrarlı harf inceliği: bir harf bu tahminde hem gri hem sarı/yeşil
        aldıysa (ör. 'speed' -> ikinci 'e' gri) harf "yok" sayılmaz.
        """
        seen_positive = {c for c, f in zip(word, pattern) if f != GRAY}
        for c, f in zip(word, pattern):
            li = ord(c) - ord("a")
            if f == GREEN:
                self.letter_state[li, 2] = 1.0
            elif f == YELLOW:
                self.letter_state[li, 1] = 1.0
            elif c not in seen_positive:
                self.letter_state[li, 0] = 1.0

    def _get_obs(self) -> np.ndarray:
        turn_feat = self.turn / self.config.max_turns
        cand_feat = np.log(max(self.n_candidates, 1)) / np.log(self.n_words)
        return np.concatenate(
            [self.letter_state.ravel(), np.array([turn_feat, cand_feat], dtype=np.float32)]
        ).astype(np.float32)

    def _get_info(self) -> dict[str, Any]:
        return {"turn": self.turn, "n_candidates": self.n_candidates, "secret": self.words[self.secret]}


# ---------------------------------------------------------------------------
# Değerlendirme
# ---------------------------------------------------------------------------

class Agent(Protocol):
    """Tüm ajanların uyduğu arayüz (baseline'lar, DQN, PPO sarmalayıcısı)."""

    def act(self, obs: np.ndarray, env: WordleEnv) -> int: ...


def play_episode(agent: Agent, env: WordleEnv, secret: int | str | None = None,
                 seed: int | None = None) -> tuple[int, bool, float]:
    """Tek bir oyun oynatır. Dönüş: (tahmin sayısı, çözüldü mü, toplam ödül)."""
    obs, _ = env.reset(seed=seed, options={"secret": secret} if secret is not None else None)
    if hasattr(agent, "reset"):
        agent.reset()
    total_reward, done, info = 0.0, False, {}
    while not done:
        action = agent.act(obs, env)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
    return env.turn, bool(info.get("solved", False)), total_reward


def evaluate(agent: Agent, env: WordleEnv, n_episodes: int | None = None, seed: int = 0) -> dict[str, float]:
    """Ajanı env'in gizli kelime kümesinde (genelde split="test") değerlendirir.

    n_episodes=None : kümedeki HER gizli kelime bir kez oynanır (deterministik, önerilen).
    n_episodes=k    : kümeden seed'e bağlı k kelime örneklenir.

    Döndürür:
        mean_guesses  : ortalama tahmin sayısı (çözülemeyen oyun max_turns+1 = 7 sayılır)
        solve_rate    : max_turns (6) içinde çözme oranı
        worst_guesses : en kötü durum tahmin sayısı (çözülemeyen varsa 7)
        mean_reward   : ortalama bölüm ödülü (öğrenme eğrileri için ek bilgi)
        n_episodes    : oynanan oyun sayısı
    """
    rng = np.random.default_rng(seed)
    pool = env.secret_indices
    if n_episodes is None:
        secrets = rng.permutation(pool)
    else:
        secrets = rng.choice(pool, size=n_episodes, replace=n_episodes > len(pool))

    fail_value = env.config.max_turns + 1
    guesses, solved_flags, rewards = [], [], []
    for i, secret in enumerate(secrets):
        n_guess, solved, ep_reward = play_episode(agent, env, int(secret), seed=seed if i == 0 else None)
        guesses.append(n_guess if solved else fail_value)
        solved_flags.append(solved)
        rewards.append(ep_reward)

    return {
        "mean_guesses": float(np.mean(guesses)),
        "solve_rate": float(np.mean(solved_flags)),
        "worst_guesses": int(np.max(guesses)),
        "mean_reward": float(np.mean(rewards)),
        "n_episodes": len(secrets),
    }
