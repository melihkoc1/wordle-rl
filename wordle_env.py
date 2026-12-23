"""
wordle_env.py
=============
Wordle pekiştirmeli öğrenme ortamı (Gymnasium) ve ortak yardımcılar.

İçerik
------
* EnvConfig            : Ödül/tur/bölme parametreleri (config.json'dan okunur).
* feedback()           : Standart Wordle geri bildirimi (tekrarlı harfler dahil).
* build_feedback_matrix: N x N, uint8, üçlü (ternary) kodlanmış geri bildirim matrisi.
* WordleEnv            : Gymnasium ortamı (Discrete(N) aksiyon, action_masks()).
* evaluate()           : Ortak değerlendirme fonksiyonu.
* ModelAgent           : SB3 / sb3-contrib modelini act(obs, env) arayüzüne saran sarmalayıcı.

Geri bildirim kodlaması
-----------------------
Her konum için 0 = harf yok (gri), 1 = var ama yanlış yerde (sarı), 2 = doğru yerde (yeşil).
5 konum üçlü tabanda tek sayıya kodlanır: code = sum(durum[i] * 3**i), 0..242.
Hepsi yeşil (çözüm) = 242.

Ödül tanımı
-----------
Her adımda `step_reward` (-1) verilir. Tahmin doğruysa ayrıca `win_reward` (+10),
son turda hâlâ çözülmediyse ayrıca `lose_reward` (-10) eklenir.
(Yani kazanılan adımın ödülü -1 + 10 = 9, kaybedilen son adımın ödülü -1 - 10 = -11.)
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding

# Ortam sabitleri
WORD_LEN = 5                        # Wordle kelime uzunluğu
N_LETTERS = 26                      # İngilizce alfabe harf sayısı (a-z)
N_PATTERNS = 3 ** WORD_LEN          # 3^5 = 243 olası geri bildirim kalıbı
ALL_GREEN = N_PATTERNS - 1          # 242 -> (2, 2, 2, 2, 2) = tam eşleşme (çözüm)
_WORD_RE = re.compile(r"[a-z]{5}")  # Geçerli kelime formatı doğrulaması


# --------------------------------------------------------------------------- #
# Konfigürasyon
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EnvConfig:
    """Ortam parametreleri. JSON dosyasından okunabilir (EnvConfig.from_json)."""
    step_reward: float = -1.0       # Her tahmin adımında verilen ceza
    win_reward: float = 10.0        # Kelime doğru bulunduğunda eklenen ödül
    lose_reward: float = -10.0      # max_turns sonunda bulunamadığında eklenen ceza
    max_turns: int = 6              # Maksimum tahmin hakkı
    train_ratio: float = 0.8        # Eğitim kümesi oranı (%80 eğitim / %20 test)
    words_path: str = "words.txt"   # Kelime listesi dosya yolu

    @classmethod
    def from_json(cls, path: str | Path) -> "EnvConfig":
        """Belirtilen JSON dosyasından EnvConfig nesnesi oluşturur."""
        with open(path, encoding="utf-8") as f:
            return cls(**json.load(f))


# --------------------------------------------------------------------------- #
# Kelime listesi
# --------------------------------------------------------------------------- #
def clean_words(raw: Sequence[str]) -> list[str]:
    """Küçük harfe çevirir, doğrular, tekrarları atar ve sıralar (deterministik indeks)."""
    unique: dict[str, None] = {}
    for w in raw:
        w = w.strip().lower()
        if not w:
            continue
        if not _WORD_RE.fullmatch(w):
            raise ValueError(f"Geçersiz kelime (5 harfli a-z olmalı): {w!r}")
        unique[w] = None
    return sorted(unique)


def load_words(path: str | Path) -> list[str]:
    """words.txt dosyasını okur ve temizlenmiş kelime listesi döndürür."""
    return clean_words(Path(path).read_text(encoding="utf-8").split())


def split_indices(n_words: int, train_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Kelime indekslerini seed'e bağlı olarak ayrık eğitim / test kümelerine böler."""
    perm = np.random.default_rng(seed).permutation(n_words)
    n_train = int(round(n_words * train_ratio))
    return np.sort(perm[:n_train]), np.sort(perm[n_train:])


# --------------------------------------------------------------------------- #
# Geri bildirim (feedback)
# --------------------------------------------------------------------------- #
def feedback(guess: str, secret: str) -> tuple[int, ...]:
    """Standart Wordle kurallarıyla geri bildirim üretir.

    Algoritma iki geçişlidir:
      1) Yeşilleri (doğru konum) işaretle; yeşil olmayan gizli harfleri say.
      2) Soldan sağa, yeşil olmayan her tahmin harfi için sayaç > 0 ise sarı ver ve sayacı azalt.
    Böylece tekrarlı harfler gizli kelimedeki adetlerinden fazla işaretlenmez.
    """
    if len(guess) != WORD_LEN or len(secret) != WORD_LEN:
        raise ValueError("guess ve secret 5 harfli olmalı")
    result = [0] * WORD_LEN
    remaining: Counter[str] = Counter()

    # 1. geçiş: Tam eşleşmeleri (yeşil = 2) işaretle, kalan gizli harfleri say
    for i, (g, s) in enumerate(zip(guess, secret)):
        if g == s:
            result[i] = 2
        else:
            remaining[s] += 1

    # 2. geçiş: Kalan harflerden yanlış konumda eşleşenleri (sarı = 1) işaretle
    for i, g in enumerate(guess):
        if result[i] == 0 and remaining[g] > 0:
            result[i] = 1
            remaining[g] -= 1
    return tuple(result)


def encode_feedback(pattern: Sequence[int]) -> int:
    """(0/1/2)x5 kalıbını üçlü tabanda 0..242 arası tek sayıya çevirir."""
    return sum(int(p) * 3 ** i for i, p in enumerate(pattern))


def decode_feedback(code: int) -> tuple[int, ...]:
    """encode_feedback'in tersi: 0..242 tamsayısını 5'li (0/1/2) tuple'a çevirir."""
    return tuple((int(code) // 3 ** i) % 3 for i in range(WORD_LEN))


def words_to_array(words: Sequence[str]) -> np.ndarray:
    """Kelimeleri (N, 5) int8 harf indeksi (a=0 ... z=25) dizisine çevirir."""
    return np.array([[ord(c) - 97 for c in w] for w in words], dtype=np.int8)


def build_feedback_matrix(words: Sequence[str], chunk: int = 128) -> np.ndarray:
    """F[g, s] = tahmin g, gizli kelime s için üçlü kodlu geri bildirim (uint8, N x N).

    feedback() ile aynı kuralları NumPy ile vektörel uygular. Bellek için tahminler
    `chunk` parçalar halinde işlenir.
    """
    arr = words_to_array(words)                                   # (N, 5)
    n = len(arr)
    # Gizli kelimelerin one-hot temsili: (N, 5, 26)
    onehot = (arr[:, :, None] == np.arange(N_LETTERS)).astype(np.int8)
    matrix = np.zeros((n, n), dtype=np.uint8)
    si = np.arange(n)[None, :]

    for start in range(0, n, chunk):
        g = arr[start:start + chunk]                              # (c, 5) tahmin bloğu
        c = len(g)
        # Doğrudan eşleşen (yeşil) konumlar: (c, N, 5)
        green = g[:, None, :] == arr[None, :, :]
        # Yeşil olmayan gizli harflerin sayısı: counts[g, s, harf]
        counts = np.einsum("sjl,gsj->gsl", onehot, (~green).astype(np.int8)).astype(np.int8)
        gi = np.arange(c)[:, None]
        codes = np.zeros((c, n), dtype=np.uint16)

        # Soldan sağa sarı ataması ve sayaç düşürme
        for i in range(WORD_LEN):
            li = g[:, i][:, None].astype(np.int64)
            avail = counts[gi, si, li]                            # (c, N) kalan uygun harf sayısı
            yellow = (~green[:, :, i]) & (avail > 0)
            counts[gi, si, li] = avail - yellow                   # tüketilen harfi düş
            codes += (green[:, :, i].astype(np.uint16) * 2 + yellow) * (3 ** i)
        matrix[start:start + c] = codes.astype(np.uint8)
    return matrix


@lru_cache(maxsize=4)
def _cached_matrix(words: tuple[str, ...]) -> np.ndarray:
    """Aynı kelime listesi için matrisi tekrar hesaplamamak için önbellek (salt-okunur)."""
    m = build_feedback_matrix(words)
    m.setflags(write=False)
    return m


# --------------------------------------------------------------------------- #
# Gymnasium ortamı
# --------------------------------------------------------------------------- #
class WordleEnv(gym.Env):
    """Wordle ortamı.

    Aksiyon     : Discrete(N) -> kelime listesindeki indeks (tüm kelimeler tahmin edilebilir).
    Gözlem      : Box(80,) float32
                    obs[:78].reshape(26, 3) -> harf başına [yok, var-yanlış yerde, doğru yerde] (binary)
                    obs[78] -> tur numarası / max_turns
                    obs[79] -> log(kalan aday sayısı) / log(N)
    Maske       : action_masks() -> önceki ipuçlarıyla tutarlı kelimeler True.
    Gizli kelime: `split`'e göre eğitim/test kümesinden her episode'da rastgele seçilir.
                  Aday kümesi her zaman TÜM kelime listesidir (ajan bölünmeyi bilmez).
    Seed        : `seed` kurucu argümanı eğitim/test bölünmesini belirler;
                  reset(seed=...) episode'un gizli kelime seçimini belirler.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        words: Sequence[str] | None = None,
        config: EnvConfig | None = None,
        split: str = "train",
        seed: int = 0,
        render_mode: str | None = None,
    ):
        super().__init__()
        if split not in ("train", "test", "all"):
            raise ValueError("split 'train', 'test' veya 'all' olmalı")
        self.config = config or EnvConfig()
        self.split = split
        self.render_mode = render_mode

        # Kelime listesi ve yardımcı yapılar
        self._words: list[str] = clean_words(words) if words is not None else load_words(self.config.words_path)
        self._n = len(self._words)
        self._word_arr = words_to_array(self._words)
        self._index = {w: i for i, w in enumerate(self._words)}
        self._F = _cached_matrix(tuple(self._words))              # (N, N) uint8 önbellekli matris
        self._log_n = max(math.log(self._n), 1e-9)                # Log-normalizasyon sabiti

        # Eğitim / test ayrımı
        train_idx, test_idx = split_indices(self._n, self.config.train_ratio, seed)
        self.train_indices, self.test_indices = train_idx, test_idx
        self._pool = {"train": train_idx, "test": test_idx, "all": np.arange(self._n)}[split]

        # Gymnasium aksiyon ve gözlem uzayları
        self.action_space = spaces.Discrete(self._n)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(N_LETTERS * 3 + 2,), dtype=np.float32)
        self._np_random, _ = seeding.np_random(seed)              # reset(seed=None) için tekrarlanabilirlik

        # Episode durumu değişkenleri
        self._secret = -1
        self._turn = 0
        self._done = True
        self._cand = np.ones(self._n, dtype=bool)
        self._guessed = np.zeros(N_LETTERS, dtype=bool)
        self._yellow = np.zeros(N_LETTERS, dtype=bool)
        self._green = np.zeros(N_LETTERS, dtype=bool)
        self._history: list[tuple[int, int]] = []                 # (tahmin indeksi, kod)

    # ------------------------- Genel erişimciler ------------------------- #
    @property
    def words(self) -> list[str]:
        """Ortamda kullanılan sıralı kelime listesi."""
        return self._words

    @property
    def n_words(self) -> int:
        """Toplam kelime sayısı (N)."""
        return self._n

    @property
    def word_array(self) -> np.ndarray:
        """(N, 5) harf indeksleri dizisi."""
        return self._word_arr

    @property
    def word_to_index(self) -> dict[str, int]:
        """Kelimeden indekse eşleme sözlüğü."""
        return self._index

    @property
    def feedback_matrix(self) -> np.ndarray:
        """Önceden hesaplanmış N x N uint8 geri bildirim matrisi (salt-okunur)."""
        return self._F

    @property
    def turn(self) -> int:
        """Şimdiye kadar yapılan tahmin sayısı."""
        return self._turn

    @property
    def candidate_indices(self) -> np.ndarray:
        """Önceki ipuçlarıyla tutarlı kelime indeksleri."""
        return np.flatnonzero(self._cand)

    @property
    def n_candidates(self) -> int:
        """Kalan tutarlı aday sayısı."""
        return int(self._cand.sum())

    @property
    def history(self) -> list[tuple[int, int]]:
        """Bu episode'da yapılan (tahmin_indeksi, geri_bildirim_kodu) geçmişi."""
        return list(self._history)

    def action_masks(self) -> np.ndarray:
        """sb3-contrib MaskablePPO uyumlu maske: tutarlı kelimeler True."""
        return self._cand.copy()

    # ----------------------------- Gymnasium ----------------------------- #
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Yeni episode başlatır. options={'secret': kelime veya indeks} ile gizli kelime zorlanabilir."""
        super().reset(seed=seed)
        if options and "secret" in options:
            s = options["secret"]
            self._secret = self._index[s] if isinstance(s, str) else int(s)
        else:
            self._secret = int(self.np_random.choice(self._pool))

        # Episode durumunu sıfırla
        self._turn = 0
        self._done = False
        self._cand = np.ones(self._n, dtype=bool)
        self._guessed[:] = False
        self._yellow[:] = False
        self._green[:] = False
        self._history = []
        return self._obs(), {"n_candidates": self._n}

    def step(self, action: int):
        """Bir tahmin adımı uygular; (obs, reward, terminated, truncated, info) döndürür."""
        if self._done:
            raise RuntimeError("Episode bitti; önce reset() çağırın.")
        action = int(action)
        if not 0 <= action < self._n:
            raise ValueError(f"Geçersiz aksiyon: {action}")

        # O(N) aday filtreleme: sadece F[action] satırı gizli kelimeyle aynı kodu veren kelimeler kalır.
        code = int(self._F[action, self._secret])
        self._cand &= self._F[action] == code
        self._turn += 1
        self._history.append((action, code))
        self._update_letter_state(action, code)

        # Ödül ve bitiş koşulu hesabı
        solved = code == ALL_GREEN
        out_of_turns = self._turn >= self.config.max_turns
        reward = self.config.step_reward
        if solved:
            reward += self.config.win_reward
        elif out_of_turns:
            reward += self.config.lose_reward

        self._done = solved or out_of_turns
        info = {
            "pattern": decode_feedback(code),
            "n_candidates": self.n_candidates,
            "solved": solved,
        }
        if self._done:
            info["secret"] = self._words[self._secret]
        # Oyun sonu gerçek bir terminal durumdur (tur sayısı gözlemde olduğu için truncation değil).
        return self._obs(), float(reward), self._done, False, info

    def render(self):
        """Mevcut tahmin geçmişini ANSI emojileriyle (⬛/🟨/🟩) metin olarak döndürür."""
        if self.render_mode != "ansi":
            return None
        sym = {0: "⬛", 1: "🟨", 2: "🟩"}
        lines = []
        for a, code in self._history:
            lines.append(f"{self._words[a]}  " + "".join(sym[p] for p in decode_feedback(code)))
        return "\n".join(lines)

    # ------------------------------ Yardımcı ----------------------------- #
    def _update_letter_state(self, action: int, code: int) -> None:
        """Harf bazlı bilgi bayraklarını (yeşil / sarı / denenmiş) günceller."""
        for letter, state in zip(self._word_arr[action], decode_feedback(code)):
            self._guessed[letter] = True
            if state == 2:
                self._green[letter] = True
            elif state == 1:
                self._yellow[letter] = True

    def _obs(self) -> np.ndarray:
        """Mevcut ortam durumundan 80 boyutlu float32 gözlem vektörünü üretir."""
        # "yok" = denenmiş ama hiç sarı/yeşil görülmemiş harf
        absent = self._guessed & ~self._green & ~self._yellow
        letters = np.stack([absent, self._yellow, self._green], axis=1).astype(np.float32)  # (26, 3)
        turn = self._turn / self.config.max_turns
        cand = math.log(max(self.n_candidates, 1)) / self._log_n
        return np.concatenate([letters.ravel(), [turn, cand]]).astype(np.float32)


# --------------------------------------------------------------------------- #
# Değerlendirme
# --------------------------------------------------------------------------- #
def evaluate(agent, env: WordleEnv, n_episodes: int = 100, seed: int = 0) -> dict:
    """Ajanı `env` üzerinde n_episodes kez oynatır.

    Her episode'un seed'i (seed, episode_no)'dan türetilir; aynı seed ile farklı ajanlar
    aynı gizli kelimeleri görür (eşleştirilmiş karşılaştırma).

    Döndürür:
      mean_guesses : ortalama tahmin sayısı (çözemeyen episode = max_turns + 1 sayılır)
      solve_rate   : max_turns (6) tahminde çözme oranı
      worst_case   : en kötü durum tahmin sayısı (çözemediyse max_turns + 1)
      mean_reward  : episode başına ortalama toplam ödül
      n_episodes   : episode sayısı
    """
    max_turns = env.config.max_turns
    guesses, solved_flags, rewards = [], [], []
    for ep in range(n_episodes):
        ep_seed = int(np.random.SeedSequence([seed, ep]).generate_state(1)[0])
        obs, _ = env.reset(seed=ep_seed)
        if hasattr(agent, "reset"):
            agent.reset()
        done, total, info = False, 0.0, {}
        while not done:
            obs, r, terminated, truncated, info = env.step(agent.act(obs, env))
            total += r
            done = terminated or truncated
        solved = bool(info["solved"])
        guesses.append(env.turn if solved else max_turns + 1)
        solved_flags.append(solved)
        rewards.append(total)
    return {
        "mean_guesses": float(np.mean(guesses)),
        "solve_rate": float(np.mean(solved_flags)),
        "worst_case": int(np.max(guesses)),
        "mean_reward": float(np.mean(rewards)),
        "n_episodes": n_episodes,
    }


class ModelAgent:
    """SB3 / sb3-contrib modelini act(obs, env) arayüzüne saran sarmalayıcı.

    MaskablePPO için maske otomatik geçirilir; maskesiz modellerde (PPO, DQN...) yok sayılır.
    """

    def __init__(self, model, deterministic: bool = True, name: str = "model"):
        self.model, self.deterministic, self.name = model, deterministic, name

    def act(self, obs, env) -> int:
        """Modelden tahmin üretir; aksiyon maskesi destekleniyorsa otomatik geçirir."""
        try:
            action, _ = self.model.predict(obs, action_masks=env.action_masks(), deterministic=self.deterministic)
        except TypeError:  # maskeyi desteklemeyen model (ör. standart PPO, DQN)
            action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return int(action)