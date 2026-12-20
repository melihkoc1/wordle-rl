"""
Öğrenmeyen karşılaştırma ajanları (baseline'lar).

Hepsi aynı arayüzü kullanır:  act(obs, env) -> kelime indeksi
`obs` RL ajanlarıyla aynı imza için alınır; baseline'lar daha zengin bilgiye
(kalan aday kümesi, ön hesaplanmış geri bildirim matrisi) doğrudan env üzerinden erişir.

Ajanlar:
    RandomConsistent : tutarlı adaylardan rastgele
    LetterFrequency  : kalan adaylardaki harf frekansına göre en iyi aday
    EntropySolver    : TÜM kelimeler içinden beklenen bilgi kazancı en yüksek olan
    Minimax          : en kötü durumda kalan aday sayısını en aza indiren
    RuleBasedExpert  : if-then kurallarıyla uzman sistem
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from config import BASELINE_CONFIG
from wordle_env import WordleEnv


# ---------------------------------------------------------------------------
# Ortak yardımcılar
# ---------------------------------------------------------------------------

def pattern_counts(env: WordleEnv, candidate_idx: np.ndarray) -> np.ndarray:
    """Her olası tahmin için, adayların geri bildirim kodlarına dağılımını sayar.

    Dönüş: counts[g, p] = "g tahmin edilirse p kodunu veren aday sayısı", şekil (N, 3**L).
    Tek bir bincount ile vektörel hesaplanır (satır başına offset ekleyerek).
    """
    n_patterns = env.win_code + 1
    sub = env.feedback_matrix[:, candidate_idx].astype(np.int64)    # (N, C)
    offsets = sub + n_patterns * np.arange(sub.shape[0])[:, None]
    flat = np.bincount(offsets.ravel(), minlength=sub.shape[0] * n_patterns)
    return flat.reshape(sub.shape[0], n_patterns)


def expected_information(counts: np.ndarray) -> np.ndarray:
    """Her tahmin için beklenen bilgi kazancı (bit): H = -sum p log2 p."""
    total = counts.sum(axis=1, keepdims=True)
    p = counts / np.maximum(total, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(p > 0, np.log2(p), 0.0)
    return -(p * logp).sum(axis=1)


@lru_cache(maxsize=4)
def letter_tables(words: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Harf tabloları:
    contains[w, c]    : kelime w, c harfini içeriyor mu (N, 26)
    positional[w, k, c]: kelime w'nin k. harfi c mi (N, L, 26)
    """
    idx = np.array([[ord(ch) - ord("a") for ch in w] for w in words])
    n, L = idx.shape
    positional = np.zeros((n, L, 26), dtype=bool)
    positional[np.arange(n)[:, None], np.arange(L)[None, :], idx] = True
    contains = positional.any(axis=1)
    return contains, positional


def letter_frequency_choice(env: WordleEnv) -> int:
    """Kalan adaylar arasından harf frekansı skoru en yüksek kelimeyi seçer.

    Skor = kelimedeki FARKLI harflerin, kaç adayda geçtiğinin toplamı
           (tekrarlı harfler bir kez sayılır -> daha çok yeni harf deneyen kelime tercih edilir)
         + küçük ağırlıkla pozisyonel frekans (eşitlik bozucu).
    """
    cand = env.candidate_indices()
    contains, positional = letter_tables(tuple(env.words))
    letter_freq = contains[cand].sum(axis=0)                  # (26,)
    pos_freq = positional[cand].sum(axis=0)                   # (L, 26)

    score = contains[cand] @ letter_freq                      # (C,)
    score = score + 1e-3 * (positional[cand] * pos_freq).sum(axis=(1, 2))
    return int(cand[np.argmax(score)])


# ---------------------------------------------------------------------------
# Ajanlar
# ---------------------------------------------------------------------------

class RandomConsistent:
    """Tutarlı adaylardan (action_masks() == True) düzgün rastgele seçim yapar."""

    name = "RandomConsistent"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray, env: WordleEnv) -> int:
        return int(self.rng.choice(env.candidate_indices()))


class LetterFrequency:
    """Her tur kalan adaylardaki harf frekansına göre en yüksek skorlu adayı tahmin eder."""

    name = "LetterFrequency"

    def act(self, obs: np.ndarray, env: WordleEnv) -> int:
        return letter_frequency_choice(env)


class EntropySolver:
    """Beklenen bilgi kazancını (entropi) maksimize eden kelimeyi seçer.

    - Arama TÜM kelimeler üzerindedir (tutarsız kelimeler de adayları iyi bölebilir).
    - Eşitlikte aday kelimeler tercih edilir (aynı bilgi + şans eseri kazanma ihtimali).
      Bu sayede aday sayısı 1-2'ye düştüğünde otomatik olarak aday tahmin edilir.
    - İlk tur her zaman sabit açılış kelimesi (hesaplamaya gerek yok, parametre).
    """

    name = "EntropySolver"

    def __init__(self, opening_word: str = BASELINE_CONFIG.opening_word) -> None:
        self.opening_word = opening_word

    def act(self, obs: np.ndarray, env: WordleEnv) -> int:
        if env.turn == 0 and self.opening_word:
            return env.word_to_idx[self.opening_word]
        cand = env.candidate_indices()
        info = expected_information(pattern_counts(env, cand))
        info = info + 1e-6 * env.candidates   # eşitlik bozucu: adayları tercih et
        return int(np.argmax(info))


class Minimax:
    """En kötü durumda (en büyük geri bildirim grubu) kalan aday sayısını minimize eder.

    Arama tüm kelimeler üzerinde; eşitlikte aday kelimeler tercih edilir.
    """

    name = "Minimax"

    def __init__(self, opening_word: str | None = None) -> None:
        self.opening_word = opening_word   # None -> ilk tur da minimax ile hesaplanır

    def act(self, obs: np.ndarray, env: WordleEnv) -> int:
        if env.turn == 0 and self.opening_word:
            return env.word_to_idx[self.opening_word]
        cand = env.candidate_indices()
        worst = pattern_counts(env, cand).max(axis=1).astype(float)
        worst = worst - 0.5 * env.candidates  # tamsayı farkını bozmadan adayları öne al
        return int(np.argmin(worst))


class RuleBasedExpert:
    """Uzman sistem: sırayla denenen if-then kuralları.

    R1: EĞER ilk tur                 İSE sabit açılış kelimesini tahmin et.
    R2: EĞER kalan aday sayısı <= 2  İSE doğrudan bir aday tahmin et.
    R3: DEĞİLSE                       harf frekansı sezgiseliyle en iyi adayı seç.

    Her kararda hangi kuralın tetiklendiği `last_rule` ve `trace` içinde tutulur
    (uzman sistemlerdeki "açıklama" bileşeni).
    """

    name = "RuleBasedExpert"

    def __init__(self, opening_word: str = BASELINE_CONFIG.opening_word) -> None:
        self.opening_word = opening_word
        self.last_rule = ""
        self.trace: list[str] = []

    def reset(self) -> None:
        self.trace = []

    def act(self, obs: np.ndarray, env: WordleEnv) -> int:
        n_cand = env.n_candidates
        if env.turn == 0:
            self.last_rule, action = "R1: açılış", env.word_to_idx[self.opening_word]
        elif n_cand <= 2:
            self.last_rule, action = f"R2: {n_cand} aday kaldı -> aday tahmin", int(env.candidate_indices()[0])
        else:
            self.last_rule, action = f"R3: {n_cand} aday -> harf frekansı", letter_frequency_choice(env)
        self.trace.append(f"tur {env.turn + 1}: {self.last_rule} ({env.words[action]})")
        return action


def make_baselines(seed: int) -> list:
    """run_baselines.py için tüm baseline ajanları oluşturur."""
    return [
        RandomConsistent(seed=seed),
        LetterFrequency(),
        EntropySolver(),
        Minimax(),
        RuleBasedExpert(),
    ]
