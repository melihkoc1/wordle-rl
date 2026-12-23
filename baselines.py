"""
baselines.py
============
Wordle için klasik (öğrenmeyen) baseline ajanlar. Hepsi aynı arayüzü kullanır:

    action = agent.act(obs, env)

Ajanlar yalnızca *herkese açık* bilgiyi kullanır: env.candidate_indices / action_masks()
(önceki ipuçlarıyla tutarlı kelimeler), env.turn ve env.feedback_matrix. Gizli kelime kullanılmaz.

Ajanlar:
  RandomConsistent  - tutarlı adaylardan rastgele
  LetterFrequency   - aday harf frekans skoru en yüksek aday
  EntropySolver     - tüm kelimeler arasından beklenen bilgi kazancı (entropi) en yüksek
  Minimax           - en kötü durumda kalan aday sayısını en aza indiren
  RuleBasedExpert   - if-then kuralları
"""
from __future__ import annotations

import warnings
from abc import ABC, abstractmethod

import numpy as np

from wordle_env import N_LETTERS, N_PATTERNS, WordleEnv


# --------------------------------------------------------------------------- #
# Ortak yardımcılar
# --------------------------------------------------------------------------- #
def letter_presence(env: WordleEnv) -> np.ndarray:
    """(N, 26) bool: kelime i harf l'yi içeriyor mu (tekrarlar tek sayılır)."""
    n = env.n_words
    presence = np.zeros((n, N_LETTERS), dtype=bool)
    presence[np.arange(n)[:, None], env.word_array] = True
    return presence


def partition_counts(env: WordleEnv, cand: np.ndarray) -> np.ndarray:
    """counts[g, p] = g kelimesi tahmin edilirse, p kalıbını veren aday sayısı. Şekil (N, 243).

    Aday sayısı k ise F[:, cand] (N, k) üzerinde tek bir bincount ile hesaplanır.
    """
    n = env.n_words
    codes = env.feedback_matrix[:, cand].astype(np.int64)
    # Her tahmin satırı için bincount'un ayrı aralıklara yazması adına satır ofseti eklenir
    codes += N_PATTERNS * np.arange(n)[:, None]
    return np.bincount(codes.ravel(), minlength=n * N_PATTERNS).reshape(n, N_PATTERNS)


def entropy_scores(counts: np.ndarray) -> np.ndarray:
    """Her tahmin için kalıp dağılımının Shannon entropisi (bit): H = -sum(p * log2(p))."""
    p = counts / counts.sum(axis=1, keepdims=True)
    plogp = np.zeros_like(p)
    mask = counts > 0                               # log2(0) tanımsızlığını önle
    plogp[mask] = p[mask] * np.log2(p[mask])
    return -plogp.sum(axis=1)


def _is_candidate(env: WordleEnv) -> np.ndarray:
    """Hâlâ tutarlı aday olan kelimeler için True/False maskesi döndürür."""
    return env.action_masks()


# --------------------------------------------------------------------------- #
# Ajan tabanı
# --------------------------------------------------------------------------- #
class Agent(ABC):
    """Tüm Wordle ajanları için ortak soyut arayüz: act(obs, env) -> kelime indeksi."""
    name = "agent"

    def reset(self) -> None:
        """Episode başında çağrılır (durumlu ajanlar için isteğe bağlı kanca)."""

    @abstractmethod
    def act(self, obs, env: WordleEnv) -> int:
        """Gözlem ve ortam bilgisini kullanarak bir sonraki tahminin indeksini döndürür."""
        ...


# --------------------------------------------------------------------------- #
# Ajanlar
# --------------------------------------------------------------------------- #
class RandomConsistent(Agent):
    """Önceki ipuçlarıyla tutarlı adaylardan rastgele seçer."""
    name = "RandomConsistent"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, env: WordleEnv) -> int:
        return int(self.rng.choice(env.candidate_indices))


class LetterFrequency(Agent):
    """Kalan adaylarda harf frekans skoru (her harf kelime başına bir kez sayılır) en yüksek adayı seçer."""
    name = "LetterFrequency"

    def act(self, obs, env: WordleEnv) -> int:
        cand = env.candidate_indices
        if len(cand) == 1:
            return int(cand[0])
        presence = letter_presence(env)[cand].astype(np.int64)    # (k, 26)
        freq = presence.sum(axis=0)                               # harf -> kaç adayda geçiyor
        scores = presence @ freq                                  # her adayın toplam frekans skoru
        return int(cand[np.argmax(scores)])


class EntropySolver(Agent):
    """Tüm kelimeler (sadece adaylar değil) arasından beklenen bilgi kazancı en yüksek olanı seçer.

    opening: sabit açılış kelimesi (None ise ilk tur da entropiyle hesaplanır).
    Eşitlikte aday olan kelime tercih edilir (şansla kazanma ihtimali).
    """
    name = "EntropySolver"

    def __init__(self, opening: str | None = "raise"):
        self.opening = opening
        self._warned = False

    def act(self, obs, env: WordleEnv) -> int:
        cand = env.candidate_indices
        if len(cand) == 1:
            return int(cand[0])
        # İlk turda sabit açılış kelimesi tanımlıysa doğrudan onu kullan (hız ve standart karşılaştırma)
        if env.turn == 0 and self.opening is not None:
            idx = env.word_to_index.get(self.opening)
            if idx is not None:
                return idx
            if not self._warned:
                warnings.warn(f"Açılış kelimesi '{self.opening}' listede yok; entropiyle hesaplanacak.")
                self._warned = True
        h = np.round(entropy_scores(partition_counts(env, cand)), 9)
        score = h + 1e-7 * _is_candidate(env)                     # eşitlikte aday tercih et
        return int(np.argmax(score))


class Minimax(Agent):
    """En kötü durumda (en büyük kalıp kovası) kalan aday sayısını minimize eder.

    Sıralama (lexsort): 1) en kötü kova boyutu, 2) aday olma, 3) beklenen kalan aday sayısı.
    """
    name = "Minimax"

    def act(self, obs, env: WordleEnv) -> int:
        cand = env.candidate_indices
        if len(cand) == 1:
            return int(cand[0])
        counts = partition_counts(env, cand)
        worst = counts.max(axis=1)                                # en kötü durumda kalacak aday sayısı
        not_cand = (~_is_candidate(env)).astype(np.int8)          # aday olanlara öncelik (0 < 1)
        expected = np.round((counts.astype(np.float64) ** 2).sum(axis=1) / len(cand), 9)
        order = np.lexsort((expected, not_cand, worst))           # son anahtar birincil kriter
        return int(order[0])


class RuleBasedExpert(Agent):
    """If-then kural tabanlı uzman.

    Kural 1: ilk tur -> sabit açılış kelimesi.
    Kural 2: aday sayısı <= 2 -> doğrudan bir aday tahmin et.
    Kural 3: aksi halde frekans sezgisi: yalnızca *henüz belirsiz* harfleri (bazı adaylarda var,
             bazılarında yok) frekanslarıyla say; tüm kelimelerden en çok bilgi vereni seç.
    """
    name = "RuleBasedExpert"

    def __init__(self, opening: str | None = "arise"):
        self.opening = opening

    def act(self, obs, env: WordleEnv) -> int:
        cand = env.candidate_indices
        presence = letter_presence(env)
        # Kural 1: Sabit açılış kelimesi
        if env.turn == 0:
            idx = env.word_to_index.get(self.opening) if self.opening else None
            if idx is not None:
                return idx
            return int(np.argmax(presence.astype(np.int64) @ presence.sum(axis=0)))  # yedek: sözlük frekansı
        # Kural 2: 1 veya 2 aday kaldıysa doğrudan tahmin et
        if len(cand) <= 2:
            return int(cand[0])
        # Kural 3: Yalnızca belirsiz harfleri ağırlıklandırarak en bilgilendirici kelimeyi seç
        freq = presence[cand].sum(axis=0)
        weights = np.where((freq > 0) & (freq < len(cand)), freq, 0)
        score = presence.astype(np.int64) @ weights + 0.5 * _is_candidate(env)  # eşitlikte aday tercih et
        return int(np.argmax(score))


def default_agents(seed: int = 0) -> list[Agent]:
    """run_baselines.py ve visualize.py tarafından kullanılan standart ajan listesi."""
    return [RandomConsistent(seed), LetterFrequency(), EntropySolver(), Minimax(), RuleBasedExpert()]