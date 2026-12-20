"""
feedback() ve ortam için birim testleri.

Çalıştırma:  python -m pytest -q          (dqn/ içinden veya depo kökünden)
Gösterim: 0 = gri (yok), 1 = sarı (var, yanlış yer), 2 = yeşil (doğru yer)
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# Depo kökünde ekibin aynı adlı wordle_env.py'si var. dqn/ sürümünü geçici olarak
# yükleyip sys.modules'ı eski haline getiriyoruz; böylece kökten `pytest` çalışınca
# iki test dosyası birbirinin modülünü almaz.
_DQN_DIR = str(Path(__file__).resolve().parents[1])
_SHADOWED = ("wordle_env", "config")
_saved = {name: sys.modules.pop(name) for name in _SHADOWED if name in sys.modules}
sys.path.insert(0, _DQN_DIR)
try:
    from wordle_env import (  # noqa: E402
        WordleEnv, compute_feedback_matrix, decode_pattern, encode_pattern, feedback, split_secrets,
    )
finally:
    sys.path.remove(_DQN_DIR)
    for _name in _SHADOWED:
        sys.modules.pop(_name, None)
    sys.modules.update(_saved)

# (tahmin, gizli, beklenen, açıklama) -- hepsi tekrarlı harf içeriyor
DUPLICATE_LETTER_CASES = [
    ("speed", "abide", (0, 0, 1, 0, 1),
     "gizlide tek 'e' var: ilk 'e' sarı, ikinci 'e' gri"),
    ("speed", "erase", (1, 0, 1, 1, 0),
     "gizlide iki 'e' var: tahmindeki iki 'e' de sarı"),
    ("speed", "steal", (2, 0, 2, 0, 0),
     "'e' yeşil olunca stok biter, ikinci 'e' gri"),
    ("crepe", "creep", (2, 2, 2, 1, 1),
     "yeşil 'e' sonrası kalan 'e' ve 'p' yer değiştirmiş -> sarı"),
    ("abbey", "kebab", (1, 1, 2, 1, 0),
     "ikinci 'b' yeşil, birinci 'b' gizlideki diğer 'b' için sarı"),
    ("eerie", "there", (1, 0, 1, 0, 2),
     "son 'e' yeşil; kalan tek 'e' soldaki ilk 'e'ye sarı, ikinciye gri"),
    ("lolly", "hello", (0, 1, 2, 2, 0),
     "gizlideki iki 'l' de yeşille tüketildi -> baştaki 'l' gri"),
    ("mamma", "maxim", (2, 2, 1, 0, 0),
     "gizlide iki 'm': biri yeşil, biri sarı, üçüncü 'm' gri; 'a' yeşille tüketildi"),
    ("sassy", "asses", (1, 1, 2, 1, 0),
     "gizlide üç 's': biri yeşil, kalan iki 's' tahmindeki iki 's'e sarı"),
    ("geese", "geese", (2, 2, 2, 2, 2),
     "aynı kelime: tamamı yeşil"),
    ("llama", "hello", (1, 1, 0, 0, 0),
     "gizlide iki 'l' var, ikisi de yanlış yerde -> iki sarı"),
    ("eerie", "speed", (1, 1, 0, 0, 0),
     "gizlide iki 'e': ilk iki 'e' sarı, sondaki 'e' gri"),
]


@pytest.mark.parametrize("guess, secret, expected, why", DUPLICATE_LETTER_CASES,
                         ids=[f"{g}->{s}" for g, s, *_ in DUPLICATE_LETTER_CASES])
def test_feedback_duplicate_letters(guess, secret, expected, why):
    assert feedback(guess, secret) == expected, why


def test_feedback_simple_cases():
    assert feedback("crane", "crane") == (2, 2, 2, 2, 2)
    assert feedback("crane", "ghost") == (0, 0, 0, 0, 0)
    assert feedback("crane", "nacre") == (1, 1, 1, 1, 2)


def test_feedback_length_mismatch_raises():
    with pytest.raises(ValueError):
        feedback("abc", "abcd")


def test_encode_decode_roundtrip():
    for code in range(3**5):
        assert encode_pattern(decode_pattern(code)) == code
    assert encode_pattern((2, 2, 2, 2, 2)) == 242


def test_vectorized_matrix_matches_reference():
    """Ön hesaplanmış NumPy matrisi, referans feedback() ile birebir aynı olmalı."""
    words = [g for g, *_ in DUPLICATE_LETTER_CASES] + [s for _, s, *_ in DUPLICATE_LETTER_CASES]
    words = list(dict.fromkeys(words + ["crane", "ghost", "nacre", "aaaaa", "abcde"]))
    matrix = compute_feedback_matrix(words, chunk=3)  # küçük chunk: parçalama mantığı da test edilir
    for i, g in enumerate(words):
        for j, s in enumerate(words):
            assert matrix[i, j] == encode_pattern(feedback(g, s)), (g, s)


def test_env_matrix_on_full_word_list():
    env = WordleEnv(split="test", seed=0)
    rng = np.random.default_rng(0)
    for g, s in rng.integers(0, env.n_words, size=(2000, 2)):
        assert env.feedback_matrix[g, s] == encode_pattern(feedback(env.words[g], env.words[s]))


def test_train_test_split_disjoint():
    train, test = split_secrets(500, seed=3, test_fraction=0.2)
    assert len(train) == 400 and len(test) == 100
    assert not set(train) & set(test)


def test_mask_keeps_secret_and_removes_wrong_guess():
    env = WordleEnv(split="train", seed=0)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (80,) and env.action_masks().all()
    guess = (env.secret + 1) % env.n_words
    obs, reward, terminated, truncated, info = env.step(guess)
    mask = env.action_masks()
    assert mask[env.secret] and not mask[guess]
    assert reward == env.config.step_reward and not terminated


def test_rewards_win_and_loss():
    env = WordleEnv(split="all", seed=0)
    env.reset(options={"secret": "crane"})
    _, reward, terminated, _, info = env.step(env.word_to_idx["crane"])
    assert terminated and info["solved"]
    assert reward == env.config.step_reward + env.config.win_reward

    env.reset(options={"secret": "crane"})
    wrong = env.word_to_idx["quick"]
    for _ in range(env.config.max_turns):
        _, reward, terminated, _, info = env.step(wrong)
    assert terminated and not info["solved"]
    assert reward == env.config.step_reward + env.config.lose_reward
