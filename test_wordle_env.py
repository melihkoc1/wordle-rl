"""
test_wordle_env.py
==================
WordleEnv, feedback(), matris kodlama ve baseline ajanlar için birim testleri.
Çalıştırma: pytest -v test_wordle_env.py
"""
import itertools

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from baselines import RandomConsistent, default_agents
from wordle_env import (ALL_GREEN, EnvConfig, WordleEnv, build_feedback_matrix, decode_feedback,
                        encode_feedback, evaluate, feedback)

# Testlerde hızlı çalışması için küçük ve tekrarlı harf içeren örnek kelime kümesi
SMALL = ["speed", "abide", "eerie", "geese", "hello", "llama", "alarm", "error", "ruler",
         "glass", "sassy", "crane", "mound", "light", "allee", "eagle", "mamma", "slate",
         "raise", "stare", "apple", "paper", "puppy", "daddy", "teeth", "level", "robot", "witch"]

# (tahmin, gizli, beklenen) - 0: yok, 1: var ama yanlış yerde, 2: doğru yerde
FEEDBACK_CASES = [
    ("speed", "abide", (0, 0, 1, 0, 1)),   # 2. 'e' gizli kelimede tek 'e' olduğu için gri
    ("geese", "eerie", (0, 2, 1, 0, 2)),   # iki yeşil 'e' + bir sarı 'e'
    ("llama", "hello", (1, 1, 0, 0, 0)),   # iki 'l' de sarı (gizlide iki 'l' var)
    ("hello", "llama", (0, 0, 1, 1, 0)),   # gizlide 'l' x2 -> ikisi sarı
    ("mamma", "alarm", (1, 1, 0, 0, 1)),   # 'm' x1 gizlide: sadece ilk 'm' sarı
    ("allee", "eagle", (1, 1, 0, 1, 2)),   # yeşil 'e' sayacı düşürür, kalan tek 'e' sarı olur
    ("error", "ruler", (1, 1, 0, 0, 2)),   # yeşil 'r' sonda, soldaki ilk 'r' sarı, ikinci 'r' gri
    ("sassy", "glass", (1, 1, 0, 2, 0)),   # yeşil 's' var; kalan tek 's' soldaki ilk 's'e gider
    ("crane", "crane", (2, 2, 2, 2, 2)),   # tam eşleşme
    ("mound", "light", (0, 0, 0, 0, 0)),   # hiç ortak harf yok
    ("puppy", "apple", (1, 0, 2, 0, 0)),   # gizlide p x2: ortadaki yeşil, ilk p sarı, üçüncü p gri
]


@pytest.mark.parametrize("guess,secret,expected", FEEDBACK_CASES)
def test_feedback_repeated_letters(guess, secret, expected):
    """Tekrarlı harf senaryolarında feedback() fonksiyonunun doğruluğunu test eder."""
    assert feedback(guess, secret) == expected


def test_feedback_rejects_bad_length():
    """5 harfli olmayan girdilerde ValueError fırlatıldığını doğrular."""
    with pytest.raises(ValueError):
        feedback("abc", "crane")


def test_encode_decode_roundtrip():
    """243 olası kalıbın tamamında encode/decode dönüşümünün kayıpsız olduğunu doğrular."""
    for pattern in itertools.product(range(3), repeat=5):
        assert decode_feedback(encode_feedback(pattern)) == pattern
    assert encode_feedback((2,) * 5) == ALL_GREEN


def test_matrix_matches_reference_for_all_pairs():
    """Küçük kümedeki tüm (tahmin, gizli) çiftlerinde NumPy matrisinin feedback() ile uyuştuğunu test eder."""
    m = build_feedback_matrix(sorted(set(SMALL)))
    words = sorted(set(SMALL))
    assert m.dtype == np.uint8 and m.shape == (len(words), len(words))
    for i, g in enumerate(words):
        for j, s in enumerate(words):
            assert m[i, j] == encode_feedback(feedback(g, s)), (g, s)


def test_matrix_matches_reference_on_real_words():
    """Gerçek words.txt dosyasından rastgele 3000 çiftte matris doğruluğunu test eder."""
    words = [w.strip() for w in open("words.txt") if w.strip()]
    words = sorted(set(words))[:150]
    m = build_feedback_matrix(words, chunk=64)
    rng = np.random.default_rng(0)
    for _ in range(3000):
        i, j = rng.integers(len(words), size=2)
        assert m[i, j] == encode_feedback(feedback(words[i], words[j]))


def make_env(split="all", seed=0):
    """Testler için küçük kelime listesiyle hızlı WordleEnv oluşturur."""
    return WordleEnv(words=SMALL, config=EnvConfig(), split=split, seed=seed)


def test_gym_api_check():
    """Ortamın Gymnasium API standartlarına tam uyduğunu check_env ile doğrular."""
    check_env(make_env(), skip_render_check=True)


def test_train_test_split_disjoint_and_80_20():
    """Eğitim ve test kümelerinin ayrık ve yaklaşık %80 / %20 oranında olduğunu test eder."""
    env = make_env()
    tr, te = set(env.train_indices), set(env.test_indices)
    assert not tr & te and len(tr | te) == env.n_words
    assert abs(len(tr) / env.n_words - 0.8) < 0.05


def test_split_depends_on_seed_and_is_reproducible():
    """Aynı seed'in aynı, farklı seed'lerin farklı bölünme ürettiğini doğrular."""
    a, b, c = make_env(seed=1), make_env(seed=1), make_env(seed=2)
    assert np.array_equal(a.test_indices, b.test_indices)
    assert not np.array_equal(a.test_indices, c.test_indices)


def test_masks_match_brute_force_and_contain_secret():
    """action_masks() çıktısının kaba kuvvet filtrelemeyle eşleştiğini ve gizli kelimeyi içerdiğini test eder."""
    env = make_env()
    rng = np.random.default_rng(0)
    for ep in range(20):
        env.reset(seed=ep)
        secret = env.words.index(env.words[env._secret])
        done = False
        while not done:
            a = int(rng.integers(env.n_words))
            _, _, done, _, _ = env.step(a)
            expected = np.array([all(feedback(env.words[g], w) == decode_feedback(c) for g, c in env.history)
                                 for w in env.words])
            assert np.array_equal(env.action_masks(), expected)
            assert env.action_masks()[secret]


def test_rewards_win_and_lose():
    """Kazanma (-1 + 10) ve 6 tur sonunda kaybetme (-1 - 10) ödüllerini doğrular."""
    env = make_env()
    env.reset(options={"secret": "crane"})
    _, r, term, _, info = env.step(env.words.index("crane"))
    assert (r, term, info["solved"]) == (-1 + 10, True, True)

    env.reset(options={"secret": "crane"})
    rewards = []
    for w in ["speed", "abide", "eerie", "geese", "hello", "llama"]:
        _, r, term, _, info = env.step(env.words.index(w))
        rewards.append(r)
    assert rewards[:-1] == [-1.0] * 5 and rewards[-1] == -1 - 10 and term and not info["solved"]


def test_observation_layout():
    """80 boyutlu gözlem vektörünün harf, tur ve aday sayısı konumlarını doğrular."""
    env = make_env()
    obs, _ = env.reset(options={"secret": "crane"})
    assert obs.shape == (80,) and obs[78] == 0 and obs[79] == pytest.approx(1.0)
    obs, *_ = env.step(env.words.index("slate"))      # s,l,t gri; a,e yeşil
    letters = obs[:78].reshape(26, 3)
    assert letters[ord("s") - 97].tolist() == [1, 0, 0]
    assert letters[ord("a") - 97].tolist() == [0, 0, 1]
    assert letters[ord("z") - 97].tolist() == [0, 0, 0]   # denenmemiş harf
    assert obs[78] == pytest.approx(1 / 6) and 0 <= obs[79] < 1


def test_evaluate_and_all_agents_run():
    """Tüm varsayılan baseline ajanların evaluate() ile hatasız çalıştığını doğrular."""
    env = WordleEnv(words=SMALL, split="test", seed=0)
    for agent in default_agents(0):
        res = evaluate(agent, env, n_episodes=10, seed=0)
        assert 0 <= res["solve_rate"] <= 1 and 1 <= res["mean_guesses"] <= 7 and res["worst_case"] <= 7


def test_evaluate_is_deterministic():
    """Aynı seed verildiğinde evaluate() çıktısının deterministik olduğunu test eder."""
    env = make_env(split="test")
    r1 = evaluate(RandomConsistent(3), env, 15, seed=7)
    r2 = evaluate(RandomConsistent(3), env, 15, seed=7)
    assert r1 == r2