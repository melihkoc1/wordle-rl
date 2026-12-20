# Wordle RL – Ortam ve Baseline Ajanlar

Yapay Zeka Uzman Sistemler dersi Wordle projesi için ortak Gymnasium ortamı, klasik (öğrenmeyen) baseline ajanlar, karşılaştırma betiği ve birim testleri.

Gereksinimler: Python 3.10+, `gymnasium`, `numpy`, `pytest` (testler için). RL ajanları için ayrıca `torch`, `stable-baselines3`, `sb3-contrib`.

```bash
pip install gymnasium numpy pytest
```

## Dosya yapısı

```
wordle_rl/
├── wordle_env.py        # WordleEnv, feedback(), evaluate(), EnvConfig, ModelAgent
├── baselines.py         # 5 baseline ajan (act(obs, env) arayüzü)
├── run_baselines.py     # 5 seed üzerinde karşılaştırma -> results/*.csv
├── test_wordle_env.py   # birim testleri (23 test)
├── config.json          # ödül / tur / bölme parametreleri
├── words.txt            # 500 adet 5 harfli kelime (örnek liste, değiştirilebilir)
└── results/
    ├── baselines.csv           # (ajan, seed) başına satır
    └── baselines_summary.csv   # ajan başına 5 seed ortalaması ± std
```

## Hızlı başlangıç

```bash
python -m pytest -v test_wordle_env.py   # testler (~0.2 sn)
python run_baselines.py                  # baseline karşılaştırması (~5 sn)
```

`run_baselines.py` seçenekleri: `--seeds 0 1 2 3 4`, `--episodes 200`, `--split test`, `--config config.json`, `--out results/baselines.csv`.

## Ortam arayüzü (`WordleEnv`)

| Öğe | Tanım |
|---|---|
| Aksiyon | `Discrete(N)`: kelime listesindeki indeks. Tüm kelimeler tahmin edilebilir. |
| Gözlem | `Box(80,)` float32 |
| `obs[:78]` | `reshape(26, 3)`: harf başına `[yok, var ama yanlış yerde, doğru yerde]` (binary). Denenmemiş harf `[0,0,0]`. |
| `obs[78]` | tur numarası / `max_turns` |
| `obs[79]` | `log(kalan aday sayısı) / log(N)` |
| `action_masks()` | Önceki ipuçlarıyla tutarlı kelimeler `True` (sb3-contrib `MaskablePPO` ile doğrudan uyumlu). |
| Bitiş | Çözüldüğünde veya `max_turns` dolduğunda `terminated=True` (`truncated` kullanılmaz). |
| `info` | `pattern`, `n_candidates`, `solved`; episode bitince ayrıca `secret`. |

### Ödül

Her adımda `step_reward` (-1) verilir. Doğru tahminde ayrıca `win_reward` (+10), 6. turda çözülemezse ayrıca `lose_reward` (-10) eklenir. Yani kazanılan adım **+9**, kaybedilen son adım **-11** ödül verir. Tüm değerler `config.json`'dan okunur:

```json
{"step_reward": -1.0, "win_reward": 10.0, "lose_reward": -10.0,
 "max_turns": 6, "train_ratio": 0.8, "words_path": "words.txt"}
```

### Seed ve eğitim/test bölünmesi

- `WordleEnv(seed=s)`: kelimelerin %80 / %20 eğitim/test bölünmesini belirler (aynı seed = aynı bölünme).
- `reset(seed=...)`: o episode'un gizli kelime seçimini belirler.
- `split="train" | "test" | "all"` gizli kelimenin hangi kümeden seçileceğini belirler. Aday kümesi (maske) her zaman **tüm** listedir; ajan bölünmeyi göremez.
- `reset(options={"secret": "crane"})` gizli kelimeyi zorlar (test/debug amaçlı).

### Kullanım örneği

```python
from wordle_env import EnvConfig, WordleEnv, evaluate

cfg = EnvConfig.from_json("config.json")
train_env = WordleEnv(config=cfg, split="train", seed=0)
test_env  = WordleEnv(config=cfg, split="test",  seed=0)

obs, info = train_env.reset(seed=123)
obs, reward, terminated, truncated, info = train_env.step(train_env.action_space.sample())
mask = train_env.action_masks()
```

### Geri bildirim

`feedback(guess, secret)` standart Wordle kurallarını uygular (tekrarlı harfler dahil): önce yeşiller işaretlenir, sonra soldan sağa kalan harf sayısı kadar sarı verilir. Durumlar: `0` yok, `1` var ama yanlış yerde, `2` doğru yerde.

`build_feedback_matrix(words)` aynı kuralları NumPy ile vektörel uygulayıp N×N `uint8` matris üretir. Kod `sum(durum[i] * 3**i)` ile 0–242 arasıdır, 242 = çözüm. Matris ortam kurulurken bir kez hesaplanır; adım başına aday filtreleme tek satır karşılaştırmasıdır (`cand &= F[action] == code`).

## Değerlendirme (`evaluate`)

```python
res = evaluate(agent, test_env, n_episodes=200, seed=0)
```

| Anahtar | Anlam |
|---|---|
| `mean_guesses` | Ortalama tahmin sayısı |
| `solve_rate` | 6 tahminde çözme oranı |
| `worst_case` | En kötü durum tahmin sayısı |
| `mean_reward` | Episode başına ortalama toplam ödül |
| `n_episodes` | Episode sayısı |

Çözemeyen episode `max_turns + 1 = 7` tahmin olarak sayılır (ortalamaya ve en kötü duruma yansır). Episode seed'leri `(seed, episode_no)` çiftinden türetilir; aynı seed ile farklı ajanlar **aynı gizli kelimeleri** görür (eşleştirilmiş karşılaştırma).

### RL ajanını değerlendirme

Her ajan `act(obs, env) -> int` arayüzünü sağlar. SB3 / sb3-contrib modelleri için `ModelAgent` sarmalayıcısı vardır; maskeyi otomatik geçirir, maskesiz modellerde yok sayar:

```python
from wordle_env import ModelAgent, evaluate
agent = ModelAgent(model, deterministic=True, name="MaskablePPO")
print(evaluate(agent, test_env, n_episodes=200, seed=0))
```

## Baseline ajanlar (`baselines.py`)

Hepsi yalnızca herkese açık bilgiyi kullanır (tutarlı adaylar, tur numarası, feedback matrisi); gizli kelimeye erişmez.

| Ajan | Strateji |
|---|---|
| `RandomConsistent` | Tutarlı adaylardan rastgele seçer. |
| `LetterFrequency` | Kalan adaylarda harf frekans skoru (harf başına kelimede bir kez) en yüksek adayı seçer. |
| `EntropySolver(opening="raise")` | Tüm kelimeler arasından beklenen bilgi kazancı (Shannon entropisi) en yüksek olanı seçer. Açılış kelimesi sabit ve parametre; `None` ise ilk tur da hesaplanır. Eşitlikte aday tercih edilir. |
| `Minimax` | En kötü durumda kalan aday sayısını minimize eder. Eşitlikte sırayla: aday olma, beklenen kalan aday sayısı. |
| `RuleBasedExpert(opening="arise")` | Kural 1: ilk tur sabit açılış. Kural 2: aday ≤ 2 ise doğrudan aday. Kural 3: aksi halde yalnızca belirsiz harfleri (bazı adaylarda var, bazılarında yok) frekansla sayıp tüm kelimeler arasından en bilgilendirici olanı seçer. |

Açılış kelimesi listede yoksa `EntropySolver` uyarı verip entropiyle hesaplamaya geçer, `RuleBasedExpert` sözlük frekansına düşer.

### Sonuçlar (5 seed, test kümesi, seed başına 200 episode)

| Ajan | Ort. tahmin | 6 tahminde çözme | En kötü durum |
|---|---|---|---|
| RandomConsistent | 3.351 ± 0.065 | 1.000 | 6 |
| LetterFrequency | 3.020 ± 0.079 | 1.000 | 5 |
| EntropySolver | 3.013 ± 0.049 | 1.000 | 4 |
| Minimax | 2.948 ± 0.029 | 1.000 | 4 |
| RuleBasedExpert | 3.134 ± 0.053 | 1.000 | 5 |

Bu sayılar projedeki örnek 500 kelimelik `words.txt` ile alınmıştır; kendi listenizle değişir.

## Testler

`test_wordle_env.py` içeriği:

- `feedback()` için tekrarlı harf içeren 11 durum (`speed/abide`, `geese/eerie`, `llama/hello`, `sassy/glass` vb.) ve hata kontrolü.
- Kodlama/çözme gidiş-dönüş testi.
- Vektörel feedback matrisinin `feedback()` ile tüm kelime çiftlerinde birebir eşleşmesi (küçük liste ve gerçek kelimeler).
- Gymnasium `check_env`, eğitim/test bölünmesinin ayrık ve %80/%20 olması, seed'e bağlılık.
- `action_masks()` brute-force doğrulaması ve gizli kelimenin her zaman maskede olması.
- Ödül hesabı (kazanma / kaybetme), gözlem düzeni.
- `evaluate()` ve tüm ajanların çalışması, deterministiklik.

## Notlar

- `words.txt` örnek bir listedir; kendi listenizi koyabilirsiniz (satır başına bir kelime, 5 harfli a-z; kod doğrular, tekrarları atar ve sıralar, böylece indeksler deterministik olur).
- Matris bellek kullanımı N²: 500 kelime için ~250 KB, 2315 kelime için ~5 MB.
- Ortam sabit "zor mod" uygulamaz: tutarsız tahminlere izin verilir, maske yalnızca ajanlara yol göstermek içindir.
