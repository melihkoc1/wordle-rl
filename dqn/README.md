# Wordle RL — Ortam, Baseline'lar ve Maskeli DQN

Yapay Zeka Uzman Sistemler dersi projesi. Python 3.10+, Gymnasium, NumPy, PyTorch.

> **Not:** Bu klasör kendi içinde bağımsızdır: depo kökündeki ortak `wordle_env.py` /
> `baselines.py` yerine buradaki sürümleri kullanır (ödüller `config.json` yerine `config.py`'den
> okunur). Komutları bu klasörün içinden (`cd dqn`) ya da kökten `python dqn/masked_dqn.py`
> şeklinde çalıştırın. Kökten `pytest` hem ekibin hem bu klasörün testlerini çakışmadan çalıştırır.
> İki ortam aynı arayüzü uyguladığı için sonuçlar benzerdir, ancak eğitim/test bölmeleri ve
> açılış kelimeleri farklı olduğundan sayılar birebir aynı değildir.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `config.py` | Ödüller, kelime dosyası, %80/%20 bölme, seed listesi, DQN hiperparametreleri, ablation tanımları |
| `words.txt` | 500 adet 5 harfli İngilizce kelime (tekrarlı harfli kelimeler dahil) |
| `wordle_env.py` | `feedback()`, ön hesaplanmış N×N `uint8` feedback matrisi, `WordleEnv`, `evaluate()` |
| `baselines.py` | RandomConsistent, LetterFrequency, EntropySolver, Minimax, RuleBasedExpert |
| `run_baselines.py` | Baseline'ları 5 seed'de değerlendirir → `results/baselines.csv` |
| `masked_dqn.py` | ReplayBuffer, QNetwork (dueling), MaskedDQNAgent (double), eğitim + ablation |
| `plot_curves.py` | Ortak formattaki eğri CSV'lerini (DQN + PPO) tek grafiğe çizer |
| `watch_play.py` | Ajanların oyununu terminalde adım adım, renkli karelerle izleme |
| `tests/test_feedback.py` | 12 tekrarlı harf durumu + matris/ortam testleri |

## Kurulum

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Çalıştırma

```bash
python -m pytest -q                      # birim testleri
python run_baselines.py                  # baseline'lar, 5 seed
python masked_dqn.py --workers 8         # DQN ablation: 3 varyant x 5 seed
python masked_dqn.py --variants word_features --timesteps 60000 --workers 5   # kelime özellikli kafa
python plot_curves.py                    # results/learning_curves.png
python watch_play.py                     # 3 test kelimesini tüm ajanlarla izle
python watch_play.py --word kebab --agent expert   # tek kelime, tek ajan
# DQN'i izlemek için önce: python masked_dqn.py --variants word_features --seeds 0 --save-models
```

## Tasarım notları

- **Seed ve bölme:** `WordleEnv(split="train"|"test", seed=s)`. Seed hem %80/%20 gizli kelime
  bölmesini hem de gizli kelime seçimini belirler. Aynı seed → aynı test kümesi; böylece
  baseline, DQN ve PPO sonuçları seed bazında doğrudan karşılaştırılabilir.
  Aksiyon uzayı ve maske her zaman tüm 500 kelimeyi kapsar (ajan bölmeyi bilmez).
- **Gözlem (80 boyut):** 26×3 harf biti `[yok, var-yanlış-yerde, doğru-yerde]` + `tur/6` +
  `log(aday)/log(N)`. Tekrarlı harf inceliği: aynı tahminde hem gri hem sarı/yeşil alan harf "yok" sayılmaz.
- **Maske:** `action_masks()` tavsiye niteliğindedir; `step()` tutarsız kelimeyi de kabul eder
  (EntropySolver / Minimax bilerek tutarsız kelime seçebilir). MaskablePPO ile doğrudan uyumludur.
- **evaluate():** varsayılan `n_episodes=None` test kümesindeki her kelimeyi bir kez oynar.
  Çözülemeyen oyun ortalama ve en kötü durumda **7 tahmin** sayılır.
- **Öğrenme eğrisi CSV formatı** (PPO tarafı da aynı sütunları yazmalı, `masked_dqn.append_curve_rows()` kullanılabilir):
  `algo, variant, seed, timesteps, episodes, train_reward_mean, eval_mean_reward,
  eval_mean_guesses, eval_solve_rate, eval_worst_guesses, epsilon, wall_time`
  — `eval_*` değerleri her `eval_freq` adımda `evaluate(agent, WordleEnv(split="test", seed=seed))` ile alınır.
- **Son sonuçlar:** `results/dqn_final.csv`, `results/baselines.csv` ile aynı sütunlara sahiptir.

## Beklenen çıktı (varsayılan config, 5 seed, test kümesi = 100 kelime/seed)

`python run_baselines.py` (~2 sn):

```
Ajan                  Ort. tahmin     Çözme oranı  En kötü
RandomConsistent     3.358 ± 0.049    0.998 ± 0.004        7
LetterFrequency      3.038 ± 0.039    1.000 ± 0.000        6
EntropySolver        2.960 ± 0.054    1.000 ± 0.000        4
Minimax              3.062 ± 0.090    1.000 ± 0.000        5
RuleBasedExpert      3.046 ± 0.045    1.000 ± 0.000        6
```

`python masked_dqn.py --workers 8` (30k adım/çalıştırma, 16 çekirdekli CPU'da ~7 dk):

```
Varyant                    Ort. tahmin     Çözme oranı  En kötü
MaskedDQN-full            3.604 ± 0.116    1.000 ± 0.000        6
MaskedDQN-no_double       3.602 ± 0.145    0.998 ± 0.004        7
MaskedDQN-no_dueling      3.536 ± 0.107    0.994 ± 0.008        7
```

`python masked_dqn.py --variants word_features --timesteps 60000 --workers 5` (~7 dk):

```
Varyant                    Ort. tahmin     Çözme oranı  En kötü
MaskedDQN-word_features    3.474 ± 0.094    0.998 ± 0.004        7
```

Sadece bir varyantı yeniden çalıştırmak diğerlerinin sonuçlarını silmez:
`results/dqn_final.csv` ve `results/dqn_learning_curves.csv` tüm çalıştırmaları birleştirir.

**Yorum — indeks kafası ezber yapıyor:** Aksiyon = kelime indeksi olduğu için her kelimenin Q
değeri ayrı öğrenilir. Ağ, eğitimde gizli kelime olarak gördüğü 400 kelimeyi tercih etmeyi öğrenir;
test kümesindeki 100 kelime eğitimde hiç +10 almadığı için düşük değerlenir. Sonuç: test
performansı eğitimle *kötüleşir* (adım 0'da ≈3.35 → 30k'da ≈3.6). Seed 0: eğitim 3.53, test 3.76
(rastgele: 3.47 / 3.34). Double ve Dueling'i kapatmak bu tabloyu seed gürültüsünün ötesinde değiştirmez.

**Kelime özellikli kafa (`action_head="word_features"`):** Q(s,a) = V(s) + <φ(s), ψ(a)> − ortalama;
ψ(a), kelimenin harf özelliklerinden (5×26 pozisyonel one-hot + 26 harf varlığı) bir MLP ile
hesaplanır. Böylece test kelimeleri, benzer harfli eğitim kelimelerinden öğrenilen değeri paylaşır.
Seed 0'da (60k adım) eğitim 3.08, test 3.31 (indeks kafası: 3.53 / 3.76). Yani iki küme de
iyileşir ve eğitimde rastgeleyi (3.47) açıkça geçer; ama eğitim/test açığı (~0.23) aynı kalır —
pozisyonel one-hot'lar kısmi ezbere hâlâ izin veriyor. 5 seed ortalamasında test 3.47: indeks kafasından (3.60) iyi, ancak RandomConsistent'e (3.36)
hâlâ ulaşamıyor. lr=1e-4, seed 0 üzerinde denenen 6 ayar (adım sayısı, lr, batch, epsilon, gamma,
gömme boyutu) arasından seçildi; seçim seed 0'a göre yapıldığı için o seed'in sonucu iyimserdir.

Kalan sınır gözlemdedir: 80 boyutlu gözlem kalan adayların *dağılımını* içermez, bu yüzden ajan
LetterFrequency/EntropySolver'ın kullandığı bilgiye erişemez; öğrenebildiği şey genel harf
öncelikleriyle sınırlıdır.
