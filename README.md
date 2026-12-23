# Wordle RL: MaskablePPO kısmı (maskppo branch'i)

Bu branch, ortak WordleEnv üzerinde **MaskablePPO** (sb3-contrib) ile Wordle çözen ajanı eğitir ve iki ablation yapar.
Ortamın kendisi (**wordle_env.py**, **config.json**, **words.txt**) ve baseline'lar (**baselines.py**, **run_baselines.py**)
ekibin ortak dosyalarıdır. Bu branch onlara dokunmaz, yalnızca eğitim kodunu ekler.

## Ortam özeti (ortak WordleEnv)

- 500 kelimelik liste (**words.txt**). Aksiyon: Discrete(500), yani kelime indeksi.
- Gözlem 80 boyutlu: 26 harf x 3 bit (yok / yanlış yerde / doğru yerde), tur ve log-normalize kalan aday sayısı.
- action_masks(): önceki ipuçlarıyla tutarlı kelimeler (adaylar) seçilebilir.
- Ödül: her tahminde -1, çözülürse +10, 6 turda çözülemezse -10 (**config.json**).
- Gizli kelimeler %80 eğitim / %20 test. Her seed için ayrı bölünme üretilir.
- evaluate() test kümesinde oynatır. Çözülemeyen oyun 7 tahmin sayılır.

## Dosyalar

| Dosya | Ne işe yarar |
|---|---|
| **train_maskable_ppo.py** | Eğitim, ablation'lar, öğrenme eğrileri, demo |
| **train_config.yaml** | Eğitim ayarları (ortam ayarları config.json'da kalır) |
| **requirements.txt** | Bağımlılıklar |

## Kurulum

Bağımlılıkları kur:

```
pip install gymnasium numpy sb3-contrib pyyaml matplotlib pytest
```

Ortam testlerini çalıştır:

```
python -m pytest test_wordle_env.py
```

## Çalıştırma

Ana deney (5 seed, maske açık):

```
python train_maskable_ppo.py --mode train
```

Ablation'lar (maske açık/kapalı ve ent_coef 0 / 0.01 / 0.05):

```
python train_maskable_ppo.py --mode ablation
```

Eğrileri yeniden çizmek (eğitim yapmaz):

```
python train_maskable_ppo.py --mode plot
```

Eğitilmiş ajanın 5 oyununu yazdırmak:

```
python train_maskable_ppo.py --mode demo
```

Hepsini sırayla çalıştırmak:

```
python train_maskable_ppo.py --mode all
```

Hızlı deneme (birkaç dakika):

```
python train_maskable_ppo.py --mode all --seeds 0 1 --timesteps 20000
```

Yararlı seçenekler:

- **--seeds 0 1 2**: yalnızca bu seed'leri çalıştırır.
- **--timesteps 200000**: eğitim adımını geçici olarak değiştirir.
- **--force**: mevcut koşunun üstüne yeniden eğitir.
- **--model yol/best_model.zip**: demo için belirli bir model kullanır.

Aynı (maske, ent_coef) yapılandırması yalnızca bir kez eğitilir. Ablation'lar ana deneyi yeniden kullanır.

## Ne yapıyor?

- **Politika:** MlpPolicy, actor ve critic için 256 x 256. Hiperparametreler **train_config.yaml** dosyasından okunur
  (learning_rate, n_steps, batch_size, gamma, ent_coef, total_timesteps; varsayılan 500 bin adım).
  n_steps ortam başınadır, güncelleme başına adım sayısı n_steps x n_envs olur.
- **Seed'ler:** 5 seed. Her seed kendi train/test bölünmesini kullanır (run_baselines.py ile aynı).
- **En iyi model:** her seed için test kümesinde değerlendirilip runs klasörüne best_model.zip olarak kaydedilir.
- **Öğrenme eğrisi:** test kümesinde ortalama tahmin sayısı (çözülemeyen oyun = 7, evaluate() ile aynı) ve timestep,
  5 seed için ortalama ± standart sapma.
- **Süre:** her koşunun eğitim süresi dakika olarak loglanır ve **runs/training_times.csv** dosyasına yazılır.
- **Final değerlendirme:** her koşunun en iyi modeli ortak evaluate() ile test edilir ve **results/maskable_ppo.csv**
  dosyasına yazılır (baseline'larla aynı metrikler).

## Ablation'lar

1. **Action masking açık / kapalı.** Kapalıyken tüm kelimeler seçilebilir. Aday olmayan bir kelime normal oynanır,
   ama ödülden ceza düşülür (varsayılan 5, train_config.yaml içinde invalid_action_penalty).
2. **ent_coef = 0.0, 0.01, 0.05.** Entropi katsayısı, politikanın erken tek seçeneğe kilitlenmesini engeller.

## Çıktılar

- runs klasörü: her deney ve seed için best_model.zip ve evaluations.npz (deney adı örneğin mask1_ent0.01).
- runs/training_times.csv: koşu süreleri.
- results/maskable_ppo.csv: seed başına test sonuçları.
- results klasöründe grafikler: learning_curve.png, ablation_masking.png, ablation_ent_coef.png.

runs klasörü ve grafik dosyaları git'e eklenmez (.gitignore).

## Durum ve bilinen sınırlar

- Kod ortak WordleEnv ile çalışıyor. 2 seed ve 20 bin adımlık duman testiyle eğitim, her iki ablation, grafikler ve demo
  doğrulandı. **500 bin adımlık tam eğitim ve ablation sonuçları henüz bu branch'te yok.**
- Karşılaştırma raporunda MaskablePPO'yu temsil eden sayı, behaviorcloning branch'indeki sıfırdan MaskablePPO
  kontrol koşusu: 3.373 ± 0.058 ortalama tahmin (RandomConsistent 3.351). Yani sıfırdan eğitilen PPO bu ortamda
  adaylardan rastgele seçmenin düzeyinde kaldı.
- Ortamdaki 80 boyutlu gözlem hangi kelimelerin aday olduğunu içermiyor. Raporun ana açıklaması bu. Gözleme aday
  bilgisi eklemek test edilmemiş bir hipotezdir.
- "Geçerli aksiyon", adaylarla tutarlı kelime demektir (hard mode). Maske açıkken ajan, yalnızca bilgi toplayan ama aday
  olamayacak kelimeleri oynayamaz. Bu yüzden EntropySolver'ın tüm kelimelerden seçen sürümünü geçmesi beklenmez.
