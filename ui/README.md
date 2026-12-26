# Arayüz

Dört algoritmayı tarayıcıdan ayrı ayrı seçip çalıştırır: Q-Learning, Masked DQN, MaskablePPO, BC + PPO.

```bash
./ui/kurulum.sh                    # branch'leri .worktrees/ altına açar; güncellemek için tekrar çalıştırın
venv/bin/python ui/dqn_egit.py     # yalnızca ilk sefer (~3 dk): DQN ağırlıkları repoda yok
venv/bin/python ui/app.py          # http://127.0.0.1:8000  (--port ile değişir)
```

Branch'lerdeki `wordle_env.py` ve `baselines.py` aynı adla farklı içerik taşır. Bu yüzden branch'ler merge
edilmez: her biri kendi worktree'sinde durur ve her algoritma ayrı bir süreçte (`worker.py`) kendi koduyla çalışır.

| Algoritma | Kod | Model |
|---|---|---|
| Q-Learning | `q-learning` | branch içindeki `results/q_policy.csv` |
| Masked DQN | `masked-dqn` | `ui/models/` (`dqn_egit.py` üretir) |
| MaskablePPO | `maskppo` | ana klasördeki `runs/mask1_ent0.01/` (repoda yok) |
| BC + PPO | `behavior-cloning` | branch içindeki `results/bc_ppo_models/` |
