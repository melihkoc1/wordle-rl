"""Arayüzün kullanacağı DQN modelini masked-dqn branch'inin kendi train() koduyla eğitir.

Branch ağırlıkları repoya koymadığı için bir kez gereklidir. Ayarlar branch'teki
word_features deneyiyle aynıdır, yalnızca süre kısadır: 4 çekirdekli CPU'da ~3 dk süren 12 bin adım.
Rapordaki deney 60 bin adımdır (--timesteps 60000). Çıktı: ui/models/dqn_word_features_seed<S>.pt

    venv/bin/python ui/dqn_egit.py [--seed 0] [--timesteps 12000] [--threads 2]
"""
import argparse
import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / ".worktrees" / "masked-dqn" / "dqn"))

import torch  # noqa: E402
from config import DQN_CONFIG, DQN_EXTRA_VARIANTS  # noqa: E402
from masked_dqn import train  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=0)
p.add_argument("--timesteps", type=int, default=12_000)
p.add_argument("--threads", type=int, default=2, help="küçük ağ: 2'den fazlası belirgin hız katmıyor")
a = p.parse_args()

torch.set_num_threads(a.threads)
cfg = dataclasses.replace(DQN_CONFIG, **DQN_EXTRA_VARIANTS["word_features"], total_timesteps=a.timesteps)
agent, _, final = train(a.seed, "word_features", cfg)
out = ROOT / "ui" / "models" / f"dqn_word_features_seed{a.seed}.pt"
agent.save(out)
print("Kaydedildi:", out, final)
