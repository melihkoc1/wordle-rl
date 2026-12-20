"""
bc_ppo.py
=========
Wordle için iki aşamalı eğitim: Behavior Cloning (BC) -> MaskablePPO ince ayarı.

Aşama 1 - Behavior Cloning
    * Uzman: baselines.EntropySolver'ın aday-kısıtlı hali (MaskedEntropySolver).
      Orijinal EntropySolver tüm kelimeler arasından seçer; ancak MaskablePPO yalnızca
      action_masks() ile izin verilen (ipuçlarıyla tutarlı) kelimeleri oynayabilir.
      Maske dışı bir uzman aksiyonunun logiti -inf olacağından cross-entropy sonsuz olurdu;
      bu yüzden etiketler aynı entropi fonksiyonlarıyla, yalnız adaylar arasından seçilir.
    * ~50.000 (gözlem, uzman aksiyonu, maske) örneği eğitim gizli kelimeleriyle toplanır.
      (--explore-eps: adımların küçük bir kısmında rastgele geçerli kelime oynanır, etiket yine
      uzmandır -> uzmanın kendi gidişatında görmediği durumlar da kapsanır, DAgger benzeri.)
    * MaskablePPO aktör yolunun BİREBİR aynısı olan ağ (BCPolicyNet) maskeli cross-entropy ile
      eğitilir; geçersiz aksiyonların logitleri -inf yapılır.
    * Doğrulama (episode bazında ayrılmış %10): uzmanla aksiyon uyumu + ortalama tahmin.

Aşama 2 - PPO ince ayarı
    * BC ağırlıkları state_dict anahtar eşlemesiyle MaskablePPO politikasına yüklenir
      (policy_net -> mlp_extractor.policy_net, action_net -> action_net).
      Değer (value) başı sıfırdan başlar; aktörü bozmamak için önce kısa bir Monte-Carlo
      ısınmasıyla yalnızca değer başı eğitilir.
    * Düşük öğrenme oranı, düşük ent_coef, dar clip_range ve target_kl ile ince ayar.

Karşılaştırma (5 seed, her seed kendi eğitim/test bölünmesiyle, test kümesinde):
    EntropySolver vs Yalnız BC vs Sıfırdan PPO vs BC+PPO
    -> results/bc_ppo_comparison.png, results/bc_ppo_summary.csv,
       results/bc_ppo_per_seed.csv, results/bc_ppo_results.json
Ek analiz: BC ile ince ayarlı politikanın farklı kelime seçtiği 10 durum yazdırılır.

Kullanım:
    python bc_ppo.py                 # tam deney (5 seed)
    python bc_ppo.py --quick         # birkaç dakikalık duman testi
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # ekransız ortamlarda da çalışsın
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv

from baselines import EntropySolver, entropy_scores, partition_counts
from wordle_env import EnvConfig, ModelAgent, WordleEnv, decode_feedback, evaluate

# --------------------------------------------------------------------------- #
# Ortak mimari: hem BC ağı hem MaskablePPO politikası bunu kullanır
# --------------------------------------------------------------------------- #
NET_ARCH = [256, 256]
ACTIVATION = nn.Tanh  # SB3 MlpPolicy varsayılanı


def ppo_policy_kwargs() -> dict:
    return dict(net_arch=dict(pi=list(NET_ARCH), vf=list(NET_ARCH)), activation_fn=ACTIVATION)


# Sıfırdan PPO: standart hiperparametreler
SCRATCH_PPO = dict(learning_rate=3e-4, n_steps=256, batch_size=256, n_epochs=10,
                   gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, vf_coef=0.5)
# BC sonrası ince ayar: düşük LR + düşük entropi + dar güven bölgesi (BC bilgisini koru)
FINETUNE_PPO = dict(learning_rate=2e-5, n_steps=256, batch_size=256, n_epochs=5,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.1, ent_coef=1e-3, vf_coef=0.5,
                    target_kl=0.02)

FB_SYMBOL = {0: "-", 1: "Y", 2: "G"}


# =========================================================================== #
# Uzman: aday-kısıtlı EntropySolver
# =========================================================================== #
class MaskedEntropySolver(EntropySolver):
    """EntropySolver'ın yalnız tutarlı adaylar (action_masks) arasından seçen hali.

    Açılış kelimesi ve entropi hesabı EntropySolver ile aynıdır (baselines.py'deki
    partition_counts / entropy_scores yeniden kullanılır). Karar yalnızca aday kümesine
    bağlı olduğundan önbelleğe alınır; eşitlikte en küçük indeks -> deterministik.
    """
    name = "EntropySolver (aday-kısıtlı)"

    def __init__(self, opening: str | None = "raise"):
        super().__init__(opening=opening)
        self._cache: dict[bytes, int] = {}

    @staticmethod
    def guess_entropies(env: WordleEnv, cand: np.ndarray) -> np.ndarray:
        """Tüm N kelime için, aday kümesi üzerindeki geri bildirim entropisi (bit)."""
        return entropy_scores(partition_counts(env, cand))

    def act(self, obs, env: WordleEnv) -> int:
        cand = env.candidate_indices
        if len(cand) <= 2:
            return int(cand[0])
        if env.turn == 0 and self.opening in env.word_to_index:
            return env.word_to_index[self.opening]  # ilk turda her kelime adaydır
        key = cand.astype(np.int32).tobytes()
        if key not in self._cache:
            h = self.guess_entropies(env, cand)[cand]
            self._cache[key] = int(cand[int(np.argmax(h))])
        return self._cache[key]


# =========================================================================== #
# Aşama 1a: Uzman verisi toplama
# =========================================================================== #
@dataclass
class BCDataset:
    obs: np.ndarray       # (M, obs_dim) float32
    actions: np.ndarray   # (M,) int64  - uzman aksiyonu
    masks: np.ndarray     # (M, N) bool - geçerli aksiyonlar
    episode: np.ndarray   # (M,) int64  - episode kimliği (train/val ayrımı için)

    def __len__(self) -> int:
        return len(self.actions)

    def subset(self, idx: np.ndarray) -> "BCDataset":
        return BCDataset(self.obs[idx], self.actions[idx], self.masks[idx], self.episode[idx])


def collect_expert_data(expert: MaskedEntropySolver, config: EnvConfig, n_samples: int,
                        seed: int, explore_eps: float = 0.1) -> BCDataset:
    """Uzmanı eğitim kelimeleriyle oynatıp (gözlem, aksiyon, maske) örnekleri toplar."""
    env = WordleEnv(config=config, split="train", seed=seed)
    rng = np.random.default_rng(seed)
    obs_l, act_l, mask_l, ep_l = [], [], [], []
    ep = 0
    while len(act_l) < n_samples:
        obs, _ = env.reset(seed=int(np.random.SeedSequence([seed, 7, ep]).generate_state(1)[0]))
        done = False
        while not done and len(act_l) < n_samples:
            mask = env.action_masks()
            a_expert = expert.act(obs, env)
            obs_l.append(obs); act_l.append(a_expert); mask_l.append(mask); ep_l.append(ep)
            # DAgger-benzeri keşif: bazen rastgele geçerli kelime oyna (etiket hâlâ uzman)
            a_play = a_expert if rng.random() >= explore_eps else int(rng.choice(np.flatnonzero(mask)))
            obs, _, done, _, _ = env.step(a_play)
        ep += 1
    return BCDataset(np.asarray(obs_l, np.float32), np.asarray(act_l, np.int64),
                     np.asarray(mask_l, bool), np.asarray(ep_l, np.int64))


def split_by_episode(data: BCDataset, val_ratio: float, seed: int) -> tuple[BCDataset, BCDataset]:
    """Aynı oyunun adımları hem train hem val'e düşmesin diye episode bazında ayırır."""
    eps = np.unique(data.episode)
    val_eps = np.random.default_rng(seed).choice(eps, size=int(len(eps) * val_ratio), replace=False)
    is_val = np.isin(data.episode, val_eps)
    return data.subset(np.flatnonzero(~is_val)), data.subset(np.flatnonzero(is_val))


# =========================================================================== #
# Aşama 1b: BC ağı ve eğitimi
# =========================================================================== #
class BCPolicyNet(nn.Module):
    """MaskablePPO MlpPolicy aktör yolunun birebir kopyası.

    SB3'te:  obs -> FlattenExtractor -> mlp_extractor.policy_net -> action_net -> logits
    Burada:  obs ->                     policy_net               -> action_net -> logits
    Katman adları/sıraları aynı tutuldu ki state_dict eşlemesi basit bir önek değişimi olsun.
    """

    def __init__(self, obs_dim: int, n_actions: int, net_arch=NET_ARCH, activation=ACTIVATION):
        super().__init__()
        layers, last = [], obs_dim
        for h in net_arch:
            layers += [nn.Linear(last, h), activation()]
            last = h
        self.policy_net = nn.Sequential(*layers)
        self.action_net = nn.Linear(last, n_actions)
        # SB3 ile aynı başlatma: gizli katmanlar ortogonal sqrt(2), aksiyon başı 0.01
        for m in self.policy_net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2)); nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.action_net.weight, gain=0.01); nn.init.zeros_(self.action_net.bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.action_net(self.policy_net(obs))

    def masked_logits(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Geçersiz aksiyonların logitleri -inf -> softmax'ta olasılıkları tam 0."""
        return self.forward(obs).masked_fill(~mask, float("-inf"))


class BCAgent:
    """BC ağını ortak `act(obs, env)` arayüzüne (evaluate ile uyumlu) saran sarmalayıcı."""
    name = "Yalnız BC"

    def __init__(self, net: BCPolicyNet):
        self.net = net.eval()

    @torch.no_grad()
    def act(self, obs, env: WordleEnv) -> int:
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        m = torch.as_tensor(env.action_masks()).unsqueeze(0)
        return int(torch.argmax(self.net.masked_logits(o, m)[0]))


@torch.no_grad()
def bc_accuracy(net: BCPolicyNet, data: BCDataset, batch: int = 4096) -> tuple[float, float]:
    """(tüm durumlarda uyum, >1 geçerli aksiyonlu 'gerçek karar' durumlarında uyum)."""
    net.eval()
    preds = []
    for i in range(0, len(data), batch):
        o = torch.as_tensor(data.obs[i:i + batch]); m = torch.as_tensor(data.masks[i:i + batch])
        preds.append(net.masked_logits(o, m).argmax(1).numpy())
    correct = np.concatenate(preds) == data.actions
    nontrivial = data.masks.sum(1) > 1
    return float(correct.mean()), float(correct[nontrivial].mean())


def train_bc(train: BCDataset, val: BCDataset, obs_dim: int, n_actions: int, seed: int,
             epochs: int = 30, batch_size: int = 512, lr: float = 1e-3) -> BCPolicyNet:
    """Maskeli cross-entropy ile BC; en iyi doğrulama uyumundaki ağırlıklar döndürülür."""
    torch.manual_seed(seed)
    net = BCPolicyNet(obs_dim, n_actions)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    obs_t, act_t, mask_t = map(torch.as_tensor, (train.obs, train.actions, train.masks))
    gen = torch.Generator().manual_seed(seed)

    best_acc, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(len(train), generator=gen)
        total = 0.0
        for i in range(0, len(train), batch_size):
            b = perm[i:i + batch_size]
            logits = net.masked_logits(obs_t[b], mask_t[b])
            loss = F.cross_entropy(logits, act_t[b])  # uzman aksiyonu her zaman maskede geçerli
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(b)
        acc, acc_nt = bc_accuracy(net, val)
        if acc > best_acc:
            best_acc, best_state = acc, copy.deepcopy(net.state_dict())
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"    [BC] epoch {epoch:3d}  loss={total / len(train):.4f}  "
                  f"val_acc={acc:.3f}  val_acc(>1 aday)={acc_nt:.3f}")
    net.load_state_dict(best_state)
    return net.eval()


# =========================================================================== #
# Aşama 2a: BC -> MaskablePPO ağırlık aktarımı
# =========================================================================== #
# BC anahtar öneki -> SB3 ActorCriticPolicy anahtar öneki
BC_TO_PPO_PREFIX = {
    "policy_net.": "mlp_extractor.policy_net.",
    "action_net.": "action_net.",
}
VALUE_PREFIXES = ("mlp_extractor.value_net.", "value_net.")


def map_bc_state_dict(bc_state: dict) -> dict:
    mapped = {}
    for k, v in bc_state.items():
        for src, dst in BC_TO_PPO_PREFIX.items():
            if k.startswith(src):
                mapped[dst + k[len(src):]] = v
                break
        else:
            raise KeyError(f"Eşlenmeyen BC anahtarı: {k}")
    return mapped


def load_bc_into_ppo(model: MaskablePPO, bc_net: BCPolicyNet, check_env: WordleEnv) -> None:
    """BC aktör ağırlıklarını PPO politikasına yükler; değer başı rastgele başlangıçta kalır."""
    mapped = map_bc_state_dict(bc_net.state_dict())
    ppo_state = model.policy.state_dict()
    for k, v in mapped.items():  # şekil kontrolü: mimari gerçekten aynı mı?
        assert k in ppo_state, f"PPO politikasında {k} yok"
        assert ppo_state[k].shape == v.shape, f"{k}: {tuple(ppo_state[k].shape)} != {tuple(v.shape)}"

    missing, unexpected = model.policy.load_state_dict(mapped, strict=False)
    assert not unexpected, f"Beklenmeyen anahtarlar: {unexpected}"
    not_value = [k for k in missing if not k.startswith(VALUE_PREFIXES)]
    assert not not_value, f"Aktöre ait yüklenmemiş anahtarlar: {not_value}"

    # Sağlama: aynı durumda iki ağ aynı olasılık dağılımını vermeli
    check_env.reset(seed=0)
    obs, *_ = check_env.step(int(np.flatnonzero(check_env.action_masks())[0]))  # maskesi kısıtlı bir durum
    o = torch.as_tensor(obs).unsqueeze(0).to(model.device)
    m = check_env.action_masks()
    with torch.no_grad():
        p_ppo = model.policy.get_distribution(o, action_masks=m).distribution.probs.cpu()
        p_bc = torch.softmax(bc_net.masked_logits(o.cpu(), torch.as_tensor(m).unsqueeze(0)), -1)
    assert torch.allclose(p_ppo, p_bc, atol=1e-5), "Aktarım sonrası politika BC ile uyuşmuyor"
    print(f"    [Aktarım] {len(mapped)} aktör tensörü yüklendi (olasılıklar BC ile birebir aynı); "
          f"sıfırdan başlayan değer tensörleri: {len(missing)}")


def warmup_value_head(model: MaskablePPO, config: EnvConfig, n_episodes: int, seed: int,
                      epochs: int = 20, lr: float = 1e-3) -> float:
    """Sıfırdan başlayan değer başını, BC politikasının Monte-Carlo getirileriyle ısıtır.

    Rastgele bir kritik, ilk PPO güncellemelerinde gürültülü avantajlar üretip
    BC politikasını bozabilir; burada yalnızca değer parametreleri güncellenir.
    """
    env = WordleEnv(config=config, split="train", seed=seed)
    gamma = model.gamma
    obs_l, ret_l = [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=int(np.random.SeedSequence([seed, 11, ep]).generate_state(1)[0]))
        traj_obs, rewards, done = [], [], False
        while not done:
            a, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=False)
            traj_obs.append(obs)
            obs, r, done, trunc, _ = env.step(int(a))
            rewards.append(r); done = done or trunc
        g, rets = 0.0, []
        for r in reversed(rewards):
            g = r + gamma * g
            rets.append(g)
        obs_l += traj_obs; ret_l += rets[::-1]

    pol = model.policy
    params = list(pol.mlp_extractor.value_net.parameters()) + list(pol.value_net.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    obs_t = torch.as_tensor(np.asarray(obs_l, np.float32), device=model.device)
    ret_t = torch.as_tensor(np.asarray(ret_l, np.float32), device=model.device)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(ret_t), generator=gen)
        for i in range(0, len(ret_t), 256):
            b = perm[i:i + 256]
            loss = F.mse_loss(pol.predict_values(obs_t[b]).squeeze(-1), ret_t[b])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        final = F.mse_loss(pol.predict_values(obs_t).squeeze(-1), ret_t).item()
    print(f"    [Değer ısınması] {len(ret_t)} durum, MSE={final:.3f}")
    return final


# =========================================================================== #
# Aşama 2b: PPO eğitimi ve öğrenme eğrisi
# =========================================================================== #
def make_vec_env(config: EnvConfig, n_envs: int, seed: int) -> DummyVecEnv:
    """Tüm alt ortamlar AYNI seed ile kurulur (aynı eğitim/test bölünmesi);
    episode çeşitliliği vec.seed() ile verilen farklı reset seed'lerinden gelir."""
    vec = DummyVecEnv([lambda: WordleEnv(config=config, split="train", seed=seed) for _ in range(n_envs)])
    vec.seed(seed)
    return vec


class CurveCallback(BaseCallback):
    """Her eval_freq adımda test kümesinde evaluate() çalıştırıp öğrenme eğrisi kaydeder."""

    def __init__(self, eval_env: WordleEnv, eval_freq: int, n_episodes: int, seed: int, label: str):
        super().__init__()
        self.eval_env, self.eval_freq, self.n_episodes = eval_env, eval_freq, n_episodes
        self.seed, self.label = seed, label
        self.steps: list[int] = []
        self.metrics: list[dict] = []
        self._next = 0

    def _record(self) -> None:
        res = evaluate(ModelAgent(self.model), self.eval_env, self.n_episodes, self.seed)
        self.steps.append(self.num_timesteps); self.metrics.append(res)
        print(f"    [{self.label}] t={self.num_timesteps:>7d}  ort.tahmin={res['mean_guesses']:.3f}  "
              f"çözme={res['solve_rate']:.1%}  en kötü={res['worst_case']}")
        self._next = self.num_timesteps + self.eval_freq

    def _on_training_start(self) -> None:
        self._record()  # t=0 noktası (BC+PPO için = yalnız BC performansı)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next:
            self._record()
        return True

    def _on_training_end(self) -> None:
        if self.steps[-1] != self.num_timesteps:
            self._record()


def train_ppo(config: EnvConfig, hparams: dict, args, seed: int, eval_env: WordleEnv, label: str,
              bc_net: BCPolicyNet | None = None):
    set_random_seed(seed)
    vec = make_vec_env(config, args.n_envs, seed)
    model = MaskablePPO("MlpPolicy", vec, policy_kwargs=ppo_policy_kwargs(), seed=seed,
                        verbose=0, device="cpu", **hparams)
    if bc_net is not None:
        load_bc_into_ppo(model, bc_net, WordleEnv(config=config, split="train", seed=seed))
        if args.value_warmup > 0:
            warmup_value_head(model, config, args.value_warmup, seed)
    cb = CurveCallback(eval_env, args.eval_freq, args.eval_episodes, seed, label)
    model.learn(total_timesteps=args.timesteps, callback=cb)
    return model, cb


# =========================================================================== #
# Ek analiz: BC ve ince ayarlı politika nerede ayrışıyor?
# =========================================================================== #
def analyze_differences(bc_net: BCPolicyNet, ft_model: MaskablePPO, expert: MaskedEntropySolver,
                        config: EnvConfig, seed: int, n_examples: int = 10) -> list[dict]:
    """Önce ince ayarlı, sonra BC politikasının oynadığı oyunlarda (önce test, sonra eğitim
    kelimeleri) her durumda iki politikanın seçimini karşılaştırır; farklı olan tekil durumları
    (aynı geçmiş farklı gizli kelimelerde tekrar edebilir) toplayıp yazdırır."""
    bc, ft = BCAgent(bc_net), ModelAgent(ft_model)
    examples, n_states, n_diff, seen = [], 0, 0, set()
    env = WordleEnv(config=config, split="all", seed=seed)
    plans = (("BC+PPO", env.test_indices, "test"), ("BC", env.test_indices, "test"),
             ("BC+PPO", env.train_indices, "train"), ("BC", env.train_indices, "train"))
    for driver, pool, split in plans:
        for secret in pool:
            obs, _ = env.reset(options={"secret": int(secret)})
            done = False
            while not done:
                a_ft, a_bc = ft.act(obs, env), bc.act(obs, env)
                key = tuple(env.history)
                if key not in seen:
                    seen.add(key)
                    n_states += 1
                    if a_ft != a_bc:
                        n_diff += 1
                        if len(examples) < n_examples:
                            cand = env.candidate_indices
                            h = expert.guess_entropies(env, cand)
                            examples.append(dict(
                                where=f"{split}, oynayan={driver}", secret=env.words[secret],
                                turn=env.turn + 1, n_candidates=len(cand),
                                history=[f"{env.words[a]}:{''.join(FB_SYMBOL[v] for v in decode_feedback(c))}"
                                         for a, c in env.history],
                                bc=a_bc, ft=a_ft, expert=expert.act(obs, env),
                                h={a: float(h[a]) for a in (a_bc, a_ft, expert.act(obs, env))},
                                secret_idx=int(secret)))
                obs, _, done, trunc, _ = env.step(a_ft if driver == "BC+PPO" else a_bc)
                done = done or trunc

    def fmt(e, a):
        tag = "  <- gizli kelime" if a == e["secret_idx"] else ""
        return f"{env.words[a]} (H={e['h'][a]:.2f} bit){tag}"

    print(f"\n=== Ek analiz: BC vs BC+PPO farklı seçimler ===")
    print(f"Taranan tekil durum: {n_states}, iki politikanın farklı kelime seçtiği: {n_diff} "
          f"({n_diff / max(n_states, 1):.1%}). İlk {len(examples)} örnek:")
    for i, e in enumerate(examples, 1):
        print(f"[{i:2d}] gizli={e['secret']} ({e['where']})  tur={e['turn']}  aday={e['n_candidates']}")
        print(f"     geçmiş : {' '.join(e['history']) or '(ilk tahmin)'}")
        print(f"     BC     : {fmt(e, e['bc'])}")
        print(f"     BC+PPO : {fmt(e, e['ft'])}")
        print(f"     Uzman  : {fmt(e, e['expert'])}")
    if examples:
        h_bc = np.array([e["h"][e["bc"]] for e in examples]); h_ft = np.array([e["h"][e["ft"]] for e in examples])
        ft_wins = sum(e["ft"] == e["secret_idx"] for e in examples)
        bc_wins = sum(e["bc"] == e["secret_idx"] for e in examples)
        print(f"  -> Ortalama bilgi kazancı: BC={h_bc.mean():.2f}, BC+PPO={h_ft.mean():.2f} bit; "
              f"BC+PPO {int((h_ft > h_bc + 1e-9).sum())}/{len(examples)} örnekte daha bilgilendirici. "
              f"Gizli kelimeyi doğrudan bulma: BC {bc_wins}, BC+PPO {ft_wins}.")
    if len(examples) < n_examples:
        print(f"  (Politikalar yalnızca {len(examples)} tekil durumda ayrıştı: ince ayar BC politikasını "
              f"az değiştirdi. Daha çok fark için --timesteps artırılabilir.)")
    return examples


# =========================================================================== #
# Sonuçları toplama: tablo ve grafik
# =========================================================================== #
METHODS = ["EntropySolver", "Uzman (aday-kısıtlı)", "Yalnız BC", "Sıfırdan PPO", "BC+PPO"]


def summarize(per_seed: list[dict]) -> list[dict]:
    rows = []
    for m in METHODS:
        vals = [r[m] for r in per_seed]
        g = np.array([v["mean_guesses"] for v in vals]); w = np.array([v["solve_rate"] for v in vals])
        rows.append(dict(method=m, n_seeds=len(vals), mean_guesses_mean=float(g.mean()),
                         mean_guesses_std=float(g.std()), solve_rate_mean=float(w.mean()),
                         solve_rate_std=float(w.std()), worst_case_max=max(v["worst_case"] for v in vals)))
    return rows


def print_table(rows: list[dict], per_seed: list[dict]) -> None:
    print(f"\n=== Test kümesi sonuçları ({len(per_seed)} seed, ortalama ± std) ===")
    print(f"{'Yöntem':<22}{'Ort. tahmin':>16}{'6 tahminde çözme':>22}{'En kötü':>9}")
    print("-" * 69)
    for r in rows:
        print(f"{r['method']:<22}{r['mean_guesses_mean']:>8.3f} ± {r['mean_guesses_std']:<5.3f}"
              f"{r['solve_rate_mean'] * 100:>13.1f}% ± {r['solve_rate_std'] * 100:<4.1f}"
              f"{r['worst_case_max']:>8d}")
    acc = np.array([r["Yalnız BC"]["val_acc"] for r in per_seed])
    acc_nt = np.array([r["Yalnız BC"]["val_acc_nontrivial"] for r in per_seed])
    print(f"BC doğrulama uyumu (uzmanla aynı aksiyon): {acc.mean():.3f} ± {acc.std():.3f}  "
          f"(>1 aday olan durumlarda: {acc_nt.mean():.3f} ± {acc_nt.std():.3f})")
    print("(Çözülemeyen oyunlar ortalamada max_turns + 1 = 7 tahmin sayılır.)")


def plot_comparison(curves: dict, rows: list[dict], out: Path) -> None:
    """Tek eksende: sıfırdan PPO ve BC+PPO öğrenme eğrileri (seed ort. ± std),
    EntropySolver ve yalnız BC referans çizgileri."""
    colors = {"Sıfırdan PPO": "#257de0", "BC+PPO": "#f47230", "EntropySolver": "#00b894"}
    ref = {r["method"]: r["mean_guesses_mean"] for r in rows}
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    all_y = list(ref.values())

    for label in ("Sıfırdan PPO", "BC+PPO"):
        n = min(len(s) for s in curves[label]["steps"])
        steps = np.asarray(curves[label]["steps"][0][:n])
        ys = np.array([g[:n] for g in curves[label]["guesses"]])
        mu, sd = ys.mean(0), ys.std(0)
        all_y += list(mu - sd) + list(mu + sd)
        ax.plot(steps, mu, color=colors[label], lw=2, label=label)
        ax.fill_between(steps, mu - sd, mu + sd, color=colors[label], alpha=0.15, lw=0)
        ax.annotate(f"{label} {mu[-1]:.2f}", (steps[-1], mu[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color="#191919")

    ax.axhline(ref["EntropySolver"], color=colors["EntropySolver"], lw=2, ls="--",
               label=f"EntropySolver ({ref['EntropySolver']:.2f})")
    ax.axhline(ref["Yalnız BC"], color="#666666", lw=1.5, ls=":",
               label=f"Yalnız BC, ince ayarsız ({ref['Yalnız BC']:.2f})")

    n_seeds = len(curves["BC+PPO"]["guesses"])
    ax.set_xlabel("PPO ortam adımı")
    ax.set_ylabel("Test kümesi ort. tahmin sayısı (düşük = iyi)")
    ax.set_title(f"Wordle: sıfırdan PPO vs BC+PPO vs EntropySolver ({n_seeds} seed, ort. ± std)", fontsize=10)
    ax.set_ylim(min(all_y) - 0.15, max(all_y) + 0.25)
    ax.grid(True, color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.margins(x=0.14)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


# =========================================================================== #
# Bir seed için tüm deney
# =========================================================================== #
def run_seed(seed: int, args, config: EnvConfig, out: Path) -> tuple[dict, dict]:
    print(f"\n##### SEED {seed} #####")
    set_random_seed(seed)
    test_env = WordleEnv(config=config, split="test", seed=seed)  # bölünme seed'e bağlı
    obs_dim, n_actions = test_env.observation_space.shape[0], test_env.n_words
    expert = MaskedEntropySolver()
    results, curves = {}, {}

    # --- Referanslar
    results["EntropySolver"] = evaluate(EntropySolver(), test_env, args.eval_episodes, seed)
    results["Uzman (aday-kısıtlı)"] = evaluate(expert, test_env, args.eval_episodes, seed)

    # --- Aşama 1: BC
    t0 = time.time()
    data = collect_expert_data(expert, config, args.bc_samples, seed, args.explore_eps)
    train_d, val_d = split_by_episode(data, 0.1, seed)
    print(f"  [Veri] {len(data)} örnek ({len(np.unique(data.episode))} oyun) "
          f"-> train {len(train_d)} / val {len(val_d)}  ({time.time() - t0:.1f}s)")
    bc_net = train_bc(train_d, val_d, obs_dim, n_actions, seed, epochs=args.bc_epochs)
    acc, acc_nt = bc_accuracy(bc_net, val_d)
    # Doğrulama oyunları: eğitim kelimeleri, BC verisinde kullanılmayan episode seed'leri
    val_play = evaluate(BCAgent(bc_net), WordleEnv(config=config, split="train", seed=seed),
                        args.val_games, seed + 10_000)
    results["Yalnız BC"] = evaluate(BCAgent(bc_net), test_env, args.eval_episodes, seed)
    results["Yalnız BC"].update(val_acc=acc, val_acc_nontrivial=acc_nt, val_mean_guesses=val_play["mean_guesses"])
    print(f"  [BC] doğrulama: uyum={acc:.3f} (>1 aday: {acc_nt:.3f}), ort.tahmin={val_play['mean_guesses']:.3f}"
          f"  |  test ort.tahmin: BC={results['Yalnız BC']['mean_guesses']:.3f}, "
          f"uzman={results['Uzman (aday-kısıtlı)']['mean_guesses']:.3f}, "
          f"EntropySolver={results['EntropySolver']['mean_guesses']:.3f}")

    # --- Sıfırdan PPO
    _, cb_s = train_ppo(config, SCRATCH_PPO, args, seed, test_env, "Sıfırdan PPO")
    results["Sıfırdan PPO"], curves["Sıfırdan PPO"] = cb_s.metrics[-1], cb_s

    # --- Aşama 2: BC + PPO ince ayarı
    ft, cb_f = train_ppo(config, FINETUNE_PPO, args, seed, test_env, "BC+PPO", bc_net=bc_net)
    results["BC+PPO"], curves["BC+PPO"] = cb_f.metrics[-1], cb_f

    models = out / "bc_ppo_models"; models.mkdir(exist_ok=True)
    torch.save(bc_net.state_dict(), models / f"bc_policy_seed{seed}.pt")
    ft.save(models / f"bc_ppo_seed{seed}")
    if seed == args.seeds[0]:  # ek analiz ilk seed için
        analyze_differences(bc_net, ft, expert, config, seed, n_examples=10)
    return results, curves


# =========================================================================== #
# Giriş noktası
# =========================================================================== #
def parse_args():
    p = argparse.ArgumentParser(description="Wordle: Behavior Cloning + MaskablePPO ince ayarı")
    p.add_argument("--config", default="config.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--bc-samples", type=int, default=50_000)
    p.add_argument("--bc-epochs", type=int, default=30)
    p.add_argument("--explore-eps", type=float, default=0.1, help="veri toplamada rastgele adım oranı")
    p.add_argument("--val-games", type=int, default=200, help="BC doğrulama oyunu sayısı")
    p.add_argument("--eval-episodes", type=int, default=200, help="test değerlendirmesi (run_baselines ile aynı)")
    p.add_argument("--timesteps", type=int, default=150_000, help="her PPO koşusu için adım")
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--eval-freq", type=int, default=10_000)
    p.add_argument("--value-warmup", type=int, default=500, help="değer başı ısınma oyunu (0=kapalı)")
    p.add_argument("--out", default="results")
    p.add_argument("--quick", action="store_true", help="küçük ayarlarla hızlı duman testi")
    args = p.parse_args()
    if args.quick:
        args.seeds = args.seeds[:2]
        args.bc_samples, args.bc_epochs, args.timesteps = 5_000, 5, 6_000
        args.eval_freq, args.value_warmup, args.val_games, args.eval_episodes = 2_048, 100, 50, 100
    return args


def main():
    args = parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    config = EnvConfig.from_json(args.config)
    probe = WordleEnv(config=config)
    print(f"Kelime: {probe.n_words}  |  gizli kelime train/test: {len(probe.train_indices)}/"
          f"{len(probe.test_indices)}  |  seeds: {args.seeds}")
    print(f"Ödüller: adım={config.step_reward}, çözme=+{config.win_reward}, kaybetme={config.lose_reward}")

    t_start = time.time()
    per_seed, all_curves = [], {k: {"steps": [], "guesses": []} for k in ("Sıfırdan PPO", "BC+PPO")}
    for seed in args.seeds:
        res, curves = run_seed(seed, args, config, out)
        per_seed.append(res)
        for k, cb in curves.items():
            all_curves[k]["steps"].append(cb.steps)
            all_curves[k]["guesses"].append([m["mean_guesses"] for m in cb.metrics])

    rows = summarize(per_seed)
    print_table(rows, per_seed)
    plot_comparison(all_curves, rows, out / "bc_ppo_comparison.png")
    write_csv(out / "bc_ppo_summary.csv", rows)
    write_csv(out / "bc_ppo_per_seed.csv",
              [{"seed": s, "method": m, **{k: v for k, v in r[m].items()}}
               for s, r in zip(args.seeds, per_seed) for m in ("EntropySolver", "Uzman (aday-kısıtlı)",
                                                               "Sıfırdan PPO", "BC+PPO")]
              + [{"seed": s, "method": "Yalnız BC", **{k: r["Yalnız BC"][k] for k in
                  ("mean_guesses", "solve_rate", "worst_case", "mean_reward", "n_episodes")}}
                 for s, r in zip(args.seeds, per_seed)])
    with open(out / "bc_ppo_results.json", "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), config=asdict(config),
                       per_seed=per_seed, curves=all_curves, summary=rows), f, indent=2, ensure_ascii=False)
    print(f"\nKaydedildi: {out / 'bc_ppo_comparison.png'}, {out / 'bc_ppo_summary.csv'}, "
          f"{out / 'bc_ppo_per_seed.csv'}, {out / 'bc_ppo_results.json'}")
    print(f"Toplam süre: {(time.time() - t_start) / 60:.1f} dk")


if __name__ == "__main__":
    main()
