# IDEA: Drop the assumption that the two views show the same content and the predictor only has to be invariant. Views are COMPLEMENTARY patch sets (context never sees the target's patches), and the predictor is told which patches the target holds and the relative shift, so it must infer unseen content in latent space; the full image is one more target mask, which keeps encode() in distribution.
# TAGS: masking, predictor, views, objective
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
    D = z.shape[1]
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised). Returns (B,64) and (B,2) offsets in {-1,0,1}.
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    crops = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 1)
    idx = torch.randint(0, 9, (B,), generator=gen)
    out = crops[torch.arange(B), idx]
    off = torch.stack([idx // 3 - 1, idx % 3 - 1], 1).float()
    return out, off

def patch_keep(B, k, gen):
    # (B,16) 0/1 keep map with k[b] random 2x2 patches kept per sample (vectorised).
    r = torch.rand(B, 16, generator=gen)
    rank = r.argsort(1).argsort(1)
    return (rank < k.view(B, 1)).float()

def apply_mask(x, keep):
    B = x.shape[0]
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([x * mask, mask], 1)

def full_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(full_view(x)).numpy()
    return encode

class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMB_DIM + 16 + 2, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, z, tgt_keep, rel): return self.net(torch.cat([z, tgt_keep, rel], 1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = Predictor()
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); budget = time_budget_s * 0.8; B = 256
    ones16 = torch.ones(B, 16); zero2 = torch.zeros(B, 2)
    while True:
        el = time.time() - t0
        if el >= budget: break
        set_lr(opt, el / budget)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        ka = patch_keep(B, torch.randint(6, 11, (B,), generator=gen), gen)   # context keeps 6..10 patches
        kb = 1.0 - ka                                                         # target holds the rest
        xa, oa = shift(b, gen); xb, ob = shift(b, gen)
        za = enc(apply_mask(xa, ka)); zb = enc(apply_mask(xb, kb)); zf = enc(full_view(b))
        loss_pred = (F.mse_loss(pred(za, kb, ob - oa), zb) + F.mse_loss(pred(zb, ka, oa - ob), za)
                     + F.mse_loss(pred(za, ones16, -oa), zf) + F.mse_loss(pred(zb, ones16, -ob), zf)) / 2
        loss_reg = (sigreg(za) + sigreg(zb) + sigreg(zf)) / 3
        loss = (1 - lam) * loss_pred + lam * loss_reg
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
