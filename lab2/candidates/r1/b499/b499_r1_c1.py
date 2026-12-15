# IDEA: Drop the assumption that both views must be corrupted. The target is the embedding of the CLEAN, unshifted, unmasked image (exactly what encode() sees at test time); two shifted, masked contexts each predict it. Removes the train/test input mismatch; vectorised views and a time-based cosine schedule give more steps.
# TAGS: views, masking, objective, optimisation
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

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); budget = time_budget_s * 0.8; B = 256
    while True:
        el = time.time() - t0
        if el >= budget: break
        set_lr(opt, el / budget)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        zc = enc(full_view(b))                                   # clean target, in-distribution for encode()
        ctx = []
        for _ in range(2):
            xs, _ = shift(b, gen)
            k = torch.randint(8, 14, (B,), generator=gen)       # keep 8..13 of 16 patches
            ctx.append(enc(apply_mask(xs, patch_keep(B, k, gen))))
        loss_pred = sum(F.mse_loss(pred(z), zc) for z in ctx) / 2
        loss_reg = 0.5 * sigreg(zc) + 0.25 * (sigreg(ctx[0]) + sigreg(ctx[1]))
        loss = (1 - lam) * loss_pred + lam * loss_reg
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
