# IDEA: Complementary-region latent prediction: each masked context view must predict both the embedding of the clean unmasked image and, through a mask-conditioned predictor, the embedding of its own complement view (exactly the patches it was missing, same shift). Predicting what the hidden parts look like in latent space forces the 16-d code to carry where/what stroke content, not just view-invariant identity, which should retain the information PCA keeps while still being semantic.
# TAGS: objective, predictor, views, masking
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
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    allv = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)  # (9,B,8,8)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return allv[idx, torch.arange(B)]                      # (B,8,8)

def patch_mask(B, n_drop, gen):
    # n_drop: int or (B,) tensor; drops that many of the 16 2x2 patches per sample (vectorised)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    keep = (rank >= n_drop.view(B, 1)).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)

def make_view(x, gen, n_drop=4):
    B = x.shape[0]
    img = shift(x, gen); mask = patch_mask(B, n_drop, gen)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))          # context -> clean image
    pred_c = nn.Sequential(nn.Linear(EMB_DIM + 32, 128), nn.GELU(), nn.Linear(128, EMB_DIM))  # context + masks -> complement
    params = list(enc.parameters()) + list(pred.parameters()) + list(pred_c.parameters())
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85; B = 256
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 2e-3, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        zt = enc(make_view(b, gen, 0))                      # clean target view (shift only)
        lp = 0.; lc = 0.; reg = 2 * sigreg(zt)
        for _ in range(2):
            img = shift(b, gen)
            nd = torch.randint(4, 11, (B,), generator=gen)
            rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
            keep16 = (rank >= nd.view(B, 1)).float()
            m = keep16.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 64)
            x = img.reshape(B, 64)
            zc = enc(torch.cat([x * m, m], 1))
            zk = enc(torch.cat([x * (1 - m), 1 - m], 1))    # complement view: the hidden patches only
            lp = lp + F.mse_loss(pred(zc), zt) / 2
            lc = lc + F.mse_loss(pred_c(torch.cat([zc, keep16, 1 - keep16], 1)), zk.detach()) / 2
            reg = reg + sigreg(zc) / 2 + sigreg(zk) / 2
        loss_pred = 0.7 * lp + 0.3 * lc
        loss = (1 - lam) * loss_pred + lam * reg / 4
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
