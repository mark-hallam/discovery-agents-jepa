# IDEA: I-JEPA-style part prediction with contiguous block masks: a random rectangle of the 4x4 patch grid (2-6 patches) is cut from a shifted context view; a mask-conditioned predictor (told which block is missing) must predict both the latent of the clean full image and the latent of the cut-out block shown alone. Predicting a whole missing stroke region from the rest forces shape-level (class) features instead of the pixel-variance features PCA keeps.
# TAGS: masking, objective, predictor
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
    D = z.shape[1]
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A                                     # (N, n_dirs)
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t                      # (N, n_dirs, n_t)
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def shift(x, gen):
    B = x.shape[0]
    imgp = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    d = torch.randint(0, 3, (2, B), generator=gen)
    ar = torch.arange(8)
    rows = (d[1][:, None] + ar)[:, :, None]; cols = (d[0][:, None] + ar)[:, None, :]
    return imgp[torch.arange(B)[:, None, None], rows, cols].reshape(B, 64)

def block_mask(B, gen):
    # Per-sample random rectangle on the 4x4 patch grid: h,w in {1,2,3}, area 2..6. Returns block (B,16) with 1 = in block.
    hs = torch.randint(1, 4, (B,), generator=gen); ws = torch.randint(1, 4, (B,), generator=gen)
    bad = (hs * ws < 2) | (hs * ws > 6)
    ws = torch.where(bad & (hs * ws < 2), torch.full_like(ws, 2), ws)
    ws = torch.where(hs * ws > 6, torch.full_like(ws, 2), ws)
    r0 = (torch.rand(B, generator=gen) * (5 - hs).float()).long()
    c0 = (torch.rand(B, generator=gen) * (5 - ws).float()).long()
    ar = torch.arange(4)
    rin = (ar[None] >= r0[:, None]) & (ar[None] < (r0 + hs)[:, None])
    cin = (ar[None] >= c0[:, None]) & (ar[None] < (c0 + ws)[:, None])
    return (rin[:, :, None] & cin[:, None, :]).float().view(B, 16)

def up(m):
    B = m.shape[0]
    return m.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

class Predictor(nn.Module):
    # Predicts a target latent from the context latent plus the 16-d block indicator; head 0 = clean image, head 1 = block.
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, 2 * EMB_DIM))
    def forward(self, z, blk):
        o = self.net(torch.cat([z, blk], 1))
        return o[:, :EMB_DIM], o[:, EMB_DIM:]

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = Predictor()
    base_lr = 1e-3
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); lam = 0.05; steps = 0; B = 256
    T = time_budget_s * 0.82
    while True:
        el = time.time() - t0
        if el > T: break
        frac = el / T
        for g in opt.param_groups:
            g["lr"] = base_lr * min(1.0, (steps + 1) / 50.0) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        xs = shift(b, gen)
        blk = block_mask(B, gen); keep = 1 - blk
        ctx = torch.cat([xs * up(keep), up(keep)], 1)          # shifted image, block removed
        tgt_blk = torch.cat([xs * up(blk), up(blk)], 1)        # the removed block shown alone
        V = torch.cat([clean_view(b), ctx, tgt_blk], 0)
        Z = enc(V); zc, zx, zb = Z[:B], Z[B:2 * B], Z[2 * B:]
        p_clean, p_blk = pred(zx, blk)
        loss_pred = F.mse_loss(p_clean, zc) + 0.5 * F.mse_loss(p_blk, zb)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + sigreg(zx) + 0.5 * sigreg(zb)) / 2.5
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            return enc(clean_view(x)).numpy()
    return encode
