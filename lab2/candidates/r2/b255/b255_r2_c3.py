# IDEA: Shift-marginalised EMA teacher: masked/shifted context views (and the clean view) predict the EMA target encoder's embedding averaged over all 9 one-pixel shifts of the image, and encode() returns exactly that quantity (EMA weights, mean over the 9 shifts). The probed embedding is thus the low-variance prediction target itself, with position nuisance averaged out rather than learned away, and weight averaging removes late-SGD noise.
# TAGS: target-encoder, views, objective, optimisation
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

def shift_bank(Xt):
    # all 9 one-pixel shifts of every image: (9, N, 64). Pure augmentation, nothing fitted.
    img = F.pad(Xt.view(-1, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, :, dy:dy + 8, dx:dx + 8].reshape(-1, 64) for dy in range(3) for dx in range(3)])

def patch_mask(B, lo, hi, gen):
    # per-sample number of dropped 2x2 patches in [lo, hi]; returns (B,64) pixel mask
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def masked_view(img, mask):
    return torch.cat([img * mask, mask], 1)

def set_lr(opt, base, frac):
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def shift_mean(net, x):
    # mean embedding over the 9 one-pixel shifts of x (B,64)
    s = shift_bank(x)                                   # (9,B,64)
    v = clean_view(s.reshape(-1, 64))
    return net(v).view(9, x.shape[0], EMB_DIM).mean(0)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = Encoder(); tgt.load_state_dict(enc.state_dict())
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    base_lr = 2e-3
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); bank = shift_bank(Xt)
    lam = 0.05; t0 = time.time(); T = time_budget_s * 0.78; B = 256
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, base_lr, frac)
        idx = torch.randint(0, N, (B,), generator=gen); b = Xt[idx]
        with torch.no_grad(): zt = shift_mean(tgt, b)   # teacher: EMA weights, averaged over shifts
        zo = enc(clean_view(b))                         # online clean embedding: SIGReg anchor (prevents collapse)
        loss_pred = F.mse_loss(pred(zo), zt); reg = sigreg(zo)
        for _ in range(2):
            img = bank[torch.randint(0, 9, (B,), generator=gen), idx]
            zc = enc(masked_view(img, patch_mask(B, 3, 8, gen)))
            loss_pred = loss_pred + F.mse_loss(pred(zc), zt)
            reg = reg + 0.5 * sigreg(zc)
        loss = (1 - lam) * loss_pred / 3 + lam * reg / 2
        opt.zero_grad(); loss.backward(); opt.step()
        m = 0.98 + 0.015 * min(1.0, frac)               # EMA momentum 0.98 -> 0.995
        with torch.no_grad():
            for pt, p in zip(tgt.parameters(), enc.parameters()): pt.mul_(m).add_(p, alpha=1 - m)
    tgt.eval()
    def encode(Xnp):
        with torch.no_grad():
            return shift_mean(tgt, torch.from_numpy(Xnp.astype(np.float32))).numpy()
    return encode
