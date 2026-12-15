# IDEA: Shift-centroid clean target with matched shift-averaged encoding. Masked, shifted context views predict the MEAN embedding of the clean image under 3 random 1-pixel shifts (a lower-variance, translation-invariant target that is still unmasked), and encode() returns the mean embedding over all 9 clean shifts, so the probe sees exactly the quantity that was trained as the target and pixel-jitter noise is averaged out.
# TAGS: views, objective, other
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

def shift_batch(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised). returns (B,8,8)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    d = torch.randint(0, 3, (B, 2), generator=gen)
    ar = torch.arange(8)
    rows = (d[:, 1:2] + ar).view(B, 8, 1).expand(B, 8, 8)
    cols = (d[:, 0:1] + ar).view(B, 1, 8).expand(B, 8, 8)
    return img[torch.arange(B).view(B, 1, 1), rows, cols]

def patch_mask(B, n_drop, gen):
    r = torch.rand(B, 16, generator=gen)
    keep = (r.argsort(1).argsort(1) >= n_drop).float()
    return keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)

def ctx_view(b, gen, lo=3, hi=8):
    B = b.shape[0]
    img = shift_batch(b, gen)
    n_drop = int(torch.randint(lo, hi + 1, (1,), generator=gen))
    mask = patch_mask(B, n_drop, gen)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def all_shifts(x):
    # (9, B, 64): all 1-pixel shifts with zero padding (pure augmentation, nothing fitted)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)])

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time(); torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); lam = 0.05
    bank = all_shifts(Xt)                              # (9, N, 64)
    train_time = time_budget_s * 0.8; B = 256; ar = torch.arange(B)
    while True:
        frac = (time.time() - t0) / train_time
        if frac >= 1.0: break
        lr = 2e-3 * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups: g['lr'] = lr
        idx = torch.randint(0, N, (B,), generator=gen)
        b = Xt[idx]
        # clean target: centroid of 3 clean views (unshifted + 2 random shifts)
        s1 = bank[torch.randint(0, 9, (B,), generator=gen), idx]
        s2 = bank[torch.randint(0, 9, (B,), generator=gen), idx]
        zs = enc(clean_view(torch.cat([b, s1, s2], 0))).view(3, B, EMB_DIM)
        zt = zs.mean(0)
        loss_pred = 0.0; reg = sigreg(zt) + 0.5 * sigreg(zs[0])
        for _ in range(2):
            zc = enc(ctx_view(b, gen))
            loss_pred = loss_pred + F.mse_loss(pred(zc), zt)
            reg = reg + 0.25 * sigreg(zc)
        loss = (1 - lam) * loss_pred / 2 + lam * reg / 1.5
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            sh = all_shifts(x)                          # (9, M, 64)
            z = enc(clean_view(sh.reshape(-1, 64))).view(9, x.shape[0], EMB_DIM)
            # weight the unshifted view a bit more, matching the training centroid's emphasis
            w = torch.full((9, 1, 1), 1.0); w[4] = 3.0
            return ((z * w).sum(0) / w.sum()).numpy()
    return encode
