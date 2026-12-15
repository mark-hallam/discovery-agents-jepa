# IDEA: Spectral SIGReg: instead of forcing an isotropic N(0,I) embedding (which gives noisy dims the same weight as signal dims in a 10-shot probe), SIGReg is applied to z/s with a fixed power-law scale s_k = k^-0.5, so the target is N(0, diag(s^2)). Prediction MSE then pays most to put the most predictable content in the high-variance dims, giving a PCA-like ordered spectrum learned by latent prediction. Asymmetric clean-target JEPA base.
# TAGS: regularizer, objective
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

def shift_imgs(x, dx, dy):
    # x: (B,64); dx, dy: (B,) long in {0,1,2} (1 = no shift). Per-sample shift by up to 1 pixel, zero fill.
    B = x.shape[0]
    imgp = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    ar = torch.arange(8)
    rows = (dy[:, None] + ar)[:, :, None]; cols = (dx[:, None] + ar)[:, None, :]
    return imgp[torch.arange(B)[:, None, None], rows, cols].reshape(B, 64)

def patch_mask(B, drop, gen):
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= drop).float()
    return keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); lam = 0.05; steps = 0
    s = torch.arange(1, EMB_DIM + 1, dtype=torch.float32) ** -0.5   # fixed target std per dim: 1 ... 0.25
    B = 256; T = time_budget_s * 0.82
    while True:
        el = time.time() - t0
        if el > T: break
        for g in opt.param_groups: g['lr'] = 1e-3 * min(1.0, (steps + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * el / T)))
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        drop = int(torch.randint(2, 7, (1,), generator=gen))
        d = torch.randint(0, 3, (2, B), generator=gen)
        m = patch_mask(B, drop, gen)
        zc = enc(torch.cat([shift_imgs(b, d[0], d[1]) * m, m], 1))   # shifted + masked context
        zt = enc(clean_view(b))                                       # clean target (test-time input)
        loss_pred = F.mse_loss(pred(zc), zt) / (s ** 2).mean()        # keep loss scale comparable to isotropic case
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc / s) + sigreg(zt / s)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            return enc(clean_view(x)).numpy()
    return encode
