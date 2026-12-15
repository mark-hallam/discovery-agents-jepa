# IDEA: Question the assumption that the encoder must be a deep nonlinear MLP: a linear JEPA between a corrupted view and the clean image is (regularised) canonical correlation analysis, a learned linear map that keeps view-shared, shift/mask-robust directions where PCA keeps mere variance. Encoder = learned linear path plus a small gated MLP residual (gate starts near 0), trained full-batch on all 1300 images with clean targets.
# TAGS: architecture, optimisation, objective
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

def all_shifts(x):
    # (9, B, 64): every shift by up to 1 pixel (zero padded); index 4 is the identity
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 0)

def shift(x, gen):
    B = x.shape[0]
    return all_shifts(x)[torch.randint(0, 9, (B,), generator=gen), torch.arange(B)]

def masked_view(x, gen, lo=3, hi=7):
    # random shift, then drop between lo and hi of 16 2x2 patches per sample; returns (B,128) = [masked image, mask]
    B = x.shape[0]
    n_drop = torch.randint(lo, hi + 1, (B,), generator=gen)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop[:, None]).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([shift(x, gen) * mask, mask], 1)

def full(x): return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, base, frac):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    # z = W v + g * MLP(v): linear (CCA-like) backbone, nonlinear correction only where it pays off
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(128, EMB_DIM)
        self.mlp = nn.Sequential(nn.Linear(128, 192), nn.GELU(), nn.Linear(192, 192), nn.GELU(), nn.Linear(192, EMB_DIM))
        self.gate = nn.Parameter(torch.tensor(0.1))
    def forward(self, v): return self.lin(v) + self.gate * self.mlp(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    params = [p for n, p in enc.named_parameters()] + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.8; K = 2
    N = len(Xt); B = min(N, 1300)
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, 3e-3, el / T)
        b = Xt if B == N else Xt[torch.randperm(N, generator=gen)[:B]]   # full batch: low-noise SIGReg / CCA statistics
        zt = enc(full(b))                                          # clean target = what the probe reads
        zc = enc(torch.cat([masked_view(b, gen) for _ in range(K)], 0))
        loss_pred = F.mse_loss(pred(zc), zt.repeat(K, 1))
        loss = (1 - lam) * loss_pred + lam * (256.0 / B) * (sigreg(zt) + 0.5 * sigreg(zc) * B / zc.shape[0])  # keep baseline's SIGReg scale
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(full(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
