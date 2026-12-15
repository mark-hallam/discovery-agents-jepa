# IDEA: SIGReg assumes the right anti-collapse target is an isotropic Gaussian, but ten digit classes are a mixture, and Gaussianising fights cluster structure. Replace it with the coding-rate (log-det volume) term from lossy compression / MCR^2 on unit-sphere embeddings: it only demands that the batch spans all 16 directions, leaving the shape free to be clustered; prediction becomes a cosine loss.
# TAGS: regularizer, objective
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
    allsh = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 0)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return allsh[idx, torch.arange(B)]

def make_view(x, gen, n_drop=4):
    # shift, then drop n_drop of 16 2x2 patches (vectorised); returns (B,128) = [masked image, mask]
    B = x.shape[0]
    img = shift(x, gen)
    order = torch.rand(B, 16, generator=gen).argsort(1)
    keep = (order >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, base, prog):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))
    for g in opt.param_groups: g['lr'] = lr

def coding_rate(z, eps2=0.5):
    # R(Z) = 1/2 logdet(I + D/(N eps^2) Z^T Z), Z rows on the unit sphere, centred
    N, D = z.shape
    z = z - z.mean(0, keepdim=True)
    C = z.T @ z * (D / (N * eps2))
    return 0.5 * torch.logdet(torch.eye(D) + C)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); mu = 0.1; t0 = time.time(); T = time_budget_s * 0.8
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, 1e-3, el / T)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za = F.normalize(enc(make_view(b, gen)), dim=1); zb = F.normalize(enc(make_view(b, gen)), dim=1)
        pa = F.normalize(pred(za), dim=1); pb = F.normalize(pred(zb), dim=1)
        loss_pred = (2 - 2 * (pa * zb).sum(1)).mean() + (2 - 2 * (pb * za).sum(1)).mean()
        loss = loss_pred - mu * (coding_rate(za) + coding_rate(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return (F.normalize(enc(clean_view(x)), dim=1) * 4.0).numpy()
    return encode
