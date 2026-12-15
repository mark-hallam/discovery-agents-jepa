# IDEA: Mean-shift JEPA (tool from nonparametric mode-seeking): the prediction target is ramped from the other view's embedding toward the stop-grad mean of its k nearest neighbours' embeddings in the batch, so latent prediction crosses images and pulls classes into modes. The "embeddings must be isotropic Gaussian" assumption is dropped: SIGReg is replaced by a second-moment-only (variance + covariance) regulariser that permits a clustered, multimodal latent, which is what a 10-label-per-class probe wants.
# TAGS: objective, regularizer, data-use, target-encoder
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

_AR = torch.arange(8)

def make_view(x, gen, n_drop=4):
    # Vectorised. Per-sample shift by up to 1 pixel, then drop n_drop (int or (B,1) tensor) of 16 2x2 patches.
    B = x.shape[0]
    pad = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    rows = (dy[:, None] + _AR)[:, :, None]; cols = (dx[:, None] + _AR)[:, None, :]
    img = pad[torch.arange(B)[:, None, None], rows, cols]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def varcov(z):
    # second moments only: unit variance per dim, decorrelated dims; says nothing about Gaussianity
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    c = (z.T @ z) / (z.shape[0] - 1)
    off = c - torch.diag(torch.diag(c))
    return F.relu(1 - std).mean() + (std - 1).pow(2).mean() * 0.1 + off.pow(2).sum() / z.shape[1]

def ms_target(z, k):
    # mean of the k nearest neighbours (self included) of each row, within the batch
    d = torch.cdist(z, z)
    idx = d.topk(k, largest=False).indices
    return z[idx].mean(1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 384), nn.GELU(), nn.Linear(384, 384), nn.GELU(), nn.Linear(384, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); t0 = time.time(); T = time_budget_s * 0.82; B = 384; K = 6
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 2e-3, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        z = enc(torch.cat([make_view(b, gen, 4), make_view(b, gen, 4)], 0)); za, zb = z[:B], z[B:]
        # ramp: plain cross-view target first, mean-shifted (neighbour-averaged) target later
        a = 0.6 * min(1.0, max(0.0, (frac - 0.2) / 0.3))
        with torch.no_grad():
            if a > 0:
                ta = (1 - a) * za + a * ms_target(za, K); tb = (1 - a) * zb + a * ms_target(zb, K)
            else:
                ta, tb = za, zb
        ta, tb = ta.detach(), tb.detach()
        loss_pred = F.mse_loss(pred(za), tb) + F.mse_loss(pred(zb), ta)
        loss = loss_pred + 1.0 * (varcov(za) + varcov(zb))
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode
