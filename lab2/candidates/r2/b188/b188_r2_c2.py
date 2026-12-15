# IDEA: Self-distilled centroid targets: masked context views predict the EMA teacher's MEAN embedding over three clean views (unshifted + two shifts), a lower-variance target than one view; the returned encoder is the weight-averaged EMA teacher and encode() averages its embedding over the centred image and its four 1-pixel shifts. Averaging in weights, targets and test views should cut the seed/sample noise that hurts a 10-label probe.
# TAGS: target-encoder, objective, optimisation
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

def shift(x, gen, dy=None, dx=None):
    # per-sample integer shift by up to 1 pixel (vectorised); returns (B, 64)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    if dy is None:
        dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    ar = torch.arange(8)
    rows = (dy[:, None] + ar)[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + ar)[:, None, :].expand(B, 8, 8)
    return img[torch.arange(B)[:, None, None], rows, cols].reshape(B, 64)

def patch_keep(B, n_drop, gen):
    # drop n_drop[b] of 16 2x2 patches per sample; returns (B, 16) keep flags
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    return (rank >= n_drop[:, None]).float()

def up(keep16):
    B = keep16.shape[0]
    return keep16.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)

class Encoder(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean(img): return torch.cat([img, torch.ones_like(img)], 1)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

import copy

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    tea = copy.deepcopy(enc)
    for p in tea.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); B = 256; lim = time_budget_s * 0.82
    while True:
        el = time.time() - t0
        if el >= lim: break
        frac = el / lim
        set_lr(opt, 2e-3, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        bb = torch.cat([b, b])
        m = up(patch_keep(2 * B, torch.randint(4, 11, (2 * B,), generator=gen), gen))
        ctx = torch.cat([shift(bb, gen) * m, m], 1)
        cl = clean(torch.cat([b, shift(b, gen), shift(b, gen)]))       # three clean views
        z = enc(torch.cat([ctx, cl])); zc, zs = z[:2 * B], z[2 * B:]
        with torch.no_grad():
            zt = tea(cl).view(3, B, EMB_DIM).mean(0)
            # early on the teacher is uninformative: blend in the student's own (detached) centroid
            a = min(1.0, frac / 0.15)
            zt = a * zt + (1 - a) * zs.detach().view(3, B, EMB_DIM).mean(0)
        loss_pred = F.mse_loss(pred(zc), torch.cat([zt, zt]))
        # the student's clean embeddings follow the teacher centroid directly (no predictor): ties student and
        # teacher spaces together while SIGReg on the student prevents collapse
        loss_cons = F.mse_loss(zs, zt.repeat(3, 1))
        loss_reg = (sigreg(zs[:B]) + sigreg(zs[B:2 * B]) + 0.5 * sigreg(zc[:B]) + 0.5 * sigreg(zc[B:])) / 3
        loss = (1 - lam) * (loss_pred + 0.5 * loss_cons) + lam * loss_reg
        opt.zero_grad(); loss.backward(); opt.step()
        tau = 0.9 + 0.095 * min(1.0, frac / 0.3)
        with torch.no_grad():
            for pt, ps in zip(tea.parameters(), enc.parameters()): pt.mul_(tau).add_(ps, alpha=1 - tau)
    tea.eval()
    one = torch.ones(1, dtype=torch.long)
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32)); n = x.shape[0]
            z = 0.5 * tea(clean(x))
            for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2)):
                z = z + 0.125 * tea(clean(shift(x, None, (one * dy).expand(n), (one * dx).expand(n))))
            return z.numpy()
    return encode
