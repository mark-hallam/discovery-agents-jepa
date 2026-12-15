# IDEA: Question the assumption that the prediction target must be another corrupted view: here an EMA target encoder embeds the CLEAN, unshifted image and three heavily masked/shifted context views all predict that one clean latent (low-variance targets, harder context), with time-based cosine LR instead of a 1500-step cap.
# TAGS: target-encoder, views, masking, optimisation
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

def make_view(x, gen, n_drop=4, shift=True):
    # x: (B, 64). Per-sample random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches (vectorised).
    B = x.shape[0]
    img = x.view(B, 8, 8)
    if shift:
        img = F.pad(img, (1, 1, 1, 1))
        d = torch.randint(0, 3, (B, 2), generator=gen)
        ry = d[:, 0:1] + _AR; rx = d[:, 1:2] + _AR
        img = img[torch.arange(B)[:, None, None], ry[:, :, None], rx[:, None, :]]
    if n_drop > 0:
        rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
        keep = (rank >= n_drop).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, base, prog, warm=0.05):
    lr = base * (prog / warm if prog < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (prog - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp).astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = Encoder(); tgt.load_state_dict(enc.state_dict())
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85
    B, K = 256, 3
    while True:
        prog = (time.time() - t0) / T
        if prog >= 1: break
        set_lr(opt, 1e-3, prog)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        with torch.no_grad():
            zt = tgt(clean_view(b))                       # clean latent target (EMA encoder)
        zc = enc(clean_view(b))                           # online clean pass: keeps encode-time input in-distribution
        drops = (4, 6, 8)                                 # progressively harder contexts
        loss_pred = F.mse_loss(pred(zc), zt) * 0.5; reg = sigreg(zc)
        for k in range(K):
            zk = enc(make_view(b, gen, n_drop=drops[k]))
            loss_pred = loss_pred + F.mse_loss(pred(zk), zt)
            reg = reg + sigreg(zk)
        loss = (1 - lam) * loss_pred / (K + 0.5) + lam * reg / (K + 1)
        opt.zero_grad(); loss.backward(); opt.step()
        m = 0.99 + 0.009 * min(1.0, prog)
        with torch.no_grad():
            for pt, po in zip(tgt.parameters(), enc.parameters()): pt.mul_(m).add_(po, alpha=1 - m)
    return make_encode(enc)
