# IDEA: Asymmetric JEPA with an EMA target encoder: a heavily masked (6/16 patches) shifted context view predicts the EMA encoder's embedding of the unmasked view, so the embedding must infer whole-digit content instead of just being mask-invariant. Also uses the full time budget (vectorised views, cosine LR) instead of stopping at 1500 steps.
# TAGS: target-encoder, masking, views, optimisation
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

def make_view(x, gen, n_drop=4):
    # Vectorised: per-sample random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches.
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    allsh = F.unfold(img, 8)                               # (B, 64, 9): the 9 possible shifts
    k = torch.randint(0, 9, (B,), generator=gen)
    img = allsh[torch.arange(B), :, k]                     # (B, 64)
    if n_drop > 0:
        rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
        keep = (rank >= n_drop).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def set_lr(opt, base, frac, warm=0.03):
    # linear warmup then cosine decay, driven by the fraction of the time budget used
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = Encoder(); tgt.load_state_dict(enc.state_dict())
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); steps = 0; T = time_budget_s * 0.85
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, 2e-3, frac)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        ca, cb = make_view(b, gen, 6), make_view(b, gen, 6)       # masked contexts
        with torch.no_grad():
            ta, tb = tgt(make_view(b, gen, 0)), tgt(make_view(b, gen, 0))   # unmasked targets (EMA)
        za, zb = enc(ca), enc(cb)
        loss_pred = F.mse_loss(pred(za), tb) + F.mse_loss(pred(zb), ta)
        # SIGReg on the online embeddings of the masked views and of a clean view (what encode() sees)
        zc = enc(make_view(b, gen, 0))
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + sigreg(zc)) / 3
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        m = 0.99 + 0.009 * min(frac, 1.0)
        with torch.no_grad():
            for pt, po in zip(tgt.parameters(), enc.parameters()): pt.mul_(m).add_(po, alpha=1 - m)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
