# IDEA: Equivariant, asymmetric JEPA: the context is a heavily masked shifted view, the target is the embedding of the FULL (unmasked) image under a different shift, and the predictor is told the relative shift. Drops the assumption that embeddings must be invariant to the view: position info can stay in the code because the predictor accounts for it, and the encoder is finally trained on the unmasked inputs it sees at encode() time (the baseline never sees an all-ones mask).
# TAGS: predictor, masking, views, objective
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

def make_view(x, gen, n_drop=4, shift=True):
    # x: (B, 64). Per-sample random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches (vectorised).
    # Returns (view (B,128), shift index (B,) in 0..8 where 4 = no shift).
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    if shift:
        s = torch.randint(0, 9, (B,), generator=gen)
    else:
        s = torch.full((B,), 4, dtype=torch.long)
    allv = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 1)  # (B,9,8,8)
    img = allv[torch.arange(B), s].unsqueeze(1)
    if n_drop > 0:
        rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
        keep = (rank >= n_drop).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1), s

class Encoder(nn.Module):
    def __init__(self, out=EMB_DIM):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, out))
    def forward(self, v): return self.net(v)

def set_lr(opt, base, frac):
    # time-based schedule: short warmup then cosine decay, driven by elapsed fraction of the budget
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    t0 = time.time(); budget = time_budget_s * 0.85
    enc = Encoder()
    # predictor input: context embedding + relative shift (dy, dx) each one-hot over {-2..2}
    pred = nn.Sequential(nn.Linear(EMB_DIM + 10, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0: break
        set_lr(opt, 1e-3, frac)
        b = Xt[torch.randint(0, N, (256,), generator=gen)]
        n_drop = int(torch.randint(5, 10, (1,), generator=gen))       # context hides 5-9 of 16 patches
        vc, sc = make_view(b, gen, n_drop=n_drop)                     # masked context
        vt, st = make_view(b, gen, n_drop=0)                          # full target, different shift
        zc, zt = enc(vc), enc(vt)
        ddy = (st // 3) - (sc // 3) + 2; ddx = (st % 3) - (sc % 3) + 2
        cond = torch.cat([F.one_hot(ddy, 5), F.one_hot(ddx, 5)], 1).float()
        loss_pred = F.mse_loss(pred(torch.cat([zc, cond], 1)), zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + sigreg(zt)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
