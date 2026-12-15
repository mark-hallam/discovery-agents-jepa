# IDEA: Drop the assumption that all 16 dimensions are equal. Nested dropout (from ordered/progressive coding) truncates the predictor's input to a random prefix, so early dimensions must carry the most predictable content; the returned embedding is then scaled by a fixed decaying spectrum, giving the few-shot probe a PCA-like importance prior that isotropic SIGReg erases.
# TAGS: predictor, objective, architecture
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
    patches = img.unfold(2, 8, 1).unfold(3, 8, 1).reshape(B, 9, 64)   # 9 shifted copies
    idx = torch.randint(0, 9, (B,), generator=gen)
    return patches[torch.arange(B), idx]

def make_view(x, gen, n_drop=4, do_shift=True):
    # x: (B, 64). Per-sample shift, then drop n_drop of 16 2x2 patches (vectorised).
    B = x.shape[0]
    img = shift(x, gen) if do_shift else x
    if n_drop > 0:
        r = torch.rand(B, 16, generator=gen)
        keep = (r.argsort(1).argsort(1) >= n_drop).float()
        mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    else:
        mask = torch.ones(B, 64)
    return torch.cat([img * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=1e-3):
    # time-based warmup + cosine decay, so the whole budget is used whatever the machine speed
    lr = base * min(1.0, frac / 0.03) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    pred = nn.Sequential(nn.Linear(2 * EMB_DIM, 96), nn.GELU(), nn.Linear(96, EMB_DIM))   # input: truncated z + prefix mask
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); budget = time_budget_s * 0.82
    ar = torch.arange(EMB_DIM)
    def trunc_pred(z):
        k = torch.randint(1, EMB_DIM + 1, (z.shape[0], 1), generator=gen)
        m = (ar.unsqueeze(0) < k).float()                 # keep only the first k dims
        return pred(torch.cat([z * m, m], 1))
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(trunc_pred(za), zb) + F.mse_loss(trunc_pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    scale = (0.9 ** ar.float()).unsqueeze(0)              # fixed constants, not fitted to data
    def encode(Xnp):
        with torch.no_grad():
            return (enc(clean(torch.from_numpy(Xnp.astype(np.float32)))) * scale).numpy()
    return encode
