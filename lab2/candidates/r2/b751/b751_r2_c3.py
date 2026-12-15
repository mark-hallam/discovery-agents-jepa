# IDEA: Make prediction commute with partition. Each image's 16 patches are split into 3 disjoint random parts (same shift); each part is encoded alone, and the MEAN of the part latents must predict the clean whole-image latent (with a weaker single-part term). Latents are pushed to be additive evidence over image regions, so only features that every part can vote for (global shape) survive, while the clean target keeps train and probe inputs identical.
# TAGS: masking, views, predictor, objective
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16
N_PARTS = 3

def sigreg(z, n_dirs=32, n_t=17):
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

_R = torch.arange(8).view(8, 1).expand(8, 8).reshape(1, 64)
_C = torch.arange(8).view(1, 8).expand(8, 8).reshape(1, 64)

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def part_views(x, gen):
    # one per-sample shift, then a random partition of the 16 patches into N_PARTS disjoint parts
    B = x.shape[0]
    p = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)).reshape(B, 100)
    d = torch.randint(0, 3, (B, 2), generator=gen)
    img = p.gather(1, (d[:, :1] + _R) * 10 + d[:, 1:] + _C)
    grp = torch.rand(B, 16, generator=gen).argsort(1).argsort(1) % N_PARTS
    views = []
    for g in range(N_PARTS):
        m = up((grp == g).float())
        views.append(torch.cat([img * m, m], 1))
    return torch.cat(views)                            # (N_PARTS*B, 128), part-major

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=1e-3):
    lr = base * min(1.0, frac / 0.03 + 0.02) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))      # aggregate of parts -> whole
    pred1 = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))     # single part -> whole
    params = list(enc.parameters()) + list(pred.parameters()) + list(pred1.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; T = time_budget_s * 0.82; B = 192
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        z = enc(torch.cat([part_views(b, gen), clean_view(b)]))
        zp = z[:N_PARTS * B].view(N_PARTS, B, EMB_DIM); zc = z[N_PARTS * B:]
        loss_agg = F.mse_loss(pred(zp.mean(0)), zc)
        loss_one = F.mse_loss(pred1(zp), zc.unsqueeze(0).expand_as(zp))
        loss_pred = loss_agg + 0.3 * loss_one
        loss = (1 - lam) * loss_pred + lam * (0.6 * sigreg(zc) + 0.4 * sigreg(zp.mean(0)))
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
