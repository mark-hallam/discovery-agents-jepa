# IDEA: I-JEPA-style asymmetric target: a masked/shifted context view, plus its mask, predicts the EMA target encoder's embedding of the clean full image (the input seen at probe time), with SIGReg on the online encoder's clean-image embeddings. The training target then matches the evaluation input, and the EMA target gives a stable signal instead of chasing a co-moving masked view.
# TAGS: target-encoder, objective, predictor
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

def shift_imgs(x, dx, dy):
    # x: (B,64); per-sample shift via padding + gather. dx,dy: (B,) ints in {0,1,2}
    B = x.shape[0]
    p = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    r = (dy[:, None, None] + _AR[None, :, None]).expand(B, 8, 8)
    c = (dx[:, None, None] + _AR[None, None, :]).expand(B, 8, 8)
    b = torch.arange(B)[:, None, None].expand(B, 8, 8)
    return p[b, r, c].reshape(B, 64)

def make_view(x, gen, n_drop=4):
    # Vectorized, per-sample: random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches.
    B = x.shape[0]
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    img = shift_imgs(x, dx, dy)
    keep = torch.ones(B, 16)
    if n_drop > 0:
        idx = torch.rand(B, 16, generator=gen).argsort(1)[:, :n_drop]
        keep.scatter_(1, idx, 0.0)
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = Encoder(); tgt.load_state_dict(enc.state_dict())
    for p in tgt.parameters(): p.requires_grad_(False)
    # predictor sees context embedding and which patches were dropped
    pred = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    lr0 = 1e-3
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=lr0, weight_decay=1e-4)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)); lam = 0.05
    t0 = time.time(); budget = time_budget_s * 0.8; steps = 0
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0: break
        for g in opt.param_groups: g['lr'] = lr0 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac))) * min(1.0, (steps + 1) / 50)
        tau = 0.99 + 0.009 * frac
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        v = make_view(b, gen, n_drop=6)
        pm = v[:, 64:].view(-1, 8, 8)[:, ::2, ::2].reshape(-1, 16)  # patch keep-mask (16)
        zc = enc(v)
        zclean = enc(clean_view(b))
        with torch.no_grad(): zt = tgt(clean_view(b))
        p = pred(torch.cat([zc, pm], 1))
        loss_pred = F.mse_loss(p, zt) + 0.5 * F.mse_loss(zc, zclean.detach())
        loss = (1 - lam) * loss_pred + lam * (sigreg(zclean) + sigreg(zc)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        with torch.no_grad():
            for pt, po in zip(tgt.parameters(), enc.parameters()): pt.mul_(tau).add_(po, alpha=1 - tau)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            return enc(clean_view(x)).numpy()
    return encode
