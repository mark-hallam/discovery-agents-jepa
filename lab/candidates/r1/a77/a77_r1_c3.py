# IDEA: LeJEPA's multi-view centroid objective: 4 views per image (2 lightly masked "global", 2 heavily masked "local"); every view's predicted embedding must match the stop-grad mean embedding of the global views, giving a lower-variance target than one other view. At encode time, embeddings are averaged over the 9 one-pixel shifts of the clean image (test-time averaging with the learned encoder).
# TAGS: views, objective, data-use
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

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    lr0 = 1e-3
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=lr0, weight_decay=1e-4)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)); lam = 0.05
    t0 = time.time(); budget = time_budget_s * 0.8; steps = 0
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0: break
        for g in opt.param_groups: g['lr'] = lr0 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac))) * min(1.0, (steps + 1) / 50)
        b = Xt[torch.randint(0, len(Xt), (192,), generator=gen)]
        views = [make_view(b, gen, 2), make_view(b, gen, 2), make_view(b, gen, 8), make_view(b, gen, 8)]
        B = b.shape[0]
        z = enc(torch.cat(views, 0)).view(4, B, EMB_DIM)
        centre = z[:2].mean(0).detach()
        p = pred(z.reshape(4 * B, EMB_DIM)).view(4, B, EMB_DIM)
        loss_pred = ((p - centre.unsqueeze(0)) ** 2).mean()
        loss = (1 - lam) * loss_pred + lam * sum(sigreg(z[i]) for i in range(4)) / 4
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32)); M = x.shape[0]
            ones = torch.ones_like(x); acc = 0
            for dx in range(3):
                for dy in range(3):
                    xs = shift_imgs(x, torch.full((M,), dx), torch.full((M,), dy))
                    acc = acc + enc(torch.cat([xs, ones], 1))
            return (acc / 9).numpy()
    return encode
