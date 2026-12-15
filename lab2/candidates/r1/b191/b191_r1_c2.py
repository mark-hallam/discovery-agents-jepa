# IDEA: Drops the assumption that both views must be equally corrupted: the target is the embedding of the clean, unshifted image (exactly what encode() sees at test time) and three contexts with variable heavy masking (3-9 of 16 patches) each predict it; SIGReg is applied on the clean embeddings too.
# TAGS: views, masking, objective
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
    # Vectorised: per-sample shift by up to 1 pixel, then drop n_drop of 16 2x2 patches per sample.
    B = x.shape[0]
    img = x.view(B, 1, 8, 8)
    if shift:
        p = F.pad(img, (1, 1, 1, 1))
        allv = torch.stack([p[:, :, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)
        idx = torch.randint(0, 9, (B,), generator=gen)
        img = allv[idx, torch.arange(B)]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if isinstance(n_drop, torch.Tensor): keep = (rank >= n_drop.view(B, 1)).float()
    else: keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g["lr"] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); steps = 0
    budget = time_budget_s * 0.85; B = 192; V = 3
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, N, (B,), generator=gen)]
        ctx = []
        for _ in range(V):
            nd = torch.randint(3, 10, (B,), generator=gen)
            ctx.append(make_view(b, gen, n_drop=nd))
        z = enc(torch.cat([clean_view(b)] + ctx, 0))
        zt, zc = z[:B], z[B:]
        # target keeps its gradient (LeJEPA style, no stop-grad); SIGReg prevents collapse
        loss_pred = F.mse_loss(pred(zc), zt.repeat(V, 1))
        loss_reg = 0.5 * sigreg(zt) + 0.5 * sum(sigreg(zc[k * B:(k + 1) * B]) for k in range(V)) / V
        loss = (1 - lam) * loss_pred + lam * loss_reg
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
