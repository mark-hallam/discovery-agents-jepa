# IDEA: Patient optimisation: drop the 1500-step cap and use ~80% of the time budget, vectorised per-sample views for more steps, warmup + cosine LR decay over wall-clock, and a Polyak/EMA average of the encoder used at encode time, so the embedding settles instead of being cut off mid-learning.
# TAGS: optimisation, views
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
    D = z.shape[1]
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A                                     # (N, n_dirs)
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t                      # (N, n_dirs, n_t)
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

def make_view(x, gen):
    # x: (B, 64). Per-sample random shift by up to 1 pixel, then drop 4 of 16 2x2 patches (vectorised).
    B = x.shape[0]
    pad = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    sh = torch.randint(0, 3, (B, 2), generator=gen)
    img = torch.zeros(B, 1, 8, 8)
    for dy in range(3):
        for dx in range(3):
            sel = (sh[:, 0] == dy) & (sh[:, 1] == dx)
            if sel.any(): img[sel] = pad[sel, :, dy:dy + 8, dx:dx + 8]
    keep = (torch.rand(B, 16, generator=gen).argsort(1) >= 4).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    ema = Encoder(); ema.load_state_dict(enc.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); steps = 0; budget = time_budget_s * 0.8
    base_lr = 1e-3; dt_step = 0.0
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1 or time.time() - t0 + 2 * dt_step > budget: break
        ts = time.time()
        lr = base_lr * min(1.0, (steps + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac)))
        for g in opt.param_groups: g['lr'] = lr
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        dt_step = max(0.9 * dt_step, time.time() - ts)
        d = min(0.995, (1 + steps) / (10 + steps))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), enc.parameters()): pe.mul_(d).add_(pm, alpha=1 - d)
    enc = ema; enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
