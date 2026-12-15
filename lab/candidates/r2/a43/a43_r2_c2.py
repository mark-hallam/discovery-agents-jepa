# IDEA: Taper the anti-collapse drill and watch for overtraining: SIGReg forces every 1-D projection toward a unimodal Gaussian, which fights digit cluster structure, so its weight decays on a cosine (0.10 -> 0.01) while an effective-rank monitor on a fixed clean batch raises it again whenever the embedding starts to shrink. Built on patient wall-clock training with per-sample views and an EMA encoder.
# TAGS: regularizer, optimisation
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

_R = torch.arange(8)

def shift_imgs(x, dx, dy):
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)).reshape(B, 100)
    idx = (dy[:, None, None] + _R[None, :, None]) * 10 + dx[:, None, None] + _R[None, None, :]
    return torch.gather(img, 1, idx.reshape(B, 64))

def make_view(x, gen, n_drop=4):
    # Vectorised: per-sample random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches per sample.
    B = x.shape[0]
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    img = shift_imgs(x, dx, dy)
    keep = (torch.rand(B, 16, generator=gen).argsort(1) >= n_drop).float()
    m = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * m, m], 1)

def eff_rank(z):
    s = torch.linalg.svdvals(z - z.mean(0)); p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); torch.set_num_threads(1); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    ema = Encoder(); ema.load_state_dict(enc.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    Xt = torch.from_numpy(X); boost = 1.0; r_best = 0.0
    pidx = torch.randperm(len(X), generator=gen)[:512]
    probe_v = torch.cat([Xt[pidx], torch.ones_like(Xt[pidx])], 1); steps = 0; budget = time_budget_s * 0.82
    base_lr = 1e-3; dt_step = 0.0
    while True:
        el = time.time() - t0
        if el + 2 * dt_step > budget: break
        frac = el / budget; ts = time.time()
        lr = base_lr * min(1.0, (steps + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac)))
        for g in opt.param_groups: g['lr'] = lr
        lam = boost * (0.01 + 0.09 * 0.5 * (1 + np.cos(np.pi * frac)))   # taper 0.10 -> 0.01
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        dt_step = max(0.9 * dt_step, time.time() - ts)
        d = min(0.995, (1 + steps) / (10 + steps))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), enc.parameters()): pe.mul_(d).add_(pm, alpha=1 - d)
        if steps % 50 == 0 and steps >= 200:
            # Overtraining watch: if effective rank of the clean embedding drops, push SIGReg back up.
            with torch.no_grad(): r = eff_rank(enc(probe_v))
            r_best = max(r_best, r)
            if r < 0.9 * r_best: boost = min(boost * 1.5, 8.0)
            else: boost = max(1.0, boost * 0.9)
    enc = ema; enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32)); B = x.shape[0]
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode
