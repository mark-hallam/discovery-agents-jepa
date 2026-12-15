# IDEA: Drop the assumption that both views must be corrupted. The context is a heavily masked (6-8 of 16 patches), shifted view and the target is the embedding of the CLEAN shifted image, so the encoder is trained on exactly the unmasked inputs it is probed on and must infer whole-digit content from parts; time-based cosine schedule uses the full budget.
# TAGS: masking, views, objective, optimisation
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

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dy = torch.randint(0, 3, (B, 1, 1), generator=gen); dx = torch.randint(0, 3, (B, 1, 1), generator=gen)
    idx = (dy + _AR.view(1, 8, 1)) * 10 + (dx + _AR.view(1, 1, 8))
    return img.reshape(B, 100).gather(1, idx.reshape(B, 64))

def make_view(x, gen, n_drop=4, do_shift=True):
    # shifted image with n_drop of 16 2x2 patches zeroed; returns (B,128) = [image*mask, mask]
    B = x.shape[0]
    img = shift(x, gen) if do_shift else x
    if n_drop > 0:
        order = torch.rand(B, 16, generator=gen).argsort(1)
        keep = torch.ones(B, 16); keep.scatter_(1, order[:, :n_drop], 0.0)
        mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    else:
        mask = torch.ones(B, 64)
    return torch.cat([img * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean(x): return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=2e-3):
    # time-based warmup + cosine decay, so the whole budget is used whatever the machine speed
    lr = base * min(1.0, frac / 0.03) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); steps = 0; T = time_budget_s * 0.78
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        n_drop = int(torch.randint(6, 9, (1,), generator=gen))
        zc1 = enc(make_view(b, gen, n_drop)); zc2 = enc(make_view(b, gen, n_drop))
        zt = enc(make_view(b, gen, 0))                      # clean, independently shifted target
        loss_pred = F.mse_loss(pred(zc1), zt) + F.mse_loss(pred(zc2), zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + 0.5 * sigreg(zc1) + 0.5 * sigreg(zc2)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(clean(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
