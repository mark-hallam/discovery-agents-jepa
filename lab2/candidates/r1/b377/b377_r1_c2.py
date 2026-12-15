# IDEA: Predict in a wider latent than the one we probe: a small conv encoder gives the 16-d embedding, a projector lifts it to 64-d, and prediction + SIGReg happen in that 64-d space (light SIGReg on the 16-d bottleneck keeps it well-scaled). The augmentation-invariance pressure lands on the projector, leaving more class information in the 16-d bottleneck; encode() averages the embedding over the 9 one-pixel shifts.
# TAGS: architecture, objective, predictor, other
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
    # per-sample random shift by up to 1 pixel (vectorised). x: (B,64) -> (B,8,8)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    rows = (dy[:, None] + _AR)[:, :, None]; cols = (dx[:, None] + _AR)[:, None, :]
    return img[torch.arange(B)[:, None, None], rows, cols]

def make_view(x, gen, n_drop=4):
    # shifted image with n_drop of 16 2x2 patches removed; returns (B,128) = [image*mask, mask]
    B = x.shape[0]
    img = shift(x, gen)
    if n_drop > 0:
        rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
        keep = (rank >= n_drop).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def set_lr(opt, base, frac, warm=0.03):
    # linear warmup then cosine decay, keyed to elapsed fraction of the time budget
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = max(lr, base * 0.01)

PROJ_DIM = 64

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(2, 24, 3, padding=1); self.c2 = nn.Conv2d(24, 48, 3, padding=1)
        self.fc1 = nn.Linear(48 * 4, 192); self.fc2 = nn.Linear(192, EMB_DIM)
    def forward(self, v):
        h = v.view(-1, 2, 8, 8)
        h = F.max_pool2d(F.gelu(self.c1(h)), 2)          # 4x4
        h = F.max_pool2d(F.gelu(self.c2(h)), 2)          # 2x2
        return self.fc2(F.gelu(self.fc1(h.flatten(1))))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    proj = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, PROJ_DIM))
    pred = nn.Sequential(nn.Linear(PROJ_DIM, 128), nn.GELU(), nn.Linear(128, PROJ_DIM))
    params = list(enc.parameters()) + list(proj.parameters()) + list(pred.parameters())
    base_lr = 2e-3
    opt = torch.optim.AdamW(params, lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; lam_b = 0.01; t0 = time.time(); B = 192
    limit = time_budget_s * 0.82
    while True:
        el = time.time() - t0
        if el >= limit: break
        set_lr(opt, base_lr, el / limit)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        v = torch.cat([make_view(b, gen, 4), make_view(b, gen, 4)], 0)
        z = enc(v); h = proj(z); p = pred(h)
        ha, hb = h[:B], h[B:]
        loss_pred = F.mse_loss(p[:B], hb) + F.mse_loss(p[B:], ha)
        loss = (1 - lam) * loss_pred + lam * (sigreg(ha, 128) + sigreg(hb, 128)) / 2 + lam_b * sigreg(z)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32)); M = x.shape[0]
            img = F.pad(x.view(M, 8, 8), (1, 1, 1, 1)); out = 0
            ones = torch.ones(M, 64)
            for dy in range(3):
                for dx in range(3):
                    s = img[:, dy:dy + 8, dx:dx + 8].reshape(M, 64)
                    out = out + enc(torch.cat([s, ones], 1))
            return (out / 9).numpy()
    return encode
