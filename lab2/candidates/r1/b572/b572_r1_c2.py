# IDEA: Drop the assumption that prediction and SIGReg must live in the 16-d output space. The 16-d embedding feeds a learned expander to 64-d; latent prediction and the Gaussian regulariser act there, so the 16-d code is not forced to be view-invariant and isotropic itself and can keep more class-relevant variation (projector effect).
# TAGS: architecture, objective, regularizer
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
    # Vectorised: per-sample shift by up to 1 pixel, then drop n_drop of 16 2x2 patches.
    B = x.shape[0]
    img = x.view(B, 1, 8, 8)
    if shift:
        p = F.pad(img, (1, 1, 1, 1))
        allv = torch.stack([p[:, 0, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)  # (9,B,8,8)
        idx = torch.randint(0, 9, (B,), generator=gen)
        img = allv[idx, torch.arange(B)].unsqueeze(1)
    if n_drop > 0:
        rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
        keep = (rank >= n_drop).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def _lr_at(frac, base=1e-3):
    # time-based schedule: short warmup then cosine decay to 5% of base
    if frac < 0.03: return base * frac / 0.03
    return base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))

def _finish(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode

PROJ_DIM = 64

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1); torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    proj = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, PROJ_DIM))
    pred = nn.Sequential(nn.Linear(PROJ_DIM, 128), nn.GELU(), nn.Linear(128, PROJ_DIM))
    params = list(enc.parameters()) + list(proj.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; lam_z = 0.01; t0 = time.time(); budget = time_budget_s * 0.85
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0: break
        for g in opt.param_groups: g['lr'] = _lr_at(frac)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        ha, hb = proj(za), proj(zb)
        loss_pred = F.mse_loss(pred(ha), hb) + F.mse_loss(pred(hb), ha)
        reg_h = (sigreg(ha, n_dirs=128) + sigreg(hb, n_dirs=128)) / 2
        reg_z = (sigreg(za) + sigreg(zb)) / 2      # light: only keeps the 16-d code scaled and full-rank
        loss = (1 - lam) * loss_pred + lam * reg_h + lam_z * reg_z
        opt.zero_grad(); loss.backward(); opt.step()
    return _finish(enc)
