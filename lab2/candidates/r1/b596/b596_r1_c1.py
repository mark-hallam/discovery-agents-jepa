# IDEA: The baseline never sees an unmasked image in training yet is probed on unmasked ones. Make the prediction target the embedding of the clean, unshifted image (the exact input used at probe time) and predict it from several heavily masked views (4-10 of 16 patches dropped), so the clean-input embedding is what gets selected for.
# TAGS: views, masking, objective, data-use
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

def make_view(x, lo=4, hi=4):
    # x: (B, 64). Per-sample random shift by up to 1 pixel, then drop between lo and hi of the 16 2x2 patches.
    B = x.shape[0]
    p = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    allv = torch.stack([p[:, :, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)  # (9,B,1,8,8)
    img = allv[torch.randint(0, 9, (B,)), torch.arange(B)]
    rank = torch.rand(B, 16).argsort(1).argsort(1)
    ndrop = torch.randint(lo, hi + 1, (B, 1))
    keep = (rank >= ndrop).float()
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

def _setup(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    return enc, pred, opt

def _set_lr(opt, frac, base=1e-3):
    # time-based cosine decay, so the schedule fits whatever the budget allows
    lr = base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def _finish(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp).astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    enc, pred, opt = _setup(seed)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; K = 3
    t0 = time.time(); T = time_budget_s * 0.8
    while True:
        el = time.time() - t0
        if el >= T: break
        _set_lr(opt, el / T)
        b = Xt[torch.randint(0, len(Xt), (256,))]
        zt = enc(clean_view(b))                                   # target: latent of the whole, clean image
        zc = enc(make_view(b.repeat(K, 1), lo=4, hi=10))          # contexts: K masked, shifted parts
        loss_pred = F.mse_loss(pred(zc), zt.repeat(K, 1))
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + sigreg(zc[:256])) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return _finish(enc)
