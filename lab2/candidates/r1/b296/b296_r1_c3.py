# IDEA: Question the assumption that the probed embedding must itself be the prediction/SIGReg space. Prediction and SIGReg now happen in a 64-d latent produced by an expander head; the probed 16-d code is a batch-normalised bottleneck feeding it, so it is not forced to be view-invariant or isotropic Gaussian and can keep class-cluster structure useful for a 10-shot probe.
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

_AR = torch.arange(8)

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    r = (dy[:, None] + _AR)[:, :, None]; c = (dx[:, None] + _AR)[:, None, :]
    return img[torch.arange(B)[:, None, None], r, c]          # (B, 8, 8)

def patch_mask(keep16):
    # keep16: (B,16) 0/1 over 2x2 patches -> (B,64) pixel mask
    B = keep16.shape[0]
    return keep16.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def rand_keep(B, n_drop, gen):
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    return (rank >= n_drop).float()

def pack(img, mask):
    B = img.shape[0]
    return torch.cat([img.reshape(B, 64) * mask, mask], 1)

def lr_at(frac, base=2e-3, warm=0.03):
    return base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (frac - warm) / (1 - warm))))

LAT = 64

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
        self.bn = nn.BatchNorm1d(EMB_DIM, affine=False)      # keeps the 16-d code unit-scale
        self.expand = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, LAT))
    def code(self, v): return self.bn(self.trunk(v))         # 16-d, what encode() returns
    def forward(self, v): return self.expand(self.code(v))   # 64-d latent used by the JEPA loss

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(LAT, 128), nn.GELU(), nn.Linear(128, LAT))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; t0 = time.time(); B = 256
    train_s = time_budget_s * 0.80
    while True:
        frac = (time.time() - t0) / train_s
        if frac >= 1: break
        for g in opt.param_groups: g['lr'] = lr_at(frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        va = pack(shift(b, gen), patch_mask(rand_keep(B, 4, gen)))
        vb = pack(shift(b, gen), patch_mask(rand_keep(B, 4, gen)))
        za, zb = enc(va), enc(vb)                     # separate passes: per-view BN statistics
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za, n_dirs=128) + sigreg(zb, n_dirs=128)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    # re-estimate BN running statistics on clean inputs (the test-time distribution), no gradients
    Xc = torch.cat([Xt, torch.ones_like(Xt)], 1)
    with torch.no_grad():
        enc.bn.reset_running_stats(); enc.bn.momentum = None; enc.train(); enc.code(Xc)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc.code(v).numpy()
    return encode
