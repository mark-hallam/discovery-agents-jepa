# IDEA: Drop the assumption that embeddings should match an isotropic Gaussian. SIGReg penalises every multimodal 1-D projection, i.e. exactly the digit clusters a 10-shot linear probe needs. Here clean-image targets are predicted from masked/shifted contexts, SIGReg only shapes the first third of training, then hands over to a variance-floor + decorrelation regulariser that still blocks collapse but lets the embedding cluster.
# TAGS: regularizer, objective, views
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

def shift_all(img):
    # img (B,1,8,8) -> (9,B,1,8,8): every shift by up to 1 pixel (zero padded)
    p = F.pad(img, (1, 1, 1, 1))
    return torch.stack([p[:, :, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)

def patch_mask(B, gen, n_drop):
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    nd = n_drop.view(B, 1) if isinstance(n_drop, torch.Tensor) else n_drop
    keep = (rank >= nd).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)

def make_view(x, gen, n_drop=4):
    # per-sample shift by up to 1 pixel, then drop n_drop of 16 2x2 patches per sample
    B = x.shape[0]
    allv = shift_all(x.view(B, 1, 8, 8))
    img = allv[torch.randint(0, 9, (B,), generator=gen), torch.arange(B)]
    mask = patch_mask(B, gen, n_drop)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=1e-3, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g["lr"] = lr

def vc_reg(z):
    # variance floor (std >= 1 per dim) + off-diagonal covariance penalty; allows non-Gaussian, clustered marginals
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return 25.0 * var_loss + (off ** 2).sum() / z.shape[1]

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); lam = 0.05; t0 = time.time()
    budget = time_budget_s * 0.8
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0: break
        set_lr(opt, frac)
        w = min(1.0, max(0.0, (frac - 0.25) / 0.2))   # 0 -> SIGReg only, 1 -> VC only (plus tiny SIGReg)
        b = Xt[torch.randint(0, N, (256,), generator=gen)]
        zc = enc(clean_view(b))
        za, zb = enc(make_view(b, gen, 6)), enc(make_view(b, gen, 6))
        loss_pred = F.mse_loss(pred(za), zc) + F.mse_loss(pred(zb), zc)
        sig = (sigreg(zc) + 0.5 * (sigreg(za) + sigreg(zb))) / 2
        vc = vc_reg(zc) + 0.5 * (vc_reg(za) + vc_reg(zb))
        loss = (1 - lam) * loss_pred + lam * ((1 - w) + 0.1 * w) * sig + w * 0.15 * vc
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
