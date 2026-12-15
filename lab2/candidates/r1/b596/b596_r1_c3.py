# IDEA: Assumption questioned: that embeddings should be Gaussian. SIGReg penalises any non-Gaussian projection, which includes the multi-modal cluster structure a 10-shot probe needs. Replace it with a second-moment-only constraint (per-dimension std hinge plus decorrelation), which blocks collapse but leaves higher moments free so prediction can carve clusters; mask count varies 0-8 so clean inputs are in distribution.
# TAGS: regularizer, objective, masking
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

def moment_reg(z):
    # anti-collapse using only first and second moments: no pressure toward Gaussian shape
    z = z - z.mean(0, keepdim=True)
    std = torch.sqrt(z.var(0) + 1e-4)
    var_loss = F.relu(1.0 - std).pow(2).mean() + 0.1 * F.relu(std - 1.5).pow(2).mean()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return var_loss + off.pow(2).sum() / z.shape[1]

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    enc, pred, opt = _setup(seed)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.5
    t0 = time.time(); T = time_budget_s * 0.8
    while True:
        el = time.time() - t0
        if el >= T: break
        _set_lr(opt, el / T)
        b = Xt[torch.randint(0, len(Xt), (384,))]
        za, zb = enc(make_view(b, lo=0, hi=8)), enc(make_view(b, lo=0, hi=8))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (moment_reg(za) + moment_reg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return _finish(enc)
