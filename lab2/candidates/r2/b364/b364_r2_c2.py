# IDEA: Question the assumption that the encoder should be a deep MLP: PCA-16 (a linear map) beats every JEPA so far, which suggests the 100k-parameter MLP overfits 1,300 images. The encoder becomes a linear map of the (keep-rate rescaled) masked image plus a small, more strongly decayed nonlinear residual whose gate starts at 0.1, so JEPA first learns the most cross-view-predictable linear subspace (a learned CCA under a whitening constraint) and adds nonlinearity only where prediction pays for it. Otherwise identical to the best archive candidate (second-moment regulariser, complementary patch views, clean view tied in).
# TAGS: architecture, regularizer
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

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    win = img.unfold(2, 8, 1).unfold(3, 8, 1)            # (B,1,3,3,8,8)
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    return win[torch.arange(B), 0, dy, dx].reshape(B, 64)

def patch_keep(B, n_drop, gen):
    # (B,16) 0/1 keep map over 2x2 patches; n_drop is an int or a (B,) tensor of per-sample drop counts
    r = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (r >= n_drop.unsqueeze(1)).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def view(img, mask):
    return torch.cat([img * mask, mask], 1)

class Encoder(nn.Module):
    # z = W (x * 64/|mask|) + g * MLP([x, mask]); linear path carries the bulk, residual adds nonlinearity
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(64, EMB_DIM)
        self.res = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
        self.gate = nn.Parameter(torch.tensor(0.1))
    def forward(self, v):
        x, m = v[:, :64], v[:, 64:]
        xs = x * (64.0 / m.sum(1, keepdim=True).clamp(min=1.0))
        return self.lin(xs) + self.gate * self.res(v)

def set_lr(opt, frac, base=1e-3):
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))) + 1e-5
    for g in opt.param_groups: g["lr"] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode

def moment_reg(z):
    # second moments only: hinge on per-dim std + off-diagonal covariance penalty. No constraint on higher moments.
    z = z - z.mean(0)
    std = (z.var(0) + 1e-4).sqrt()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return F.relu(1 - std).pow(2).mean() + (std - 1).pow(2).mean() * 0.1 + off.pow(2).sum() / z.shape[1]

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW([{'params': list(enc.lin.parameters()) + [enc.gate] + list(pred.parameters()), 'weight_decay': 1e-4},
                             {'params': enc.res.parameters(), 'weight_decay': 5e-3}], lr=1e-3)
    Xt = torch.from_numpy(X); t0 = time.time(); T = time_budget_s * 0.85; B = 256
    ones = torch.ones(B, 64)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        img = shift(b, gen)                                  # same shift for both halves: they are parts of ONE image
        keep = patch_keep(B, 8, gen)                         # view A sees 8 patches, view B the other 8
        za = enc(view(img, up(keep))); zb = enc(view(img, up(1 - keep)))
        zf = enc(view(b, ones))                              # clean image, tied in so encode-time inputs are in-distribution
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za) + 0.5 * (F.mse_loss(pred(za), zf) + F.mse_loss(pred(zb), zf))
        reg = (moment_reg(za) + moment_reg(zb) + moment_reg(zf)) / 3
        loss = loss_pred + 2.0 * reg
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
