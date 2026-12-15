# IDEA: Separate the representation from the space where the JEPA loss lives (guillotine / projector-head trick): the 16-d encoder output h is what encode() returns, but prediction and the variance/decorrelation regularizer act on a 64-d expansion g(h). Loss-specific distortions (exact whitening, view-noise dims) land in the discarded head, so h keeps the shared, class-relevant structure. Views are complementary patch halves of one shifted image plus the clean image as target.
# TAGS: architecture, objective, regularizer, masking
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    win = img.unfold(2, 8, 1).unfold(3, 8, 1)            # (B,1,3,3,8,8)
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    return win[torch.arange(B), 0, dy, dx].reshape(B, 64)

def patch_keep(B, kmin, kmax, gen):
    # (B,16) 0/1 keep map over 2x2 patches, dropping kmin..kmax patches per sample
    r = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(kmin, kmax + 1, (B, 1), generator=gen)
    return (r >= k).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def view(img, mask):
    return torch.cat([img * mask, mask], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def moment_reg(z):
    # second moments only: unit std per dim + decorrelated dims; higher moments (cluster shape) left free
    z = z - z.mean(0)
    std = (z.var(0) + 1e-4).sqrt()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return F.relu(1 - std).pow(2).mean() + 0.1 * (std - 1).pow(2).mean() + off.pow(2).sum() / z.shape[1]

def set_lr(opt, frac, base=1e-3):
    lr = base * min(1.0, frac / 0.05 + 0.02) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.98 + 0.02)
    for g in opt.param_groups: g["lr"] = lr

def ema(tea, enc, m):
    with torch.no_grad():
        for pt, ps in zip(tea.parameters(), enc.parameters()): pt.mul_(m).add_(ps, alpha=1 - m)

class Encoder(nn.Module):
    def __init__(self, out=EMB_DIM):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, out))
    def forward(self, v): return self.net(v)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

PROJ = 64

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    head = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, PROJ))     # expander, discarded at encode time
    pred = nn.Sequential(nn.Linear(PROJ, 128), nn.GELU(), nn.Linear(128, PROJ))        # latent predictor in projector space
    params = list(enc.parameters()) + list(head.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); t0 = time.time(); T = time_budget_s * 0.85; B = 256
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac, 1.5e-3)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        img = shift(b, gen)                                  # both halves are parts of ONE shifted image
        keep = patch_keep(B, 8, 8, gen)
        ha, hb, hf = enc(view(img, up(keep))), enc(view(img, up(1 - keep))), enc(clean_view(b))
        ga, gb, gf = head(ha), head(hb), head(hf)
        pa, pb = pred(ga), pred(gb)
        loss_pred = F.mse_loss(pa, gb) + F.mse_loss(pb, ga) + F.mse_loss(pa, gf) + F.mse_loss(pb, gf)
        reg = (moment_reg(ga) + moment_reg(gb) + moment_reg(gf)) / 3
        hreg = (moment_reg(hf) + moment_reg(ha)) / 2          # light: keep all 16 rep dims alive
        loss = loss_pred + 2.0 * reg + 0.2 * hreg
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
