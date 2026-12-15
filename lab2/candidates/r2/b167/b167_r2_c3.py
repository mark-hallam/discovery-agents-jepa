# IDEA: Drop the assumption that the predictor is a parametric function of one image. The target latent of a clean image must be predicted from a masked view by kernel regression (Nadaraya-Watson) over the clean latents of OTHER images in the batch, i.e. the loss runs a few-shot learner inside training. This selects for a latent geometry in which a handful of other examples suffice to stand in for an image - exactly what a 10-label probe exploits.
# TAGS: predictor, objective, regularizer, masking
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    win = img.unfold(1, 8, 1).unfold(2, 8, 1)          # (B,3,3,8,8)
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    return win[torch.arange(B), dy, dx].reshape(B, 64)

def mask_view(img, gen, lo, hi):
    # drop between lo and hi (inclusive) of the 16 2x2 patches, per sample; append mask channel
    B = img.shape[0]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def clean_view(img):
    return torch.cat([img, torch.ones_like(img)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    lr = base * max(0.05, 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

def cov_reg(z):
    # second-moment-only anti-collapse: unit variance, decorrelated (no Gaussianity demanded)
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean() + 0.1 * (std - 1.0).pow(2).mean()
    c = (z.t() @ z) / (z.shape[0] - 1)
    off = c - torch.diag(torch.diag(c))
    return var_loss + off.pow(2).sum() / z.shape[1]

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    log_tau = nn.Parameter(torch.tensor(math.log(2.0)))     # kernel bandwidth, learned
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()) + [log_tau], lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); t0 = time.time(); T = time_budget_s * 0.8; B = 256
    eye = torch.eye(B, dtype=torch.bool)
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T
        set_lr(opt, frac)
        b = Xt[torch.randperm(N, generator=gen)[:B]]        # distinct images: the support never contains the query
        vc = mask_view(shift(b, gen), gen, 2, 8)            # masked query view
        vt = clean_view(shift(b, gen))                      # clean target view
        vs = clean_view(shift(b, gen))                      # clean support view (keys and values)
        z = enc(torch.cat([vc, vt, vs], 0)); zc, zt, zs = z[:B], z[B:2 * B], z[2 * B:]
        q = pred(zc)                                        # parametric step: masked -> clean latent
        loss_self = F.mse_loss(q, zt)
        # non-parametric step: predict own target from other images' clean latents
        d2 = torch.cdist(q, zs).pow(2)
        tau = log_tau.exp().clamp(0.2, 20.0)
        w = F.softmax((-d2 / tau).masked_fill(eye, float('-inf')), 1)
        loss_kin = F.mse_loss(w @ zs, zt)
        a = 0.5 * min(1.0, frac / 0.15)                     # ramp in once the latent has some structure
        loss = (1 - a) * loss_self + a * loss_kin + 1.0 * (cov_reg(zc) + cov_reg(zt) + cov_reg(zs)) * (2.0 / 3.0)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
