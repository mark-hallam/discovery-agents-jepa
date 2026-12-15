# IDEA: Drop the assumption that the loss must live in the space that is probed. The 16-d embedding feeds an expander (16->128->64) and all latent prediction, prototype codes and the decorrelation constraint act on the 64-d expanded latents; the probe reads the 16-d layer before it, which is spared the last-layer invariance pressure that throws away class detail (the "guillotine" effect from large-scale SSL). A light variance/decorrelation term keeps the 16-d layer full rank.
# TAGS: architecture, objective, regularizer, predictor
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1) (kept from baseline; unused here)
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

def all_shifts(x):
    # (B,64) -> (B,9,64): the full orbit of shifts by up to 1 pixel
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    return img.unfold(1, 8, 1).unfold(2, 8, 1).reshape(B, 9, 64)

def shift(x, gen):
    B = x.shape[0]
    k = torch.randint(0, 9, (B,), generator=gen)
    return all_shifts(x)[torch.arange(B), k]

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

@torch.no_grad()
def sinkhorn(scores, eps=0.05, iters=3):
    Q = torch.exp((scores - scores.max()) / eps).t()
    Q = Q / Q.sum()
    K, B = Q.shape
    for _ in range(iters):
        Q = Q / (Q.sum(1, keepdim=True) + 1e-12) / K
        Q = Q / (Q.sum(0, keepdim=True) + 1e-12) / B
    return (Q * B).t()

def xent(q, lg, tau=0.1):
    return -(q * F.log_softmax(lg / tau, 1)).sum(1).mean()

HID = 64

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    proj = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, HID))     # expander
    pred = nn.Sequential(nn.Linear(HID, 128), nn.GELU(), nn.Linear(128, HID))
    protos = nn.Linear(HID, 40, bias=False)
    params = list(enc.parameters()) + list(proj.parameters()) + list(pred.parameters()) + list(protos.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); t0 = time.time(); T = time_budget_s * 0.8
    def logits(h):
        return F.normalize(h, dim=1) @ F.normalize(protos.weight, dim=1).t()
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za = enc(mask_view(shift(b, gen), gen, 4, 4)); zb = enc(mask_view(shift(b, gen), gen, 4, 4))
        ha, hb = proj(za), proj(zb)                               # expanded latents: the JEPA lives here
        pa, pb = pred(ha), pred(hb)
        loss_pred = F.mse_loss(pa, hb) + F.mse_loss(pb, ha)
        qa, qb = sinkhorn(logits(ha).detach()), sinkhorn(logits(hb).detach())
        loss_code = xent(qb, logits(pa)) + xent(qa, logits(pb))
        w = min(1.0, frac / 0.1)
        loss = loss_pred + 0.5 * w * loss_code + 1.0 * (cov_reg(ha) + cov_reg(hb)) + 0.5 * (cov_reg(za) + cov_reg(zb))
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()                     # 16-d, before the expander
    return encode
