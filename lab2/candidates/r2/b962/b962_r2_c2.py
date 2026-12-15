# IDEA: Fisher-ratio law: after the probe's standardisation, accuracy is set by the share of unit variance that is between-cluster (tr Sb / tr St). With covariance pinned to I (2nd-moment reg), the JEPA target is Rao-Blackwellised over latent clusters: each view's predictor must hit the other view's latent AND its balanced (Sinkhorn) cluster-conditional mean, and the encoder pays tr(Sw) directly; K=20 because rank(Sb)<=K-1 must cover 16 dims while staying as coarse as possible.
# TAGS: objective, regularizer, predictor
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

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def cov_reg(z):
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean() + 0.1 * (std - 1.0).pow(2).mean()
    c = (z.t() @ z) / (z.shape[0] - 1)
    off = c - torch.diag(torch.diag(c))
    return var_loss + off.pow(2).sum() / z.shape[1]

@torch.no_grad()
def sinkhorn(scores, eps=0.05, iters=3):
    Q = torch.exp((scores - scores.max()) / eps).t()        # (K,B)
    Q = Q / Q.sum()
    K, B = Q.shape
    for _ in range(iters):
        Q = Q / (Q.sum(1, keepdim=True) + 1e-12) / K
        Q = Q / (Q.sum(0, keepdim=True) + 1e-12) / B
    return (Q * B).t()

K_CLUST = 20   # smallest K with K-1 >= EMB_DIM (+ margin): coarse pooling that can still span all 16 dims

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); t0 = time.time(); T = time_budget_s * 0.8
    C = None   # cluster centres in latent space (EMA of balanced soft means; not gradient-trained)

    @torch.no_grad()
    def cond_mean(z):
        # balanced soft assignment of z to centres, update centres, return cluster-conditional means
        nonlocal C
        zd = z.detach()
        d = torch.cdist(zd, C).pow(2)
        q = sinkhorn(-d / (d.mean() + 1e-8), eps=0.05, iters=3)       # (B,K), rows sum ~1
        mu = (q.t() @ zd) / (q.sum(0).unsqueeze(1) + 1e-8)
        C = 0.9 * C + 0.1 * mu
        return q @ C

    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za = enc(mask_view(shift(b, gen), gen, 4, 4)); zb = enc(mask_view(shift(b, gen), gen, 4, 4))
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, zb) + F.mse_loss(pb, za)
        loss = loss_pred + 1.0 * (cov_reg(za) + cov_reg(zb))
        if frac >= 0.1:
            if C is None:
                C = zb.detach()[torch.randperm(zb.shape[0], generator=gen)[:K_CLUST]].clone()
            ma, mb = cond_mean(za), cond_mean(zb)
            w = min(1.0, (frac - 0.1) / 0.1)
            # cross-view prediction of the cluster-conditional mean (Rao-Blackwellised latent target)
            loss_rb = F.mse_loss(pa, mb) + F.mse_loss(pb, ma)
            # within-cluster scatter tr(Sw) of the encoder under Cov=I
            loss_sw = F.mse_loss(za, ma) + F.mse_loss(zb, mb)
            loss = loss + w * (0.5 * loss_rb + 0.25 * loss_sw)
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
