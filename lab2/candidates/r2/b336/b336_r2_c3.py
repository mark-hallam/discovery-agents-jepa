# IDEA: Start from the invariance the ideal digit code must have: not just 1-pixel shifts but small rotations, scalings, shears and stroke-weight changes (writer variation). One view keeps the probe geometry, the other is randomly deformed (affine_grid + gamma) then masked, and the r1 winner's latent + OT-code prediction must bridge them, so the 16 dims spend capacity on digit identity, not writer style (which PCA keeps).
# TAGS: views, masking, objective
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

def deform(x, gen):
    # small random affine deformation (rotation, scale, shear, sub-pixel translation) and stroke-weight change
    B = x.shape[0]
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=gen)
    ang = u(-0.26, 0.26); sc = u(0.88, 1.12); sh = u(-0.18, 0.18)
    tx = u(-0.3, 0.3); ty = u(-0.3, 0.3)
    c, s = torch.cos(ang), torch.sin(ang)
    A = torch.stack([torch.stack([c / sc, -s / sc + sh, tx], 1),
                     torch.stack([s / sc, c / sc, ty], 1)], 1)          # (B,2,3)
    grid = F.affine_grid(A, (B, 1, 8, 8), align_corners=False)
    img = F.grid_sample(x.view(B, 1, 8, 8), grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    g = u(0.7, 1.4).view(B, 1, 1, 1)
    img = img.clamp(0, 1).pow(g)                                        # thinner / thicker strokes
    return img.reshape(B, 64)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    protos = nn.Linear(EMB_DIM, 40, bias=False)
    params = list(enc.parameters()) + list(pred.parameters()) + list(protos.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); t0 = time.time(); T = time_budget_s * 0.8
    tau = 0.1
    def logits(z):
        return F.normalize(z, dim=1) @ F.normalize(protos.weight, dim=1).t()
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        # one view keeps the original geometry (probe distribution), the other is deformed
        za = enc(mask_view(shift(b, gen), gen, 4, 4)); zb = enc(mask_view(deform(b, gen), gen, 2, 4))
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, zb) + F.mse_loss(pb, za)
        qa, qb = sinkhorn(logits(za).detach()), sinkhorn(logits(zb).detach())
        loss_code = -(qb * F.log_softmax(logits(pa) / tau, 1)).sum(1).mean() \
                    - (qa * F.log_softmax(logits(pb) / tau, 1)).sum(1).mean()
        w = min(1.0, frac / 0.1)
        loss = loss_pred + 0.5 * w * loss_code + 1.0 * (cov_reg(za) + cov_reg(zb))
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
