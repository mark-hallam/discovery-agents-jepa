# IDEA: Borrow entropic optimal transport (Sinkhorn) to give the JEPA target a discrete, balanced latent: besides regressing the EMA-teacher latent of the clean image, a masked/shifted view must predict the teacher's equipartitioned soft assignment over 30 learned prototypes. Balanced transport forbids one-cluster collapse and pulls the embedding toward a few well-separated, roughly equal-mass modes, the geometry a 10-shot linear probe needs; a second-moment regularizer replaces SIGReg so those modes are allowed.
# TAGS: objective, target-encoder, regularizer, other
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

K, TAU_S, TAU_T, EPS = 30, 0.1, 0.05, 0.05

@torch.no_grad()
def sinkhorn(scores, n_iter=3):
    # equipartition the batch over K prototypes (Sinkhorn-Knopp, as in SwAV)
    Q = torch.exp((scores - scores.max()) / EPS).T          # (K, B)
    Q = Q / Q.sum()
    Kp, Bn = Q.shape
    for _ in range(n_iter):
        Q = Q / Q.sum(1, keepdim=True) / Kp
        Q = Q / Q.sum(0, keepdim=True) / Bn
    return (Q * Bn).T                                        # (B, K), rows sum to 1

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tea = Encoder(); tea.load_state_dict(enc.state_dict())
    for p in tea.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    protos = nn.Parameter(F.normalize(torch.randn(K, EMB_DIM), dim=1))
    opt = torch.optim.AdamW([{"params": list(enc.parameters()) + list(pred.parameters()), "weight_decay": 1e-4},
                             {"params": [protos], "weight_decay": 0.0}], lr=1e-3)
    Xt = torch.from_numpy(X); t0 = time.time(); T = time_budget_s * 0.85; B = 256
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac, 1.5e-3)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        va = view(shift(b, gen), up(patch_keep(B, 0, 8, gen)))
        vb = view(shift(b, gen), up(patch_keep(B, 0, 8, gen)))
        za, zb, zf = enc(va), enc(vb), enc(clean_view(b))
        with torch.no_grad(): zt = tea(clean_view(b))
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, zt) + F.mse_loss(pb, zt)
        reg = (moment_reg(za) + moment_reg(zb) + moment_reg(zf)) / 3
        C = F.normalize(protos, dim=1)
        q = sinkhorn(F.normalize(zt, dim=1) @ C.T)                       # teacher's balanced code (target latent)
        ce = 0.0
        for p in (pa, pb):
            logp = F.log_softmax(F.normalize(p, dim=1) @ C.T / TAU_S, dim=1)
            ce = ce + -(q * logp).sum(1).mean() / 2
        w = 0.5 * min(1.0, max(0.0, (frac - 0.1) / 0.2))                  # ramp in once the teacher is meaningful
        loss = loss_pred + 2.0 * reg + w * ce
        opt.zero_grad(); loss.backward(); opt.step()
        ema(tea, enc, 0.99 + 0.009 * frac)
    return make_encode(enc)
