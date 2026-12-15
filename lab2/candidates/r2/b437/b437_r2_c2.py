# IDEA: Borrow optimal transport: besides MSE latent prediction (masked view -> clean latent) + SIGReg, the masked view must predict the Sinkhorn-balanced assignment of the clean latent over K=30 learned prototypes on the 16-d sphere. Equipartition matches the known prior (10 balanced digit classes, 3 styles each), so it rewards a clustered embedding without labels, which SIGReg's unimodal pull alone never does.
# TAGS: objective, predictor, regularizer
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16
K_PROTO = 30      # 10 balanced classes x ~3 writing styles: every class splits evenly under equipartition
TAU = 0.1         # student softmax temperature
EPS = 0.05        # Sinkhorn entropic temperature (sharper than TAU so targets are confident)

def sigreg(z, n_dirs=32, n_t=17):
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

@torch.no_grad()
def sinkhorn(scores, eps=EPS, iters=3):
    # balanced assignment: rows sum to 1/B, columns to 1/K (Cuturi 2013 / SwAV)
    Q = torch.exp((scores - scores.max()) / eps).T          # (K, B)
    Q /= Q.sum(); Kp, B = Q.shape
    for _ in range(iters):
        Q /= Q.sum(1, keepdim=True); Q /= Kp
        Q /= Q.sum(0, keepdim=True); Q /= B
    return (Q * B).T                                         # (B, K), rows sum to 1

_AR = torch.arange(8)

def make_view(x, gen, n_drop=4):
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    rows = (dy[:, None] + _AR)[:, :, None]; cols = (dx[:, None] + _AR)[:, None, :]
    img = img[torch.arange(B)[:, None, None], rows, cols]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if isinstance(n_drop, tuple):
        nd = torch.randint(n_drop[0], n_drop[1] + 1, (B, 1), generator=gen)
    else:
        nd = n_drop
    keep = (rank >= nd).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    lr = base * min(1.0, frac / 0.03 + 0.02) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    protos = nn.Parameter(F.normalize(torch.randn(K_PROTO, EMB_DIM), dim=1))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()) + [protos], lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; beta = 0.05; T = time_budget_s * 0.85; B = 256
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, N, (B,), generator=gen)]
        z = enc(torch.cat([make_view(b, gen, n_drop=(4, 8)), make_view(b, gen, n_drop=(4, 8)), clean_view(b)]))
        za, zb, zt = z[:B], z[B:2 * B], z[2 * B:]
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, zt) + 0.5 * (F.mse_loss(pa, zb) + F.mse_loss(pb, za))
        P = F.normalize(protos, dim=1)
        q = sinkhorn(F.normalize(zt.detach(), dim=1) @ P.T)                   # balanced target codes
        ce = 0.0
        for pv in (pa, pb):
            ce = ce - (q * F.log_softmax(F.normalize(pv, dim=1) @ P.T / TAU, 1)).sum(1).mean()
        # clean latent must also sit near its own code, so clusters form in the probed embedding
        ce = ce + -(q * F.log_softmax(F.normalize(zt, dim=1) @ P.T / TAU, 1)).sum(1).mean()
        ramp = min(1.0, frac / 0.2)
        loss = (1 - lam) * loss_pred + lam * (0.6 * sigreg(zt) + 0.2 * sigreg(za) + 0.2 * sigreg(zb)) + beta * ramp * ce / 3
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
