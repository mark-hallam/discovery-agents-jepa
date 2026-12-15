# IDEA: Cross the two best round-1 lines: the coding-rate regulariser (no Gaussian-shape constraint, so class clusters are not penalised) plus kin-selection targets (after warm-up, a view predicts the latent of a view of one of its latent-space nearest neighbours) plus a clean-image anchor, so selection favours features shared across related digits under a regulariser that lets them form clusters.
# TAGS: objective, regularizer, data-use, views
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1) (kept for reference, unused)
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

_AR = torch.arange(8)

def shift_imgs(x, dx, dy):
    # x: (B,64); dx, dy: (B,) ints in {0,1,2} (1 = no shift). Per-sample shift by up to 1 pixel.
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    rows = (dy[:, None] + _AR)[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + _AR)[:, None, :].expand(B, 8, 8)
    return img[torch.arange(B)[:, None, None], rows, cols]

def make_view(x, gen, lo=4, hi=4):
    # Vectorised: per-sample random shift, then drop between lo and hi of the 16 2x2 patches.
    B = x.shape[0]
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    img = shift_imgs(x, dx, dy)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    nd = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= nd).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

def coding_rate(z, eps2):
    # rate-distortion coding rate: 0.5 logdet(I + Cov/eps^2); no Gaussian-shape constraint
    zc = z - z.mean(0, keepdim=True)
    C = zc.T @ zc / z.shape[0]
    return 0.5 * torch.logdet(torch.eye(z.shape[1]) + C / eps2)

def sq(a, b):
    return (a - b).pow(2).sum(1).mean()

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

MU, EPS2, KNN = 1.0, 0.25, 4

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt)
    t0 = time.time(); T = time_budget_s * 0.75; steps = 0; nn_idx = None
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T
        set_lr(opt, frac)
        if frac > 0.25 and (nn_idx is None or steps % 100 == 0):
            # refresh the kin table: mutual-ish neighbours in the current clean latent space
            with torch.no_grad():
                Z = enc(clean_view(Xt)); Z = F.normalize(Z - Z.mean(0, keepdim=True), dim=1)
                S = Z @ Z.T; S.fill_diagonal_(-2.0)
                nn_idx = S.topk(KNN, dim=1).indices
        idx = torch.randint(0, N, (256,), generator=gen)
        tgt = idx
        if nn_idx is not None:
            p_kin = 0.5 * min(1.0, (frac - 0.25) / 0.2)
            pick = nn_idx[idx, torch.randint(0, KNN, (256,), generator=gen)]
            tgt = torch.where(torch.rand(256, generator=gen) < p_kin, pick, idx)
        b = Xt[idx]
        za = enc(make_view(b, gen, 3, 6))
        zb = enc(make_view(Xt[tgt], gen, 2, 4))      # view of self or of kin
        zc = enc(clean_view(b))                       # keep the probe-time input in distribution
        pa = pred(za)
        loss_pred = 0.5 * (sq(pa, zb) + sq(pred(zb), za)) + 0.5 * sq(pa, zc)
        reg = (coding_rate(za, EPS2) + coding_rate(zb, EPS2) + coding_rate(zc, EPS2)) / 3
        loss = loss_pred - MU * reg
        if not torch.isfinite(loss): break
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(params, 5.0)
        opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp).astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
