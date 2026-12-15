# IDEA: Name the assumption that the anti-collapse prior should be ONE isotropic Gaussian: SIGReg actively flattens clusters, which a 10-shot probe needs. Keep SIGReg's statistical tool (Epps-Pulley characteristic-function test on random projections) but test against a learned K-component Gaussian MIXTURE (unit total covariance, tight components), so the regulariser forbids collapse yet rewards cluster structure; masked views predict an EMA teacher's clean-image latent.
# TAGS: regularizer, target-encoder, objective
import time, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def shifted_bank(Xt):
    # all 9 one-pixel shifts of every image, (9, N, 64)
    N = Xt.shape[0]
    img = F.pad(Xt.view(N, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(N, 64) for dy in range(3) for dx in range(3)])

def make_view(bank, idx, gen, n_drop=4):
    # per-sample random shift, then drop n_drop of 16 2x2 patches (vectorised)
    B = idx.shape[0]
    s = torch.randint(0, 9, (B,), generator=gen)
    x = bank[s, idx]
    r = torch.rand(B, 16, generator=gen)
    keep = (r.argsort(1).argsort(1) >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([x * mask, mask], 1)

def full_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self, h=384):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, base, frac):
    # short warm-up then cosine decay over the wall-clock budget
    lr = base * min(1.0, frac / 0.03) * (0.5 * (1 + np.cos(np.pi * min(frac, 1.0))) * 0.95 + 0.05)
    for g in opt.param_groups: g['lr'] = lr

def mixture_sigreg(z, means, s2=0.2, n_dirs=64, n_t=17):
    # Epps-Pulley goodness-of-fit of random 1-D projections against a K-component equal-weight
    # Gaussian mixture with learned means and shared variance s2. Means are centred and rescaled so the
    # mixture has zero mean and (on average) unit variance per axis: collapse is still penalised.
    D = z.shape[1]
    M = means - means.mean(0, keepdim=True)
    M = M * torch.sqrt((1 - s2) * D / (M.pow(2).sum(1).mean() + 1e-8))
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A                                     # (N, n_dirs)
    mp = M @ A                                    # (K, n_dirs)
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    mt = mp.unsqueeze(-1) * t                     # (K, n_dirs, n_t)
    env = torch.exp(-0.5 * s2 * t ** 2)
    re_t = torch.cos(mt).mean(0) * env; im_t = torch.sin(mt).mean(0) * env
    err = (re - re_t) ** 2 + (im - im_t) ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    K = 24; means = nn.Parameter(torch.randn(K, EMB_DIM))
    opt = torch.optim.AdamW([{'params': list(enc.parameters()) + list(pred.parameters()), 'weight_decay': 1e-4},
                             {'params': [means], 'weight_decay': 0.0}], lr=1e-3)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); bank = shifted_bank(Xt)
    budget = time_budget_s * 0.85; steps = 0
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        # mixture prior starts broad (single-Gaussian-like) and tightens: deterministic annealing
        s2 = 0.6 - 0.45 * min(1.0, frac / 0.5)
        idx = torch.randint(0, N, (256,), generator=gen)
        za = enc(make_view(bank, idx, gen, 4)); zb = enc(make_view(bank, idx, gen, 7))
        zc = enc(full_view(Xt[idx]))
        with torch.no_grad(): zt = tgt(full_view(Xt[idx]))
        loss_pred = F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt) + 0.5 * F.mse_loss(pred(za), zb.detach())
        reg = (mixture_sigreg(za, means, s2) + mixture_sigreg(zb, means, s2) + 2 * mixture_sigreg(zc, means, s2)) / 4
        lam = 0.08
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        m = 0.9 + 0.095 * min(1.0, frac * 2)         # EMA momentum 0.90 -> 0.995
        with torch.no_grad():
            for pt_, po in zip(tgt.parameters(), enc.parameters()): pt_.mul_(m).add_(po, alpha=1 - m)
    tgt.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return tgt(full_view(x)).numpy()
    return encode
