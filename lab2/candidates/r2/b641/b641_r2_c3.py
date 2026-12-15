# IDEA: Question SIGReg's assumption that the ideal embedding is ONE isotropic Gaussian, which actively flattens class clusters. Keep the Epps-Pulley characteristic-function test (a distribution-matching tool from statistics) but match a fixed 20-component Gaussian-mixture prior instead, testing along the mixture's own centre directions plus random ones, so the latent-prediction JEPA is pushed into ~20 equal, well-separated modes that a 10-shot linear probe can split.
# TAGS: regularizer, objective, target-encoder
import time, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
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
    # all 9 one-pixel shifts of every image, (9, N, 64); index 4 is the unshifted image
    N = Xt.shape[0]
    img = F.pad(Xt.view(N, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(N, 64) for dy in range(3) for dx in range(3)])

def make_view(bank, idx, gen, n_drop=4):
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
    lr = base * min(1.0, frac / 0.03) * (0.5 * (1 + np.cos(np.pi * min(frac, 1.0))) * 0.95 + 0.05)
    for g in opt.param_groups: g['lr'] = lr

def ema_update(tgt, src, m):
    with torch.no_grad():
        for pt_, po in zip(tgt.parameters(), src.parameters()): pt_.mul_(m).add_(po, alpha=1 - m)

def make_prior(gen, K=20, r=2.0, s=0.5):
    mu = torch.randn(K, EMB_DIM, generator=gen); mu = F.normalize(mu, dim=1) * r
    return mu, s

def mixture_sigreg(z, mu, s, gen_dirs, n_rand=48, n_t=17):
    # Epps-Pulley statistic of 1-D projections of z against the projected Gaussian-mixture prior
    D = z.shape[1]
    A = torch.randn(D, n_rand); A = A / A.norm(dim=0, keepdim=True)
    A = torch.cat([gen_dirs, A], 1)                           # centre directions + random ones
    p = z @ A                                                  # (N, n_dirs)
    m = mu @ A                                                 # (K, n_dirs) projected centres
    t = torch.linspace(-6, 6, n_t)
    pt = p.unsqueeze(-1) * t
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    env = torch.exp(-0.5 * (s * t) ** 2)
    mt = m.unsqueeze(-1) * t                                   # (K, n_dirs, n_t)
    tre = torch.cos(mt).mean(0) * env; tim = torch.sin(mt).mean(0) * env
    err = (re - tre) ** 2 + (im - tim) ** 2
    w = torch.exp(-0.5 * (t / 2) ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); bank = shifted_bank(Xt)
    mu, s = make_prior(gen)
    cdirs = F.normalize(mu, dim=1).T                           # (D, K)
    # a few pairwise-difference directions separate neighbouring modes
    ii, jj = torch.randint(0, mu.shape[0], (2, 16), generator=gen)
    dd = mu[ii] - mu[jj]; dd = dd[dd.norm(dim=1) > 1e-3]
    gdirs = torch.cat([cdirs, F.normalize(dd, dim=1).T], 1)
    lam = 0.1; budget = time_budget_s * 0.82; steps = 0
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        idx = torch.randint(0, N, (256,), generator=gen)
        za = enc(make_view(bank, idx, gen, 4)); zb = enc(make_view(bank, idx, gen, 6))
        zc = enc(full_view(Xt[idx]))
        with torch.no_grad(): zt = tgt(full_view(Xt[idx]))
        # latent prediction: masked views predict each other and the clean EMA-teacher latent
        loss_pred = F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt) + 0.5 * (F.mse_loss(pred(za), zb.detach()) + F.mse_loss(pred(zb), za.detach()))
        reg = (mixture_sigreg(za, mu, s, gdirs) + mixture_sigreg(zb, mu, s, gdirs) + 2 * mixture_sigreg(zc, mu, s, gdirs)) / 4
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        m = 0.95 + 0.045 * min(1.0, frac * 1.5)
        ema_update(tgt, enc, m)
    tgt.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            b9 = shifted_bank(x)
            return (sum(tgt(full_view(b9[s_])) for s_ in range(9)) / 9).numpy()
    return encode
