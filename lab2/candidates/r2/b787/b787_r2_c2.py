# IDEA: Clean-target JEPA plus cross-image latent prediction: each masked context view also predicts the clean embedding of its image's mutual nearest neighbour in the current latent space (bank refreshed every 40 steps, ramped in after 25% of training), pulling same-digit images into tight clusters that a 10-shot linear probe can separate. Revives my round-1 neighbour idea on top of the stronger clean-target objective.
# TAGS: objective, data-use, views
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

def shift_batch(x, gen, d=None):
    # per-sample shift by up to 1 pixel (vectorised). x (B,64) -> (B,64)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    if d is None: d = torch.randint(0, 3, (B, 2), generator=gen)
    ar = torch.arange(8)
    rows = (d[:, 1:2] + ar).view(B, 8, 1).expand(B, 8, 8)
    cols = (d[:, 0:1] + ar).view(B, 1, 8).expand(B, 8, 8)
    return img[torch.arange(B).view(B, 1, 1), rows, cols].reshape(B, 64)

def patch_mask(B, lo, hi, gen):
    # per-sample drop of lo..hi of the 16 2x2 patches. returns pixel mask (B,64)
    r = torch.rand(B, 16, generator=gen)
    n_drop = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (r.argsort(1).argsort(1) >= n_drop).float()
    return keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)

def clean(x): return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def cos_lr(opt, base, frac):
    lr = base * min(1.0, frac / 0.03) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); lam = 0.05; t0 = time.time()
    T = time_budget_s * 0.78; B = 256; step = 0; nn_idx = None; mutual = None
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        cos_lr(opt, 2e-3, frac)
        if frac > 0.2 and (nn_idx is None or step % 40 == 0):
            with torch.no_grad():
                Z = enc(clean(Xt)); Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
                Z = F.normalize(Z, dim=1); S = Z @ Z.T; S.fill_diagonal_(-2)
                nn_idx = S.argmax(1); mutual = (nn_idx[nn_idx] == torch.arange(N)).float()
        idx = torch.randint(0, N, (B,), generator=gen); b = Xt[idx]
        zt = enc(clean(b))
        reg = sigreg(zt); loss_pred = 0.0; loss_nn = 0.0
        w_nn = 0.0 if nn_idx is None else 0.4 * min(1.0, (frac - 0.2) / 0.2)
        if w_nn > 0:
            j = nn_idx[idx]; wm = mutual[idx] * 0.7 + 0.3     # mutual neighbours count more
            zn = enc(clean(shift_batch(Xt[j], gen)))           # neighbour's clean embedding (gradient flows both ways)
        for _ in range(2):
            img = shift_batch(b, gen)
            m = patch_mask(B, 3, 8, gen)
            zc = enc(torch.cat([img * m, m], 1)); p = pred(zc)
            loss_pred = loss_pred + F.mse_loss(p, zt)
            if w_nn > 0: loss_nn = loss_nn + (wm * ((p - zn) ** 2).mean(1)).mean()
            reg = reg + 0.5 * sigreg(zc)
        loss = (1 - lam) * (loss_pred + w_nn * loss_nn) / 2 + lam * reg / 2
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean(x)).numpy()
    return encode
