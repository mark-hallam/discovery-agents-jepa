# IDEA: Replace the hoped-for anti-collapse (SIGReg penalty) with an exact one: the prediction loss is computed between batch-whitened embeddings (differentiable Cholesky whitening, as in W-MSE), so identity covariance is a conserved quantity of the loss by construction and all 16 dimensions must carry predictable signal; a tiny covariance penalty only pins the raw output scale that encode() returns.
# TAGS: regularizer, objective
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

def shift_all(img):
    # img: (B, C, 8, 8) -> (9, B, C, 8, 8): all shifts by up to 1 pixel, zero filled
    p = F.pad(img, (1, 1, 1, 1))
    return torch.stack([p[:, :, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)

def make_view(x, gen, n_drop=4):
    # x: (B, 64). Per-sample random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches (vectorised).
    B = x.shape[0]
    s = shift_all(x.view(B, 1, 8, 8))
    idx = torch.randint(0, 9, (B,), generator=gen)
    img = s[idx, torch.arange(B)]
    if n_drop > 0:
        keep = (torch.rand(B, 16, generator=gen).argsort(1) >= n_drop).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class MLP(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

def whiten(z, eps=1e-3):
    # exact in-batch whitening: output has zero mean and identity covariance
    zc = z - z.mean(0, keepdim=True)
    C = zc.T @ zc / (z.shape[0] - 1)
    C = C + eps * torch.eye(C.shape[0]) * (C.diagonal().mean().detach() + 1e-6)
    L = torch.linalg.cholesky(C)
    return torch.linalg.solve_triangular(L, zc.T, upper=False).T, C

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    _t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = MLP(256); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); t0 = _t0; T = time_budget_s * 0.8
    I = torch.eye(EMB_DIM)
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, el / T)
        b = Xt[torch.randint(0, len(Xt), (384,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        try:
            wa, Ca = whiten(za); wb, Cb = whiten(zb)
        except Exception:
            # numerically singular batch: fall back to a SIGReg step
            loss = F.mse_loss(pred(za), zb) + 0.05 * (sigreg(za) + sigreg(zb))
            opt.zero_grad(); loss.backward(); opt.step(); continue
        # latent prediction between whitened views; targets are exactly non-collapsed
        loss_pred = F.mse_loss(pred(wa), wb) + F.mse_loss(pred(wb), wa)
        # scale pin only: keeps the raw (returned) embedding close to the whitened one
        loss_scale = ((Ca - I) ** 2).mean() + ((Cb - I) ** 2).mean() + (za.mean(0) ** 2).mean() + (zb.mean(0) ** 2).mean()
        loss = loss_pred + 0.5 * loss_scale
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(pred.parameters()), 5.0)
        opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
