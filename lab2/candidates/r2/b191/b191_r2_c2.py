# IDEA: Question the assumption that the latent should be an isotropic GAUSSIAN: a 10-shot probe wants tight class clusters, which a unimodal target fights. SIGReg is replaced by a second-moment-only regulariser (mean 0, covariance I), and after a warm-up masked contexts also predict the clean embedding of a latent nearest neighbour, so clusters are free to form.
# TAGS: regularizer, objective, data-use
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

def shift_imgs(x, gen, max_shift=1):
    # per-sample random shift by up to max_shift pixels (vectorised) -> (B,64)
    B = x.shape[0]; m = max_shift
    img = F.pad(x.view(B, 8, 8), (m, m, m, m))
    d = torch.randint(0, 2 * m + 1, (B, 2), generator=gen)
    ar = torch.arange(8)
    rows = (d[:, 1:2] + ar).view(B, 8, 1).expand(B, 8, 8)
    cols = (d[:, 0:1] + ar).view(B, 1, 8).expand(B, 8, 8)
    return img[torch.arange(B).view(B, 1, 1), rows, cols].reshape(B, 64)

def patch_keep(B, n_drop, gen):
    # (B,16) 0/1 keep map with n_drop (int or (B,) tensor) of the 16 2x2 patches dropped
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (rank >= n_drop.view(B, 1)).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def pack(img, mask):
    return torch.cat([img.reshape(-1, 64) * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def new_model(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    return gen, enc, pred, opt

def cov_reg(z):
    # only first and second moments are constrained: multimodal (clustered) latents are allowed
    mu = z.mean(0); zc = z - mu
    C = zc.T @ zc / (z.shape[0] - 1)
    return ((C - torch.eye(z.shape[1])) ** 2).sum() / z.shape[1] + (mu ** 2).mean()

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    gen, enc, pred, opt = new_model(seed)
    Xt = torch.from_numpy(X); N = len(Xt); t0 = time.time(); B = 256; lim = time_budget_s * 0.85
    ones = torch.ones(B, 64); allones = torch.ones(N, 64)
    K = 4; nn_idx = None; last_refresh = -1e9; warm = 0.3
    while True:
        el = time.time() - t0
        if el >= lim: break
        frac = el / lim
        set_lr(opt, frac)
        if frac > warm and el - last_refresh > lim * 0.05:
            with torch.no_grad():                    # refresh latent kNN graph over the unlabeled set
                Z = F.normalize(enc(pack(Xt, allones)), dim=1)
                S = Z @ Z.T; S.fill_diagonal_(-2.0)
                nn_idx = S.topk(K, dim=1).indices
            last_refresh = el
        idx = torch.randint(0, N, (B,), generator=gen)
        b = Xt[idx]
        zc = enc(pack(b, ones))
        ctx = []
        for _ in range(2):
            img = shift_imgs(b, gen)
            nd = torch.randint(3, 9, (B,), generator=gen)
            ctx.append(enc(pack(img, up(patch_keep(B, nd, gen)))))
        p = [pred(z) for z in ctx]
        loss_pred = sum(F.mse_loss(q, zc) for q in p) / 2
        reg = cov_reg(zc) + 0.5 * (cov_reg(ctx[0]) + cov_reg(ctx[1]))
        if nn_idx is not None:
            j = nn_idx[idx, torch.randint(0, K, (B,), generator=gen)]
            zn = enc(pack(Xt[j], ones))              # clean latent of a neighbour image
            loss_nn = sum(F.mse_loss(q, zn) for q in p) / 2
            ramp = min(1.0, (frac - warm) / 0.2)
            loss_pred = loss_pred + 0.5 * ramp * loss_nn
            reg = reg + 0.5 * cov_reg(zn)
        loss = loss_pred + 0.5 * reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode
