# IDEA: Cross-sample latent targets (NNCLR-style) on top of the context->clean-target JEPA: besides predicting its own clean image's latent, each masked/shifted context also predicts the clean latent of one of its 4 nearest pixel-space neighbours in X (used only to pair samples, never as features). Augmentations alone only teach shift/occlusion invariance; neighbours are ~95% same-class, so this pulls whole local manifolds of each digit together, giving tighter classes than PCA for a 10-shot probe.
# TAGS: objective, data-use, views
import time, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
    D = z.shape[1]
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A                                     # (N, n_dirs)
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t                      # (N, n_dirs, n_t)
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

def shift_imgs(x, dx, dy):
    # x: (B,64); dx, dy: (B,) long in {0,1,2} (1 = no shift). Zero-padded per-sample shift.
    B = x.shape[0]
    imgp = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    ar = torch.arange(8)
    rows = (dy[:, None] + ar)[:, :, None]; cols = (dx[:, None] + ar)[:, None, :]
    return imgp[torch.arange(B)[:, None, None], rows, cols].reshape(B, 64)

def apply_mask(img, gen, drop):
    # img: (B,64). Drop `drop` (int or (B,) tensor) of 16 2x2 patches per sample. Returns (B,128) view.
    B = img.shape[0]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(drop): drop = torch.full((B,), int(drop))
    keep = (rank >= drop[:, None]).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def neighbours(Xt, k=4):
    # Pixel-space k nearest neighbours (excluding self), used only to pair training samples.
    sq = (Xt * Xt).sum(1)
    d = sq[:, None] + sq[None, :] - 2 * Xt @ Xt.T
    d.fill_diagonal_(float('inf'))
    return d.topk(k, dim=1, largest=False).indices          # (N, k)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    base_lr = 1e-3
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); lam = 0.05; steps = 0; B = 256
    K = 4; NN = neighbours(Xt, K)
    T = time_budget_s * 0.82
    while True:
        el = time.time() - t0
        if el > T: break
        frac = el / T
        for g in opt.param_groups:
            g['lr'] = base_lr * min(1.0, (steps + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        idx = torch.randint(0, len(Xt), (B,), generator=gen)
        nidx = NN[idx, torch.randint(0, K, (B,), generator=gen)]
        b, bn = Xt[idx], Xt[nidx]
        d = torch.randint(0, 3, (2, B), generator=gen)
        drop = torch.randint(1, 7, (B,), generator=gen)
        vc = apply_mask(shift_imgs(b, d[0], d[1]), gen, drop)
        V = torch.cat([vc, clean_view(b), clean_view(bn)], 0)
        Z = enc(V); zc, zt, zn = Z[:B], Z[B:2 * B], Z[2 * B:]
        p = pred(zc)
        w_nn = 0.5 * min(1.0, frac / 0.2)        # ramp in the neighbour term once the latent space has formed
        loss_pred = F.mse_loss(p, zt) + w_nn * F.mse_loss(p, zn)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + sigreg(zt) + sigreg(zn)) / 3
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            return enc(clean_view(x)).numpy()
    return encode
