# IDEA: Reverse the arrow of prediction. Everyone predicts the rich view from the poor one, which only keeps what a fragment can infer; here the 16-d CLEAN embedding must ALSO predict, given the mask and shift, the embeddings of many small fragments (8-12 of 16 patches hidden), a latent-space analogue of a holographic / compressed-sensing code that forces the probed embedding to retain the detail PCA keeps, without any pixel loss.
# TAGS: objective, predictor, masking, views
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
    # per-sample random shift by up to 1 pixel; returns images and the shift index (0..8)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    s = torch.randint(0, 9, (B,), generator=gen)
    out = torch.empty(B, 1, 8, 8)
    for k in range(9):
        m = s == k
        if m.any():
            dy, dx = k // 3, k % 3
            out[m] = img[m][:, :, dy:dy + 8, dx:dx + 8]
    return out, s

def make_view(x, gen, lo=4, hi=4):
    # shift, then drop between lo and hi (inclusive) of the 16 2x2 patches, per sample
    B = x.shape[0]
    img, s = shift(x, gen)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= k).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1), keep, s

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    # cosine schedule driven by the fraction of the time budget used
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    down = nn.Sequential(nn.Linear(EMB_DIM + 16 + 9, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()) + list(down.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; T = time_budget_s * 0.75; B = 192
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, el / T)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        va, _, _ = make_view(b, gen, 3, 9)             # context for the usual part -> whole prediction
        vp, kp, sp = make_view(b, gen, 8, 12)          # two small fragments for whole -> part prediction
        vq, kq, sq = make_view(b, gen, 8, 12)
        z = enc(torch.cat([clean_view(b), va, vp, vq], 0))
        zt, za, zp, zq = z[:B], z[B:2 * B], z[2 * B:3 * B], z[3 * B:]
        loss_up = F.mse_loss(pred(za), zt)
        cp = torch.cat([zt, kp, F.one_hot(sp, 9).float()], 1)
        cq = torch.cat([zt, kq, F.one_hot(sq, 9).float()], 1)
        loss_down = F.mse_loss(down(cp), zp) + F.mse_loss(down(cq), zq)
        # fragments must stay informative (non-collapsed), so they get the Gaussian prior too
        reg = (sigreg(zt) + 0.5 * sigreg(za) + 0.5 * sigreg(torch.cat([zp, zq], 0))) / 2
        loss = (1 - lam) * (loss_up + loss_down) + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
