# IDEA: Assumption questioned: that the JEPA latent must be trained at the 16-d probe size. PCA's edge is that its first 16 directions are the most informative; here the JEPA trains a 64-d latent (richer prediction task) with a Matryoshka prefix loss so the FIRST 16 dims alone must also predict the clean target's first 16 dims under SIGReg, and encode() returns that 16-d prefix. Clean-target views as in the best round-1 candidate.
# TAGS: objective, architecture, predictor, views
import time, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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
    # per-sample random shift by up to max_shift pixels (vectorised)
    B = x.shape[0]; m = max_shift
    img = F.pad(x.view(B, 8, 8), (m, m, m, m))
    d = torch.randint(0, 2 * m + 1, (B, 2), generator=gen)
    ar = torch.arange(8)
    rows = (d[:, 1:2] + ar).view(B, 8, 1).expand(B, 8, 8)
    cols = (d[:, 0:1] + ar).view(B, 1, 8).expand(B, 8, 8)
    return img[torch.arange(B).view(B, 1, 1), rows, cols]

def patch_keep(B, n_drop, gen):
    # (B,16) 0/1 keep map with n_drop ((B,) tensor) of the 16 2x2 patches dropped
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    return (rank >= n_drop.view(B, 1)).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def pack(img, mask):
    return torch.cat([img.reshape(-1, 64) * mask, mask], 1)

def context(b, gen):
    # shifted view with 3-8 of 16 patches dropped
    B = b.shape[0]
    img = shift_imgs(b, gen)
    nd = torch.randint(3, 9, (B,), generator=gen)
    return pack(img, up(patch_keep(B, nd, gen)))

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

TRAIN_DIM = 64

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, TRAIN_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t_start = time.time()  # count setup time against the budget too
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    p16 = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    p64 = nn.Sequential(nn.Linear(TRAIN_DIM, 128), nn.GELU(), nn.Linear(128, TRAIN_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(p16.parameters()) + list(p64.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); B = 256; lim = time_budget_s * 0.85 - (time.time() - t_start)
    ones = torch.ones(B, 64)
    while True:
        el = time.time() - t0
        if el >= lim: break
        set_lr(opt, el / lim)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        zc = enc(pack(b, ones))                      # clean target (probe-time input)
        ctx = [enc(context(b, gen)) for _ in range(2)]
        # nested prediction: 16-d prefix alone, and the full 64-d latent
        l16 = sum(F.mse_loss(p16(z[:, :EMB_DIM]), zc[:, :EMB_DIM]) for z in ctx) / 2
        l64 = sum(F.mse_loss(p64(z), zc) for z in ctx) / 2
        loss_pred = l16 + 0.5 * l64
        reg = (sigreg(zc[:, :EMB_DIM]) + 0.5 * sigreg(zc)
               + 0.25 * (sigreg(ctx[0][:, :EMB_DIM]) + sigreg(ctx[1][:, :EMB_DIM]))) / 2
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1))[:, :EMB_DIM].numpy()
    return encode
