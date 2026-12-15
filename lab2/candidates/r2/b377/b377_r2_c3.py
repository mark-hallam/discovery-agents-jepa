# IDEA: Masked-to-clean JEPA plus a latent-interpolation prediction task: a masked, shifted blend of two images must predict the same convex blend of their clean-view embeddings, which pushes the encoder to be locally linear in pixel space (keeping PCA-like variance structure that a linear probe exploits) while the masked-to-clean task adds the invariance PCA lacks.
# TAGS: objective, data-use, masking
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

def patch_mask(B, n_drop, gen):
    # drop n_drop ((B,) tensor) of 16 2x2 patches per sample; returns (B, 64) keep mask
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop[:, None]).float()
    return keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)

def shift_all(x):
    # all 9 one-pixel shifts of each image: (B, 9, 64)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    return F.unfold(img, 8).transpose(1, 2)

def rand_shift(x, gen):
    B = x.shape[0]
    k = torch.randint(0, 9, (B,), generator=gen)
    return shift_all(x)[torch.arange(B), k]

def with_mask(img, mask):
    return torch.cat([img * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time(); torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; mix_w = 0.5; B = 256; lim = time_budget_s * 0.85
    ones = torch.ones(B, 64)
    while True:
        el = time.time() - t0
        if el >= lim: break
        set_lr(opt, 2e-3, el / lim)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        perm = torch.randperm(B, generator=gen)
        bb = torch.cat([b, b])
        nd = torch.randint(4, 11, (2 * B,), generator=gen)             # 4..10 of 16 patches dropped
        ctx = with_mask(rand_shift(bb, gen), patch_mask(2 * B, nd, gen))
        tgt = with_mask(rand_shift(b, gen), ones)                       # clean target, own shift
        # blended context: shifted images mixed with weight a, lightly masked
        a = torch.rand(B, 1, generator=gen) * 0.6 + 0.2                 # a in [0.2, 0.8]
        mix_img = a * rand_shift(b, gen) + (1 - a) * rand_shift(b[perm], gen)
        mix = with_mask(mix_img, patch_mask(B, torch.randint(0, 5, (B,), generator=gen), gen))
        z = enc(torch.cat([ctx, tgt, mix])); zc, zt, zm = z[:2 * B], z[2 * B:3 * B], z[3 * B:]
        loss_pred = F.mse_loss(pred(zc), torch.cat([zt, zt]))
        loss_mix = F.mse_loss(pred(zm), a * zt + (1 - a) * zt[perm])
        loss = (1 - lam) * (loss_pred + mix_w * loss_mix) + lam * (sigreg(zt) + 0.5 * sigreg(zc[:B]) + 0.5 * sigreg(zc[B:])) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
