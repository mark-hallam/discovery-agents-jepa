# IDEA: Combine the two strongest round-1 signals (clean-image targets 0.834, mean-shift neighbour targets 0.840) and replace pixel-shift with the elastic-ish affine jitter that classic MNIST work (Simard 2003) found matches real handwriting variation: masked, rotated/scaled/sheared contexts predict a mean-shift target, the EMA embedding of the CLEAN image averaged with its latent k-NN, so the latent pulls same-digit styles together.
# TAGS: views, target-encoder, data-use, objective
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

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    patches = img.unfold(2, 8, 1).unfold(3, 8, 1).reshape(B, 9, 64)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return patches[torch.arange(B), idx]

def all_shifts(x):
    # (B,64) -> (B,9,64): the 9 one-pixel shifts of each image
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    return img.unfold(2, 8, 1).unfold(3, 8, 1).reshape(B, 9, 64)

def patch_mask(B, gen, n_drop):
    r = torch.rand(B, 16, generator=gen)
    keep = (r.argsort(1).argsort(1) >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def make_view(x, gen, n_drop=4, do_shift=True):
    B = x.shape[0]
    img = shift(x, gen) if do_shift else x
    mask = patch_mask(B, gen, n_drop) if n_drop > 0 else torch.ones(B, 64)
    return torch.cat([img * mask, mask], 1)

def clean(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=1e-3):
    lr = base * min(1.0, frac / 0.03) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def affine_view(x, gen, n_drop=5):
    # random small rotation / scale / shear / translation via grid_sample, then patch masking
    B = x.shape[0]
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=gen)
    ang = u(-0.22, 0.22); sc = u(0.88, 1.12); sh = u(-0.2, 0.2)
    tx = u(-0.25, 0.25); ty = u(-0.25, 0.25)                 # up to 1 pixel
    c, s = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([c / sc, (-s + sh) / sc, tx], 1),
                         torch.stack([s / sc, c / sc, ty], 1)], 1)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    img = F.grid_sample(x.view(B, 1, 8, 8), grid, align_corners=False, padding_mode='zeros').reshape(B, 64)
    mask = patch_mask(B, gen, n_drop)
    return torch.cat([img * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1.5e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); Xc = clean(Xt)
    lam = 0.05; t0 = time.time(); budget = time_budget_s * 0.8; step = 0; K = 6; nn_idx = None; bank = None
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0: break
        set_lr(opt, frac, base=1.5e-3)
        if step % 20 == 0:
            with torch.no_grad():
                bank = tgt(Xc)                                   # EMA embeddings of all clean images
                if frac > 0.2:
                    zn = (bank - bank.mean(0)) / (bank.std(0) + 1e-6)
                    nn_idx = torch.cdist(zn, zn).topk(K, largest=False).indices[:, 1:]
        idx = torch.randint(0, N, (256,), generator=gen); b = Xt[idx]
        with torch.no_grad():
            target = bank[idx] if nn_idx is None else 0.5 * bank[idx] + 0.5 * bank[nn_idx[idx]].mean(1)
        zc = enc(clean(b))                                       # online clean latent
        za = enc(affine_view(b, gen)); zb = enc(make_view(b, gen, n_drop=6))
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, target) + F.mse_loss(pb, target) + 0.5 * (F.mse_loss(pa, zc) + F.mse_loss(pb, zc))
        loss_reg = sigreg(zc) + 0.25 * (sigreg(za) + sigreg(zb))
        loss = (1 - lam) * loss_pred + lam * loss_reg
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        with torch.no_grad():
            for pt, po in zip(tgt.parameters(), enc.parameters()): pt.mul_(0.98).add_(po, alpha=0.02)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(clean(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
