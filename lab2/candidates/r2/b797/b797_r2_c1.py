# IDEA: Combine the two best round-1 ideas: masked/shifted contexts predict the latent of the CLEAN image (the probe-time input), and after a warm-up they also predict the clean latent of one of the image's top-3 nearest neighbours in the current embedding space (refreshed often), so latent prediction becomes invariant across same-class instances, not only across augmentations.
# TAGS: views, objective, data-use, target-encoder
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
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    patches = F.unfold(img, 8)                                  # (B, 64, 9)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return patches[torch.arange(B), :, idx]

def rand_mask(B, lo, hi, gen):
    # (B,64) 0/1 pixel mask dropping between lo and hi of the 16 2x2 patches per row
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= k).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def pack(img, mask):
    return torch.cat([img * mask, mask], 1)

def set_lr(opt, frac, base=1e-3, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(pack(x, torch.ones_like(x))).numpy()
    return encode

def neighbours(enc, Xt, k=3):
    # top-k nearest other images by cosine similarity of current clean embeddings (no labels)
    with torch.no_grad():
        z = enc(pack(Xt, torch.ones_like(Xt)))
        z = F.normalize(z - z.mean(0), dim=1)
        s = z @ z.T; s.fill_diagonal_(-2.0)
        return s.topk(k, dim=1).indices                         # (N, k)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; T = time_budget_s * 0.85
    B = 256; ones = torch.ones(B, 64); nn_idx = None; last = -1.0; warm = 0.3; nn_w = 0.5
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        if frac >= warm and frac - last >= 0.04:
            nn_idx = neighbours(enc, Xt); last = frac
        idx = torch.randint(0, len(Xt), (B,), generator=gen)
        b = Xt[idx]
        zt = enc(pack(b, ones))                                          # clean target
        za = enc(pack(shift(b, gen), rand_mask(B, 4, 8, gen)))           # masked/shifted contexts
        zb = enc(pack(shift(b, gen), rand_mask(B, 4, 8, gen)))
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, zt) + F.mse_loss(pb, zt)
        reg = sigreg(zt) + 0.25 * (sigreg(za) + sigreg(zb))
        if nn_idx is not None:
            pick = nn_idx[idx, torch.randint(0, nn_idx.shape[1], (B,), generator=gen)]
            zn = enc(pack(Xt[pick], ones))                               # clean latent of a neighbour
            loss_pred = loss_pred + nn_w * (F.mse_loss(pa, zn) + F.mse_loss(pb, zn))
            reg = reg + 0.5 * sigreg(zn)
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
