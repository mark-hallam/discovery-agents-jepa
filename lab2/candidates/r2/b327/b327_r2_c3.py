# IDEA: I-JEPA-style block masking with a mask-conditioned predictor: the context is a contiguous block of patches, and a predictor told WHICH region is asked for must predict the encoder's embedding of (a) the complementary region, (b) another random block and (c) the clean image. Having to answer queries about every part of the digit from one 16-d vector forces the embedding to keep whole-digit content rather than only what survives random patch dropout.
# TAGS: masking, predictor, objective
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
    allv = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return allv[idx, torch.arange(B)]                      # (B,8,8)

def up(keep):
    # (B,16) patch keep-mask -> (B,8,8) pixel mask
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)

def rand_keep(B, n_drop, gen):
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (rank >= n_drop.view(B, 1)).float()

def view(img, keep):
    B = img.shape[0]; m = up(keep)
    return torch.cat([(img * m).reshape(B, 64), m.reshape(B, 64)], 1)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def block_keep(B, gen):
    # keep a contiguous h x w rectangle of the 4x4 patch grid (6..12 patches kept), vectorised
    shapes = torch.tensor([[2, 3], [3, 2], [3, 3], [2, 4], [4, 2], [3, 4], [4, 3]])
    s = shapes[torch.randint(0, len(shapes), (B,), generator=gen)]
    h, w = s[:, 0], s[:, 1]
    r0 = (torch.rand(B, generator=gen) * (5 - h)).long(); c0 = (torch.rand(B, generator=gen) * (5 - w)).long()
    rr = torch.arange(4).view(1, 4, 1); cc = torch.arange(4).view(1, 1, 4)
    keep = (rr >= r0.view(B, 1, 1)) & (rr < (r0 + h).view(B, 1, 1)) & (cc >= c0.view(B, 1, 1)) & (cc < (c0 + w).view(B, 1, 1))
    return keep.float().view(B, 16)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    pred = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))  # input: embedding + queried region mask
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.82; B = 256
    def P(z, q): return pred(torch.cat([z, q], 1))
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 2e-3, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        ones = torch.ones(B, 16)
        kc = block_keep(B, gen); kcomp = 1 - kc; kb = block_keep(B, gen)
        img_c = shift(b, gen); img_t = shift(b, gen)         # context and targets use different shifts
        zc = enc(view(img_c, kc))                            # context block
        zfull = enc(view(img_t, ones))                       # clean target
        zcomp = enc(view(img_t, kcomp))                      # complementary region target
        zb = enc(view(img_t, kb))                            # another block target
        loss_pred = (2 * F.mse_loss(P(zc, ones), zfull) + F.mse_loss(P(zc, kcomp), zcomp) + F.mse_loss(P(zc, kb), zb)
                     + F.mse_loss(P(zcomp, ones), zfull) + F.mse_loss(P(zb, ones), zfull)) / 6
        loss = (1 - lam) * loss_pred + lam * (2 * sigreg(zfull) + sigreg(zc) + (sigreg(zcomp) + sigreg(zb)) / 2) / 4
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
