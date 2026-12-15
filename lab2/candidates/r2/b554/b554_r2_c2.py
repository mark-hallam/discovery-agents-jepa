# IDEA: Assumption questioned: "the context embedding must be invariant to the corruption". The predictor is told exactly which patches were hidden and which shift was applied (mask + shift one-hot), so the encoder can keep where-and-what information (equivariant, PCA-like richness) instead of discarding it to become invariant; the masked/shifted context still predicts the CLEAN image's latent, SIGReg on clean latents. Plain MLP encoder.
# TAGS: predictor, views, objective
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
    return patches[torch.arange(B), :, idx], idx

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def rand_keep(B, lo, hi, gen):
    # (B,16) keep map with between lo and hi patches dropped per row
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    return (rank >= k).float()

def pack(img, mask):
    return torch.cat([img * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

class Predictor(nn.Module):
    # conditioned on the corruption: which of 16 patches were dropped and which of 9 shifts
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMB_DIM + 16 + 9, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, z, keep, sidx): return self.net(torch.cat([z, keep, F.one_hot(sidx, 9).float()], 1))

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = Predictor()
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; budget = time_budget_s * 0.85
    B = 256; ones = torch.ones(B, 64)
    while True:
        el = time.time() - t0
        if el >= budget: break
        set_lr(opt, el / budget)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        zt = enc(pack(b, ones))                                       # clean target
        (sa, ia), ka = shift(b, gen), rand_keep(B, 4, 10, gen)
        (sb, ib), kb = shift(b, gen), rand_keep(B, 4, 10, gen)
        za = enc(pack(sa, up(ka))); zb = enc(pack(sb, up(kb)))
        loss_pred = F.mse_loss(pred(za, ka, ia), zt) + F.mse_loss(pred(zb, kb, ib), zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + 0.5 * (sigreg(za) + sigreg(zb))) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
