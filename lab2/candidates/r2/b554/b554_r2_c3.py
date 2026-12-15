# IDEA: Assumption questioned: "an image's representation is one forward pass of that image". Here the representation is the average of the encoder over the image's whole 1-pixel shift orbit (9 copies), both as the JEPA target and in encode(); masked/shifted contexts predict this orbit-pooled latent and SIGReg acts on it, so the probed code is shift-invariant by construction while the encoder itself stays free to be shift-sensitive.
# TAGS: target-encoder, views, data-use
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

def orbit(enc, x):
    # mean embedding over all 9 one-pixel shifts of the clean image
    B = x.shape[0]
    p = F.unfold(F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)), 8)   # (B, 64, 9)
    p = p.permute(0, 2, 1).reshape(B * 9, 64)
    z = enc(torch.cat([p, torch.ones_like(p)], 1))
    return z.view(B, 9, -1).mean(1)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return torch.cat([orbit(enc, x[i:i + 512]) for i in range(0, len(x), 512)]).numpy()
    return encode

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; budget = time_budget_s * 0.85
    B = 160
    while True:
        el = time.time() - t0
        if el >= budget: break
        set_lr(opt, el / budget)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        zt = orbit(enc, b)                                            # orbit-pooled clean target
        za = enc(pack(shift(b, gen), up(rand_keep(B, 4, 8, gen))))
        zb = enc(pack(shift(b, gen), up(rand_keep(B, 4, 8, gen))))
        loss_pred = F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + 0.5 * (sigreg(za) + sigreg(zb))) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
