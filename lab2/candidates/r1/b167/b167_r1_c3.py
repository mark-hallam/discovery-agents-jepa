# IDEA: Drop the assumption that two views must map to the same code. The predictor is told the transformation (relative shift and which patches the target view keeps), world-model style, so the encoder is selected for equivariance - keeping position and stroke detail that an invariance objective throws away and that PCA keeps. Larger shifts (+-2) make the transformation worth modelling.
# TAGS: predictor, objective, views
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

def shift_imgs(x, gen, max_s=1):
    # per-sample random shift in [-max_s, max_s]; returns shifted (B,8,8) and the (B,2) shifts
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (max_s, max_s, max_s, max_s))
    d = torch.randint(0, 2 * max_s + 1, (B, 2), generator=gen)
    ar = torch.arange(8)
    rows = (d[:, 1:2] + ar).view(B, 8, 1).expand(B, 8, 8)
    cols = (d[:, 0:1] + ar).view(B, 1, 8).expand(B, 8, 8)
    out = img[torch.arange(B).view(B, 1, 1), rows, cols]
    return out, (d.float() - max_s) / max(max_s, 1)

def patch_mask(B, gen, n_drop):
    # n_drop: int or (B,) tensor of how many of the 16 2x2 patches to drop. Returns keep (B,16).
    r = torch.rand(B, 16, generator=gen)
    rank = r.argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (rank >= n_drop.view(B, 1)).float()

def assemble(img, keep):
    B = img.shape[0]
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 64)
    return torch.cat([img.reshape(B, 64) * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean(x): return torch.cat([x, torch.ones_like(x)], 1)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean(x)).numpy()
    return encode

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g["lr"] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    pred = nn.Sequential(nn.Linear(EMB_DIM + 2 + 16, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); steps = 0
    budget = time_budget_s * 0.82
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, N, (256,), generator=gen)]
        ia, da = shift_imgs(b, gen, 2); ib, db = shift_imgs(b, gen, 2)
        ka = patch_mask(256, gen, torch.randint(0, 7, (256,), generator=gen))
        kb = patch_mask(256, gen, torch.randint(0, 7, (256,), generator=gen))
        za, zb = enc(assemble(ia, ka)), enc(assemble(ib, kb))
        pa = pred(torch.cat([za, db - da, kb], 1))      # "what would the code be after this move, seen through this mask?"
        pb = pred(torch.cat([zb, da - db, ka], 1))
        loss_pred = F.mse_loss(pa, zb) + F.mse_loss(pb, za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    return make_encode(enc)
