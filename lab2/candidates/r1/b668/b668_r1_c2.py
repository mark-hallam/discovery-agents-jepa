# IDEA: Assumption questioned: that views may overlap, so prediction can be solved by agreeing on shared pixels. Here the two views see DISJOINT complementary patch sets of the same image, and a predictor conditioned on the target's mask must infer the latent of the unseen part (and of the whole image) from the seen part, forcing the embedding to carry digit structure rather than local pixel copies.
# TAGS: masking, predictor, objective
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

def shift_imgs(x, gen, max_shift=1):
    # per-sample random shift by up to max_shift pixels (vectorised). Returns (B,8,8) and (B,2) offsets in [-1,1].
    B = x.shape[0]; m = max_shift
    img = F.pad(x.view(B, 8, 8), (m, m, m, m))
    d = torch.randint(0, 2 * m + 1, (B, 2), generator=gen)
    ar = torch.arange(8)
    rows = (d[:, 1:2] + ar).view(B, 8, 1).expand(B, 8, 8)
    cols = (d[:, 0:1] + ar).view(B, 1, 8).expand(B, 8, 8)
    out = img[torch.arange(B).view(B, 1, 1), rows, cols]
    return out, (d.float() - m) / max(m, 1)

def patch_keep(B, n_drop, gen):
    # (B,16) 0/1 keep map with n_drop (int or (B,) tensor) of the 16 2x2 patches dropped
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (rank >= n_drop.view(B, 1)).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def pack(img, mask):
    return torch.cat([img.reshape(-1, 64) * mask, mask], 1)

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
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

class CondPred(nn.Module):
    # predictor conditioned on which patches the target view sees (16-d keep map)
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, z, keep): return self.net(torch.cat([z, keep], 1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = CondPred()
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); B = 256; lim = time_budget_s * 0.85
    full = torch.ones(B, 16)
    while True:
        el = time.time() - t0
        if el >= lim: break
        set_lr(opt, el / lim)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        img, _d = shift_imgs(b, gen)                      # same shift for both parts: they tile one image
        ka = patch_keep(B, torch.randint(5, 12, (B,), generator=gen), gen)
        kb = 1.0 - ka                                     # complement: no shared pixels
        za = enc(pack(img, up(ka))); zb = enc(pack(img, up(kb)))
        zf = enc(pack(img, up(full)))                     # whole image, also keeps probe-time input in distribution
        loss_pred = (F.mse_loss(pred(za, kb), zb) + F.mse_loss(pred(zb, ka), za)
                     + F.mse_loss(pred(za, full), zf) + F.mse_loss(pred(zb, full), zf)) / 2
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + sigreg(zf)) / 3
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
