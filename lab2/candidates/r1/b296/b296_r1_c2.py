# IDEA: Disjoint-part prediction (I-JEPA style): split the 16 patches into two complementary halves so the views share no pixels, and have a predictor conditioned on the target's mask predict the other half's embedding (and the full image's). With no shared pixels, prediction cannot be solved by low-level copying and must encode whole-digit structure.
# TAGS: masking, views, predictor, objective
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

_AR = torch.arange(8)

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    r = (dy[:, None] + _AR)[:, :, None]; c = (dx[:, None] + _AR)[:, None, :]
    return img[torch.arange(B)[:, None, None], r, c]          # (B, 8, 8)

def patch_mask(keep16):
    # keep16: (B,16) 0/1 over 2x2 patches -> (B,64) pixel mask
    B = keep16.shape[0]
    return keep16.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def rand_keep(B, n_drop, gen):
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    return (rank >= n_drop).float()

def pack(img, mask):
    B = img.shape[0]
    return torch.cat([img.reshape(B, 64) * mask, mask], 1)

def lr_at(frac, base=2e-3, warm=0.03):
    return base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (frac - warm) / (1 - warm))))

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

class Predictor(nn.Module):
    # conditioned on which patches the target view contains (16-d patch mask)
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, z, tgt_keep): return self.net(torch.cat([z, tgt_keep], 1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = Predictor()
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; t0 = time.time(); B = 256
    train_s = time_budget_s * 0.82
    full16 = torch.ones(B, 16); full64 = torch.ones(B, 64)
    while True:
        frac = (time.time() - t0) / train_s
        if frac >= 1: break
        for g in opt.param_groups: g['lr'] = lr_at(frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        img = shift(b, gen)                           # one shift shared by all parts of an image
        ka = rand_keep(B, 8, gen); kb = 1 - ka        # complementary halves, no shared pixels
        va = pack(img, patch_mask(ka)); vb = pack(img, patch_mask(kb)); vf = pack(img, full64)
        z = enc(torch.cat([va, vb, vf], 0))
        za, zb, zf = z[:B], z[B:2 * B], z[2 * B:]
        loss_pred = (F.mse_loss(pred(za, kb), zb) + F.mse_loss(pred(zb, ka), za)
                     + F.mse_loss(pred(za, full16), zf) + F.mse_loss(pred(zb, full16), zf)) / 2
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + 2 * sigreg(zf)) / 4
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
