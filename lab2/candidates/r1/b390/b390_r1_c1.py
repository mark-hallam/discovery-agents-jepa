# IDEA: Drop the invariance assumption: the two views are COMPLEMENTARY patch sets of one image and a predictor conditioned on the target's patch mask predicts the latent of the unseen part (true part-to-part JEPA), plus masked->clean latent prediction. The embedding may keep "what is where" information instead of discarding it, as PCA does.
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

_ROW = torch.arange(8).view(1, 8, 1)
_COL = torch.arange(8).view(1, 1, 8)

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dy = torch.randint(0, 3, (B, 1, 1), generator=gen); dx = torch.randint(0, 3, (B, 1, 1), generator=gen)
    idx = (_ROW + dy) * 10 + (_COL + dx)
    return img.reshape(B, 100).gather(1, idx.reshape(B, 64))

def patch_mask(B, n_drop, gen):
    # (B,64) 0/1 pixel mask dropping n_drop (int or (B,1) tensor) of 16 2x2 patches, plus (B,16) patch mask
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    pix = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return pix, keep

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
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    # predictor input: context embedding + target patch mask (16) ; all-ones mask means "the whole clean image"
    pred = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); B = 256; T = time_budget_s * 0.85
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, el / T)
        x = shift(Xt[torch.randint(0, len(Xt), (B,), generator=gen)], gen)
        n_drop = torch.randint(5, 12, (B, 1), generator=gen)      # context keeps 5..11 of 16 patches
        ma, ka = patch_mask(B, n_drop, gen)
        mb, kb = 1 - ma, 1 - ka                                   # complementary part
        za = enc(torch.cat([x * ma, ma], 1)); zb = enc(torch.cat([x * mb, mb], 1)); zc = enc(clean(x))
        ones = torch.ones(B, 16)
        loss_part = F.mse_loss(pred(torch.cat([za, kb], 1)), zb) + F.mse_loss(pred(torch.cat([zb, ka], 1)), za)
        loss_full = F.mse_loss(pred(torch.cat([za, ones], 1)), zc) + F.mse_loss(pred(torch.cat([zb, ones], 1)), zc)
        reg = (sigreg(za) + sigreg(zb) + 2 * sigreg(zc)) / 4
        loss = (1 - lam) * 0.5 * (loss_part + loss_full) + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
