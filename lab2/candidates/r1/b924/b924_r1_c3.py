# IDEA: Make the prediction genuinely spatial instead of invariance-between-augmentations: each image is split into two COMPLEMENTARY halves that share no pixels (random-orientation half-plane, varying raggedness); a predictor told which patches the target holds predicts the other half's embedding and the whole image's embedding from one half. Sharing no pixels forces the latent to carry digit-level structure, not copied local detail.
# TAGS: masking, predictor, objective, views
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
    # per-batch random shift by up to 1 pixel (as in the baseline)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    dx, dy = torch.randint(0, 3, (2,), generator=gen).tolist()
    return img[:, :, dy:dy + 8, dx:dx + 8]

def up(keep):
    # (B,16) patch keep-mask -> (B,1,8,8) pixel mask
    return keep.view(-1, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)

def pack(img, mask):
    B = img.shape[0]
    return torch.cat([(img * mask).reshape(B, 64), mask.expand(B, 1, 8, 8).reshape(B, 64)], 1)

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
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode

def set_lr(opt, frac, base=1e-3):
    # time-based cosine schedule with short warmup
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

_PX = (torch.arange(16) % 4).float() - 1.5
_PY = (torch.arange(16) // 4).float() - 1.5

def split_masks(B, gen):
    # per-sample split of the 16 patches into two complementary sets of 8
    ang = torch.rand(B, 1, generator=gen) * 2 * math.pi
    sig = torch.rand(B, 1, generator=gen) * 1.5                 # 0 = clean half-plane, large = scattered
    proj = _PX * torch.cos(ang) + _PY * torch.sin(ang) + sig * torch.randn(B, 16, generator=gen)
    ka = (proj.argsort(1).argsort(1) < 8).float()
    return ka, 1 - ka

class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, z, tgt_keep): return self.net(torch.cat([z, tgt_keep], 1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = Predictor()
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); B = 256; limit = time_budget_s * 0.82
    full = torch.ones(B, 16); ones = torch.ones(1, 1, 8, 8)
    while True:
        el = time.time() - t0
        if el >= limit: break
        set_lr(opt, el / limit)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        ka, kb = split_masks(B, gen)
        parts = shift(b, gen)                                  # both halves come from the same shifted image
        za, zb = enc(pack(parts, up(ka))), enc(pack(parts, up(kb)))
        zf = enc(pack(shift(b, gen), ones))                    # whole image, independently shifted
        loss_pred = (F.mse_loss(pred(za, kb), zb) + F.mse_loss(pred(zb, ka), za)
                     + F.mse_loss(pred(za, full), zf) + F.mse_loss(pred(zb, full), zf)) / 2
        reg = sigreg(zf) + (sigreg(za) + sigreg(zb)) / 2
        loss = (1 - lam) * loss_pred + lam * reg / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
