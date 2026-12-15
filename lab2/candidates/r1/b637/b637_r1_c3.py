# IDEA: Borrow the Reynolds operator from invariant theory: the encoder is an average of one MLP over the 9-element shift orbit of its input, so shift invariance holds by construction (train and test) and is no longer something prediction must learn; freed from that, the JEPA task becomes pure part-to-part prediction between COMPLEMENTARY halves of the image (no shared pixels), plus each half predicting the whole.
# TAGS: architecture, masking, objective
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=32, n_t=17):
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

_R = torch.arange(8).view(8, 1).expand(8, 8).reshape(1, 64)
_C = torch.arange(8).view(1, 8).expand(8, 8).reshape(1, 64)

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (zero padded). x: (B,64)
    B = x.shape[0]
    p = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)).reshape(B, 100)
    d = torch.randint(0, 3, (B, 2), generator=gen)
    return p.gather(1, (d[:, :1] + _R) * 10 + d[:, 1:] + _C)

def patch_mask(B, n_drop, gen):
    # (B,64) mask with n_drop of the 16 2x2 patches zeroed; also returns the (B,16) keep matrix
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    return up(keep), keep

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def view(img, mask):
    return torch.cat([img * mask, mask], 1)

def set_lr(opt, base, frac):
    lr = base * min(1.0, frac / 0.03 + 0.02) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

_P = F.pad(torch.arange(64).float().view(1, 1, 8, 8) + 1, (1, 1, 1, 1)).reshape(100).long()  # 0 = outside
_ORBIT = torch.stack([_P[((dy + _R) * 10 + dx + _C).view(64)] for dy in range(3) for dx in range(3)])  # (9,64)

def orbit(v):
    # v: (B,128) = [img*mask, mask] -> (B*9,128): all 9 one-pixel shifts of image and mask together
    B = v.shape[0]
    p = torch.cat([torch.zeros(B, 2, 1), v.view(B, 2, 64)], 2)          # index 0 = zero padding
    return p[:, :, _ORBIT].permute(0, 2, 1, 3).reshape(B * 9, 128)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 192), nn.GELU(), nn.Linear(192, 192), nn.GELU(), nn.Linear(192, EMB_DIM))
    def forward(self, v):
        return self.net(orbit(v)).view(v.shape[0], 9, EMB_DIM).mean(1)   # Reynolds average over the shift orbit

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.82; B = 96
    ones = torch.ones(B, 64)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        ma, keep = patch_mask(B, 8, gen); mb = up(1 - keep)             # complementary halves
        z = enc(torch.cat([view(b, ma), view(b, mb), view(b, ones)]))
        za, zb, zf = z[:B], z[B:2 * B], z[2 * B:]
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za) \
                  + F.mse_loss(pred(za), zf) + F.mse_loss(pred(zb), zf)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zf) + 0.5 * sigreg(za) + 0.5 * sigreg(zb))
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode
