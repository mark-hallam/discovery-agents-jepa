# IDEA: Challenge the assumption that the probed code is a single forward pass of the clean image. Builds on the best round-1 candidate (disjoint complementary views + predictor told the target's patches and relative shift), adds full-but-shifted targets so shifted clean digits are in-distribution, then encode() averages the code over the 9 one-pixel shifts of each image, which cancels shift jitter and noise in a 10-shot probe.
# TAGS: views, objective, other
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

def shift_imgs(x, gen, max_shift=1):
    # per-sample random shift by up to max_shift pixels; returns (B,8,8) and shifts (B,2) in {-1,0,1}
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (max_shift,) * 4)
    d = torch.randint(0, 2 * max_shift + 1, (B, 2), generator=gen)
    rows = d[:, 0:1] + _AR; cols = d[:, 1:2] + _AR
    out = img[torch.arange(B)[:, None, None], rows[:, :, None], cols[:, None, :]]
    return out, (d - max_shift).float()

def patch_keep(B, lo, hi, gen):
    # (B,16) 0/1 keep mask over 2x2 patches; each sample drops a random number in [lo, hi] of patches
    ndrop = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    return (rank >= ndrop).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)

def view_from(img, keep):
    m = up(keep)
    return torch.cat([img.reshape(-1, 64) * m, m], 1)

def full_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def all_shifts(x):
    # the 9 one-pixel shifts of each clean image (zero padded), as full views; centre first
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    outs = [x]
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1: continue
            outs.append(img[:, dy:dy + 8, dx:dx + 8].reshape(B, 64))
    return outs

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            zs = [enc(full_view(v)) for v in all_shifts(x)]
            # shift-averaged code: centre counted twice, the 8 neighbours once
            z = (2 * zs[0] + sum(zs[1:])) / 10.0
            return z.numpy()
    return encode

def set_lr(opt, frac, base=1e-3, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    pred = nn.Sequential(nn.Linear(EMB_DIM + 16 + 2, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; t0 = time.time(); steps = 0
    limit = time_budget_s * 0.78
    while True:
        frac = (time.time() - t0) / limit
        if frac >= 1.0: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        B = b.shape[0]
        ic, sc = shift_imgs(b, gen); it, st = shift_imgs(b, gen)
        keep_c = patch_keep(B, 6, 10, gen); keep_t = 1 - keep_c       # disjoint patch sets
        z = enc(torch.cat([view_from(ic, keep_c), view_from(it, keep_t), full_view(b), full_view(it.reshape(B, 64))], 0))
        zc, zt, zf, zs = z[:B], z[B:2 * B], z[2 * B:3 * B], z[3 * B:]
        p_t = pred(torch.cat([zc, keep_t, st - sc], 1))                # context -> complementary part
        p_f = pred(torch.cat([zc, torch.ones(B, 16), -sc], 1))         # context -> full clean image
        p_c = pred(torch.cat([zt, keep_c, sc - st], 1))                # and the reverse direction
        p_s = pred(torch.cat([zc, torch.ones(B, 16), st - sc], 1))     # context -> full but shifted image
        loss_pred = (F.mse_loss(p_t, zt) + F.mse_loss(p_f, zf) + F.mse_loss(p_c, zc) + F.mse_loss(p_s, zs)) / 2.0
        reg = (sigreg(zc) + sigreg(zt) + sigreg(zf) + sigreg(zs)) / 4
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    return make_encode(enc)
