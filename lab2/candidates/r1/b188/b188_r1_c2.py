# IDEA: Transformation-conditioned predictor: the predictor is told the relative shift between context and target view and which patches the target has masked, so the encoder no longer has to be invariant to shift/mask (invariance throws away stroke-position information the probe needs); it can stay equivariant and keep more image content in 16 dims.
# TAGS: predictor, views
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

def shift_imgs(x, gen):
    # per-sample random shift by up to 1 pixel. returns (B,64) and shifts (B,2) in {-1,0,1}
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    s = torch.randint(0, 3, (B, 2), generator=gen)
    out = torch.empty(B, 1, 8, 8)
    for dy in range(3):
        for dx in range(3):
            m = (s[:, 0] == dy) & (s[:, 1] == dx)
            if m.any(): out[m] = img[m][:, :, dy:dy + 8, dx:dx + 8]
    return out.reshape(B, 64), (s - 1).float()

def patch_mask(B, n_drop, gen):
    # drop n_drop of 16 2x2 patches per sample (vectorised). returns pixel mask (B,64), patch keep (B,16)
    keep = (torch.rand(B, 16, generator=gen).argsort(1) >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    return mask.reshape(B, 64), keep

def masked_view(x, gen, n_drop=4):
    img, s = shift_imgs(x, gen)
    mask, keep = patch_mask(x.shape[0], n_drop, gen)
    return torch.cat([img * mask, mask], 1), s, keep

def full_view(img):
    return torch.cat([img, torch.ones_like(img)], 1)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp).astype(np.float32))
            return enc(full_view(x)).numpy()
    return encode

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

class CondPred(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMB_DIM + 2 + 16, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, z, dshift, keep_t): return self.net(torch.cat([z, dshift, keep_t], 1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = CondPred()
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.8
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, 1e-3, el / T)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        va, sa, ka = masked_view(b, gen, 4); vb, sb, kb = masked_view(b, gen, 4)
        za, zb = enc(va), enc(vb)
        loss_pred = F.mse_loss(pred(za, sb - sa, kb), zb) + F.mse_loss(pred(zb, sa - sb, ka), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
