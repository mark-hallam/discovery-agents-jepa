# IDEA: Question the assumption that the only valid prediction target is another view of the SAME image. After a warm-up, each view also predicts the latent of a view of a nearest-neighbour image (neighbours found in a periodically refreshed latent bank of all 1,300 images). Pulls same-class images together, which is what a 10-shot linear probe needs.
# TAGS: data-use, objective, views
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

def shift(x, gen, per_sample=True):
    # x: (B,64). Random shift by up to 1 pixel, independently per sample (vectorised).
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    allv = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 0)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return allv[idx, torch.arange(B)]

def patch_to_pix(keep):
    # keep: (B,16) patch-level 0/1 -> (B,64) pixel-level mask
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def rand_keep(B, n_drop, gen):
    # n_drop: int or (B,) tensor. Drop n_drop random 2x2 patches out of 16 per sample.
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (rank >= n_drop.unsqueeze(1)).float()

def as_input(img, keep):
    m = patch_to_pix(keep)
    return torch.cat([img * m, m], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g["lr"] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); B = 256; lim = time_budget_s * 0.85
    K = 3; nn_idx = None; steps = 0; last_refresh = -10 ** 9
    def view(x): return as_input(shift(x, gen), rand_keep(x.shape[0], 4, gen))
    while True:
        el = time.time() - t0
        if el >= lim: break
        frac = el / lim; set_lr(opt, frac)
        if frac > 0.25 and steps - last_refresh >= 100:              # refresh latent neighbour table
            with torch.no_grad():
                zb_ = F.normalize(enc(torch.cat([Xt, torch.ones_like(Xt)], 1)), dim=1)
                s = zb_ @ zb_.T; s.fill_diagonal_(-2.0)
                nn_idx = s.topk(K, dim=1).indices
            last_refresh = steps
        idx = torch.randint(0, N, (B,), generator=gen); b = Xt[idx]
        za, zb = enc(view(b)), enc(view(b))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        reg = (sigreg(za) + sigreg(zb)) / 2
        if nn_idx is not None:
            w = min(1.0, (frac - 0.25) / 0.25)                       # ramp the cross-image term in
            pick = nn_idx[idx, torch.randint(0, K, (B,), generator=gen)]
            zn = enc(view(Xt[pick]))
            loss_pred = loss_pred + w * (F.mse_loss(pred(za), zn) + F.mse_loss(pred(zn), za)) / 2
            reg = (2 * reg + sigreg(zn)) / 3
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    return make_encode(enc)
