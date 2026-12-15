# IDEA: Neighbour latent prediction: besides predicting the other view of the same image, the predictor also predicts the mean embedding of the other views of the image's k nearest batch neighbours (found in the current latent space, after a warm-up). This uses the unlabeled set's cluster structure to tighten same-digit groups, which is what a 10-labels-per-class probe needs.
# TAGS: objective, data-use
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
    allv = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)  # (9,B,8,8)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return allv[idx, torch.arange(B)]                      # (B,8,8)

def patch_mask(B, n_drop, gen):
    # n_drop: int or (B,) tensor; drops that many of the 16 2x2 patches per sample (vectorised)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    keep = (rank >= n_drop.view(B, 1)).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)

def make_view(x, gen, n_drop=4):
    B = x.shape[0]
    img = shift(x, gen); mask = patch_mask(B, n_drop, gen)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85; B = 512; K = 4
    eye = torch.eye(B, dtype=torch.bool)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        b = Xt[torch.randperm(len(Xt), generator=gen)[:B]]       # distinct images, so neighbours are other images
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, zb) + F.mse_loss(pb, za)
        w = 0.5 * min(1.0, max(0.0, (frac - 0.25) / 0.25))       # neighbour term ramps in after warm-up
        if w > 0:
            with torch.no_grad():
                m = F.normalize((za + zb) / 2, dim=1)
                sim = (m @ m.T).masked_fill(eye, -2.0)
                nn_idx = sim.topk(K, dim=1).indices              # (B,K)
                ta, tb = za[nn_idx].mean(1), zb[nn_idx].mean(1)  # neighbour-mean latent targets (detached)
            loss_pred = loss_pred + w * (F.mse_loss(pa, tb) + F.mse_loss(pb, ta))
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
