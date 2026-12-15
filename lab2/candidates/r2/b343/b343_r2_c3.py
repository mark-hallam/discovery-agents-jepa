# IDEA: Rich latent target: besides predicting the clean image's 16-d embedding, a second predictor must recover, from the masked context's 16-d embedding alone, the 256-d (layer-normalised) hidden representation of an EMA target encoder applied to the clean image. This pushes the bottleneck to carry more of the image's latent content (information-preserving, like PCA) instead of only the few invariant factors the 16-d match needs.
# TAGS: objective, target-encoder, predictor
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

def shift_all(x):
    # all 9 one-pixel shifts of a batch: (9, B, 64)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 0)

def shift(x, gen):
    # per-sample random shift by up to 1 pixel
    B = x.shape[0]
    idx = torch.randint(0, 9, (B,), generator=gen)
    return shift_all(x)[idx, torch.arange(B)]

def patch_mask(B, n_drop, gen):
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    keep = (rank >= n_drop.view(B, 1)).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def make_view(x, gen, n_drop=4):
    B = x.shape[0]
    img = shift(x, gen); mask = patch_mask(B, n_drop, gen)
    return torch.cat([img * mask, mask], 1)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        self.head = nn.Linear(256, EMB_DIM)
    def forward(self, v, hidden=False):
        h = self.body(v); z = self.head(h)
        return (z, h) if hidden else z

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = Encoder(); tgt.load_state_dict(enc.state_dict())
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    pred_h = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, 256))
    params = list(enc.parameters()) + list(pred.parameters()) + list(pred_h.parameters())
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; beta = 0.3; T = time_budget_s * 0.8; B = 256
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 2e-3, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        vt = make_view(b, gen, 0)                            # clean target (shift only)
        zt = enc(vt)
        with torch.no_grad():
            _, ht = tgt(vt, hidden=True)
            ht = F.layer_norm(ht, (256,))
        zc1 = enc(make_view(b, gen, torch.randint(4, 11, (B,), generator=gen)))
        zc2 = enc(make_view(b, gen, torch.randint(4, 11, (B,), generator=gen)))
        loss_pred = (F.mse_loss(pred(zc1), zt) + F.mse_loss(pred(zc2), zt)) / 2
        loss_rich = (F.mse_loss(pred_h(zc1), ht) + F.mse_loss(pred_h(zc2), ht) + F.mse_loss(pred_h(zt), ht)) / 3
        loss = (1 - lam) * (loss_pred + beta * loss_rich) + lam * (2 * sigreg(zt) + sigreg(zc1) + sigreg(zc2)) / 4
        opt.zero_grad(); loss.backward(); opt.step()
        m = 0.99 + 0.009 * min(1.0, frac)
        with torch.no_grad():
            for pt, po in zip(tgt.parameters(), enc.parameters()): pt.mul_(m).add_(po, alpha=1 - m)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
