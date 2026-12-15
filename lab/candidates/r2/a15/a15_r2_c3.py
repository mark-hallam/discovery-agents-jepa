# IDEA: Make the views do real JEPA work instead of near-duplicate invariance: split each shifted image into a context region (10 patches) and its complement (6 patches); a mask-conditioned predictor (gets a 16-d 'which patches to predict' code) predicts the complement's latent from the context's, the context's from the complement's, and the clean whole-image latent from the context (code = all ones), so the whole-image embedding used at encode time is trained as the sum of its parts.
# TAGS: masking, predictor, objective, views
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
try:
    import torch._dynamo  # optimizer.step() lazily imports this (~1 s); pay it at load time
except Exception:
    pass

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

_R = torch.arange(8)

def shift(x, dx, dy):
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)).reshape(B, 100)
    idx = (dy[:, None, None] + _R[None, :, None]) * 10 + dx[:, None, None] + _R[None, None, :]
    return torch.gather(img, 1, idx.reshape(B, 64))

def make_view(x, gen, n_drop):
    # Vectorised: per-image random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches per image.
    B = x.shape[0]
    img = shift(x, torch.randint(0, 3, (B,), generator=gen), torch.randint(0, 3, (B,), generator=gen))
    keep = torch.ones(B, 16)
    if n_drop > 0:
        drop = torch.rand(B, 16, generator=gen).argsort(1)[:, :n_drop]
        keep.scatter_(1, drop, 0.0)
    m = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * m, m], 1)

def region(img, keep):
    # img: (B,64) already shifted; keep: (B,16) patch indicator -> encoder input (B,128)
    B = img.shape[0]
    m = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * m, m], 1)

def complementary_views(x, gen, n_tgt=6):
    # Same per-image shift for both regions; context = 16 - n_tgt patches, target = the other n_tgt.
    B = x.shape[0]
    img = shift(x, torch.randint(0, 3, (B,), generator=gen), torch.randint(0, 3, (B,), generator=gen))
    tgt = torch.zeros(B, 16)
    tgt.scatter_(1, torch.rand(B, 16, generator=gen).argsort(1)[:, :n_tgt], 1.0)
    ctx = 1.0 - tgt
    return region(img, ctx), region(img, tgt), ctx, tgt

class Predictor(nn.Module):
    # Predicts the latent of the region named by a 16-d patch code q from a source latent z.
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, z, q): return self.net(torch.cat([z, q], 1))

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = Predictor()
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    ema = Encoder(); ema.load_state_dict(enc.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)); lam = 0.05; steps = 0
    budget = time_budget_s * 0.8; base_lr = 1e-3; warm = 0.05; dt_step = 0.0
    while True:
        el = time.time() - t0; frac = el / budget
        if frac >= 1 or el + 2 * dt_step > budget: break
        ts = time.time()
        lr = base_lr * (frac / warm if frac < warm else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (frac - warm) / (1 - warm))))
        for g in opt.param_groups: g['lr'] = max(lr, 1e-5)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        vc, vt, qc, qt = complementary_views(b, gen)
        zc, zt, zf = enc(vc), enc(vt), enc(make_view(b, gen, 0))   # zf: clean whole image (own shift), like encode()
        ones = torch.ones_like(qc)
        loss_pred = (F.mse_loss(pred(zc, qt), zt) + F.mse_loss(pred(zt, qc), zc)
                     + F.mse_loss(pred(zc, ones), zf) + F.mse_loss(pred(zf, qc), zc)) / 2
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + sigreg(zt) + sigreg(zf)) / 3
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 5.0); opt.step(); steps += 1
        d = min(0.995, (1 + steps) / (10 + steps))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), enc.parameters()): pe.mul_(d).add_(pm, alpha=1 - d)
        dt_step = max(0.9 * dt_step, time.time() - ts)
    enc = ema; enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32)); B = x.shape[0]; ones = torch.ones_like(x)
            z = enc(torch.cat([x, ones], 1))
            return np.nan_to_num(z.numpy())
    return encode
