# IDEA: I-JEPA style target encoder plus mask-aware predictor: an EMA target encoder embeds the clean full image (exactly what is encoded at test time); the online encoder sees a heavily masked/shifted context view and a predictor, told which patches were hidden, predicts the target embedding. SIGReg on the online clean-image embedding prevents collapse and keeps the test-time representation spread out.
# TAGS: target-encoder, predictor, masking
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
    D = z.shape[1]
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A                                     # (N, n_dirs)
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t                      # (N, n_dirs, n_t)
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

def make_view(x, gen, n_drop=4):
    # Vectorised per-sample augmentation: random shift by up to 1 pixel (per sample, not per batch),
    # then drop n_drop of 16 2x2 patches (per sample).
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    sh = torch.stack([img[:, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)  # (9,B,8,8)
    idx = torch.randint(0, 9, (B,), generator=gen)
    img = sh[idx, torch.arange(B)]
    keep = torch.ones(B, 16)
    if n_drop > 0:
        drop = torch.rand(B, 16, generator=gen).argsort(1)[:, :n_drop]
        keep.scatter_(1, drop, 0.)
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

class Predictor(nn.Module):
    # conditioned on the 16-patch keep-mask of the context view
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, z, m): return self.net(torch.cat([z, m], 1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t_start = time.time()  # count setup (optimizer import can take seconds) against the budget
    import copy
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = Predictor()
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    params = list(enc.parameters()) + list(pred.parameters())
    base_lr = 1e-3
    opt = torch.optim.AdamW(params, lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = t_start; steps = 0
    T = time_budget_s * 0.85 - 0.3
    while True:
        el = time.time() - t0
        if el > T: break
        frac = el / T
        for g in opt.param_groups: g["lr"] = base_lr * min(1.0, steps / 50.0) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac)))
        mom = 0.99 + 0.009 * frac
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        n_drop = int(torch.randint(4, 9, (1,), generator=gen))
        va = make_view(b, gen, n_drop); vb = make_view(b, gen, n_drop)
        vc = clean_view(b)
        ma = va[:, 64:].view(-1, 4, 2, 4, 2)[:, :, 0, :, 0].reshape(-1, 16)
        mb = vb[:, 64:].view(-1, 4, 2, 4, 2)[:, :, 0, :, 0].reshape(-1, 16)
        Z = enc(torch.cat([va, vb, vc], 0)); za, zb, zc = Z[:256], Z[256:512], Z[512:]
        with torch.no_grad(): zt = tgt(vc)
        loss_pred = (F.mse_loss(pred(za, ma), zt) + F.mse_loss(pred(zb, mb), zt)) / 2
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + sigreg(za) + sigreg(zb)) / 3
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        with torch.no_grad():
            for pt, po in zip(tgt.parameters(), enc.parameters()): pt.mul_(mom).add_(po.detach(), alpha=1 - mom)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
