# IDEA: Asymmetric context->target JEPA: masked, shifted context views predict the embedding of the clean, unshifted, unmasked image (the exact input form used at encode time), so the probed embedding is in-distribution and not degraded by masking noise; vectorised views + cosine LR give many more steps in the budget.
# TAGS: views, masking, objective, optimisation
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

def shift_batch(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised). returns (B,8,8) and shift (B,2) in {-1,0,1}
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    d = torch.randint(0, 3, (B, 2), generator=gen)
    ar = torch.arange(8)
    rows = (d[:, 1:2] + ar).view(B, 8, 1).expand(B, 8, 8)
    cols = (d[:, 0:1] + ar).view(B, 1, 8).expand(B, 8, 8)
    out = img[torch.arange(B).view(B, 1, 1), rows, cols]
    return out, (d - 1).float()

def patch_mask(B, n_drop, gen):
    # drop n_drop of 16 2x2 patches per sample (vectorised). returns keep16 (B,16), mask (B,8,8)
    r = torch.rand(B, 16, generator=gen)
    keep = (r.argsort(1).argsort(1) >= n_drop).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    return keep, mask

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; t0 = time.time(); steps = 0
    train_time = time_budget_s * 0.8
    B = 256
    while True:
        frac = (time.time() - t0) / train_time
        if frac >= 1.0: break
        lr = 2e-3 * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups: g['lr'] = lr
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        # target: clean full image, exactly as seen at encode time
        zt = enc(torch.cat([b, torch.ones_like(b)], 1))
        loss_pred = 0.0; reg = sigreg(zt)
        for _ in range(2):
            img, _d = shift_batch(b, gen)
            n_drop = int(torch.randint(3, 9, (1,), generator=gen))
            _k, mask = patch_mask(B, n_drop, gen)
            zc = enc(torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1))
            loss_pred = loss_pred + F.mse_loss(pred(zc), zt)
            reg = reg + 0.5 * sigreg(zc)
        loss = (1 - lam) * loss_pred / 2 + lam * reg / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
