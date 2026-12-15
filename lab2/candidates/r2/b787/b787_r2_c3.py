# IDEA: Clean-target JEPA with heterogeneous context corruptions: besides patch-masked views, a blurred low-resolution view (2x2 average-pooled) and a sparse pixel-dropout view each predict the clean full-image embedding, through a predictor told which corruption it sees. Predicting fine latents from coarse global shape pushes the 16 dims towards shape-level (class) structure rather than stroke detail that patch masking alone rewards.
# TAGS: views, masking, predictor, objective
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

def shift_batch(x, gen, d=None):
    # per-sample shift by up to 1 pixel (vectorised). x (B,64) -> (B,64)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    if d is None: d = torch.randint(0, 3, (B, 2), generator=gen)
    ar = torch.arange(8)
    rows = (d[:, 1:2] + ar).view(B, 8, 1).expand(B, 8, 8)
    cols = (d[:, 0:1] + ar).view(B, 1, 8).expand(B, 8, 8)
    return img[torch.arange(B).view(B, 1, 1), rows, cols].reshape(B, 64)

def patch_mask(B, lo, hi, gen):
    # per-sample drop of lo..hi of the 16 2x2 patches. returns pixel mask (B,64)
    r = torch.rand(B, 16, generator=gen)
    n_drop = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (r.argsort(1).argsort(1) >= n_drop).float()
    return keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)

def clean(x): return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def cos_lr(opt, base, frac):
    lr = base * min(1.0, frac / 0.03) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def lowres(img):
    # 2x2 average pool then nearest upsample: coarse global shape only
    B = img.shape[0]
    p = F.avg_pool2d(img.view(B, 1, 8, 8), 2)
    return p.repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM + 3, 96), nn.GELU(), nn.Linear(96, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; t0 = time.time()
    T = time_budget_s * 0.78; B = 256
    eye = torch.eye(3)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        cos_lr(opt, 2e-3, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        zt = enc(clean(b))                                   # target: clean full image (what encode() sees)
        reg = sigreg(zt); loss_pred = 0.0
        ctxs = []
        img = shift_batch(b, gen); m = patch_mask(B, 3, 8, gen)
        ctxs.append((torch.cat([img * m, m], 1), 0))         # patch-masked, shifted
        img = shift_batch(b, gen)
        ctxs.append((torch.cat([lowres(img), torch.full_like(img, 0.5)], 1), 1))   # blurred, flagged by 0.5 mask channel
        img = shift_batch(b, gen)
        pm = (torch.rand(B, 64, generator=gen) > 0.35).float()
        ctxs.append((torch.cat([img * pm, pm], 1), 2))       # sparse pixel dropout
        for v, k in ctxs:
            zc = enc(v)
            p = pred(torch.cat([zc, eye[k].expand(B, 3)], 1))
            loss_pred = loss_pred + F.mse_loss(p, zt)
            reg = reg + 0.5 * sigreg(zc)
        loss = (1 - lam) * loss_pred / 3 + lam * reg / 2.5
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean(x)).numpy()
    return encode
