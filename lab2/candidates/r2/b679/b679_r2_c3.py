# IDEA: Drop the assumption that masking + 1-px shift is the right nuisance and that an embedding is one forward pass: context views get handwriting-style nuisances from document-image analysis (elastic distortion a la Simard, stroke thickening/thinning by grey-scale morphology) and predict the clean-image embedding; encode() then averages embeddings over the 9 one-pixel shifts (test-time ensembling, variance reduction), which the clean targets are trained to support.
# TAGS: views, masking, objective, other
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

def all_shifts(x):
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 0)

def shift(x, gen, p=1.0):
    B = x.shape[0]
    s = torch.randint(0, 9, (B,), generator=gen)
    s = torch.where(torch.rand(B, generator=gen) < p, s, torch.full((B,), 4))   # 4 = no shift
    return all_shifts(x)[s, torch.arange(B)]

def elastic(x, gen, amp=0.12):
    # smooth random displacement field (coarse 3x3 noise, bilinearly upsampled), applied with grid_sample
    B = x.shape[0]; img = x.view(B, 1, 8, 8)
    base = F.affine_grid(torch.eye(2, 3).unsqueeze(0).expand(B, 2, 3), (B, 1, 8, 8), align_corners=False)
    disp = F.interpolate(torch.randn(B, 2, 3, 3, generator=gen) * amp, size=(8, 8), mode='bilinear', align_corners=True)
    return F.grid_sample(img, base + disp.permute(0, 2, 3, 1), align_corners=False, padding_mode='zeros').view(B, 64)

def thickness(x, gen):
    # grey-scale morphology: blend toward dilation (s>0) or erosion (s<0)
    B = x.shape[0]; img = x.view(B, 1, 8, 8)
    dil = F.max_pool2d(img, 3, 1, 1).view(B, 64); ero = -F.max_pool2d(-img, 3, 1, 1).view(B, 64)
    s = torch.rand(B, 1, generator=gen) - 0.5
    return torch.where(s > 0, x + s * (dil - x), x + (-s) * (ero - x))

def view(x, gen, n_drop):
    B = x.shape[0]
    v = shift(thickness(elastic(x, gen), gen), gen)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop[:, None]).float()
    m = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([v.clamp(0, 1) * m, m], 1)

def full(x): return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, base, frac):
    lr = base * (0.5 * (1 + math.cos(math.pi * min(1.0, frac))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.8; B = 256; K = 3
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, 2e-3, el / T)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        zt = enc(full(shift(b, gen, p=0.3)))                      # clean (unmasked, undistorted) target
        bb = b.repeat(K, 1)
        zc = enc(view(bb, gen, torch.randint(2, 7, (K * B,), generator=gen)))
        loss_pred = F.mse_loss(pred(zc), zt.repeat(K, 1))
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + 0.5 * sigreg(zc))
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            S = all_shifts(x)                                      # (9, M, 64)
            zs = enc(full(S.reshape(-1, 64))).view(9, len(x), EMB_DIM)
            return (0.5 * zs[4] + 0.5 * zs.mean(0)).numpy()        # centre view + shift ensemble
    return encode
