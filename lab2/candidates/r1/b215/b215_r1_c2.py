# IDEA: I-JEPA-style local latent prediction: from the 16-d embedding of a masked image plus a position code, the predictor must predict the latents (from a jointly learned small patch encoder, SIGReg-regularised) of all nine 4x4 patches of the full image. This forces the global embedding to retain spatially resolved content instead of only augmentation-invariant features, with no pixel loss.
# TAGS: objective, predictor, architecture, masking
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
    # per-sample random shift by up to 1 pixel (vectorised over the 9 offsets)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    out = torch.empty(B, 1, 8, 8)
    k = torch.randint(0, 9, (B,), generator=gen)
    for j in range(9):
        m = k == j
        if m.any():
            dy, dx = j // 3, j % 3
            out[m] = img[m][:, :, dy:dy + 8, dx:dx + 8]
    return out

def patch_mask(B, n_drop, gen):
    # drop n_drop of 16 2x2 patches per sample (vectorised); returns (B,1,8,8) keep mask
    r = torch.rand(B, 16, generator=gen)
    keep = (r.argsort(1).argsort(1) >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)

def make_view(x, gen, n_drop=4):
    B = x.shape[0]
    img = shift(x, gen); mask = patch_mask(B, n_drop, gen); img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    lr = base * min(1.0, frac / 0.05 + 0.02) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.98 + 0.02)
    for g in opt.param_groups: g["lr"] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

PD = 8  # patch latent dim

def patches(x):
    # (B,64) -> (B, 9, 16): overlapping 4x4 patches, stride 2
    B = x.shape[0]
    return F.unfold(x.view(B, 1, 8, 8), kernel_size=4, stride=2).transpose(1, 2)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    penc = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, PD))          # target patch encoder
    pos = nn.Parameter(torch.randn(9, 32) * 0.5)
    ppred = nn.Sequential(nn.Linear(EMB_DIM + 32, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, PD))
    gpred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    params = list(enc.parameters()) + list(penc.parameters()) + [pos] + list(ppred.parameters()) + list(gpred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85; B = 256
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        # context: masked, UNSHIFTED image (positions must stay aligned with target patches)
        mask = patch_mask(B, int(torch.randint(4, 10, (1,), generator=gen)), gen).reshape(B, 64)
        za = enc(torch.cat([b * mask, mask], 1))
        zc = enc(clean_view(b))
        tgt = penc(patches(b))                                                     # (B, 9, PD) latent targets
        inp = torch.cat([za.unsqueeze(1).expand(B, 9, EMB_DIM), pos.unsqueeze(0).expand(B, 9, 32)], 2)
        loss_local = F.mse_loss(ppred(inp), tgt)
        loss_glob = F.mse_loss(gpred(za), zc)                                      # global latent prediction masked -> clean
        reg = (sigreg(za) + sigreg(zc)) / 2 + sigreg(tgt.reshape(B * 9, PD)) / 9   # /9: sigreg scales with N
        loss = (1 - lam) * (loss_local + 0.5 * loss_glob) + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
