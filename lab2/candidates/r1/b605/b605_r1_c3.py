# IDEA: Convolutional encoder with an I-JEPA-style asymmetric task: the masked, shifted context view predicts the embedding of the clean (unmasked, differently shifted) target view, and SIGReg is applied to the clean-view embeddings. The conv stem gives a translation prior for tiny 8x8 images and the clean target matches what encode() sees at test time (baseline never trains on unmasked inputs).
# TAGS: architecture, masking, objective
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

_AR8 = torch.arange(8)

def shift_batch(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    rows = (dy[:, None] + _AR8)[:, :, None]; cols = (dx[:, None] + _AR8)[:, None, :]
    return img[torch.arange(B)[:, None, None], rows, cols]          # (B, 8, 8)

def mask_batch(img, gen, n_drop=4):
    # drop n_drop of 16 2x2 patches per sample (vectorised); returns (B,128) = [masked pixels, mask]
    B = img.shape[0]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_input(x):
    return torch.cat([x.reshape(x.shape[0], 64), torch.ones(x.shape[0], 64)], 1)

def set_lr(opt, frac, base=2e-3, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_input(x)).numpy()
    return encode

class Encoder(nn.Module):
    # input (B,128) = [pixels, mask] -> 2-channel 8x8 image -> small CNN -> 16-d
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(2, 24, 3, padding=1); self.c2 = nn.Conv2d(24, 48, 3, padding=1)
        self.fc = nn.Sequential(nn.Linear(48 * 4 * 4, 192), nn.GELU(), nn.Linear(192, EMB_DIM))
    def forward(self, v):
        h = v.view(-1, 2, 8, 8)
        h = F.gelu(self.c1(h))
        h = F.avg_pool2d(F.gelu(self.c2(h)), 2)
        return self.fc(h.flatten(1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; t0 = time.time(); B = 128
    T = time_budget_s * 0.80
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, el / T)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        # two masked context views (6 of 16 patches dropped) and one clean target view, all independently shifted
        ctx = torch.cat([mask_batch(shift_batch(b, gen), gen, n_drop=6), mask_batch(shift_batch(b, gen), gen, n_drop=6)], 0)
        tgt_in = clean_input(shift_batch(b, gen))
        z = enc(torch.cat([ctx, tgt_in], 0))
        zc, zt = z[:2 * B], z[2 * B:]
        loss_pred = F.mse_loss(pred(zc), zt.repeat(2, 1))
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + 0.5 * sigreg(zc))
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
