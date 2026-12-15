# IDEA: Question the assumption that the encoder should be a plain pixel MLP. Use a tiny convolutional encoder (weight sharing + local receptive fields, the translation-equivariance prior from vision) with a learned linear skip path from pixels to the 16-d latent, so the JEPA starts from a linear-feature solution (where PCA-16 lives) and only adds nonlinear shape features on top; masked, shifted contexts predict the clean-image latent.
# TAGS: architecture, views, objective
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

def make_view(x, gen, max_drop=7):
    # per-sample shift by up to 1 pixel, then drop 0..max_drop of 16 2x2 patches (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    sh = img.unfold(2, 8, 1).unfold(3, 8, 1).reshape(B, 9, 64)
    img = sh[torch.arange(B), torch.randint(0, 9, (B,), generator=gen)]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(2, max_drop + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def clean(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    # input v = [masked pixels (64), mask (64)] -> 2-channel 8x8 image
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(2, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.fc = nn.Sequential(nn.Linear(32 * 16, 192), nn.GELU(), nn.Linear(192, EMB_DIM))
        self.skip = nn.Linear(128, EMB_DIM)
    def forward(self, v):
        B = v.shape[0]
        h = v.view(B, 2, 8, 8)
        h = F.gelu(self.c1(h))
        h = F.gelu(self.c2(h)).reshape(B, -1)              # 32 x 4 x 4
        return self.fc(h) + self.skip(v)

def set_lr(opt, frac, base=1.5e-3):
    lr = base * min(1.0, frac / 0.03) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1.5e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; t0 = time.time(); budget = time_budget_s * 0.8
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (192,), generator=gen)]
        zt = enc(clean(b))                                  # target: clean latent (test-time input)
        za = enc(make_view(b, gen)); zb = enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt)
        loss_reg = sigreg(zt) + 0.25 * (sigreg(za) + sigreg(zb))
        loss = (1 - lam) * loss_pred + lam * loss_reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return torch.cat([enc(clean(x[i:i + 1024])) for i in range(0, len(x), 1024)], 0).numpy()
    return encode
