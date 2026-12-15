# IDEA: Borrow ensemble averaging from signal processing: each step makes 4 views at mixed mask ratios and every view predicts the detached centroid embedding of all views (a low-variance target), and encode() returns the learned encoder's embedding averaged over the 9 one-pixel shifts, removing the train/test mismatch of a single clean pass.
# TAGS: views, objective, masking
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

def shift_imgs(x, gen, shifts=None):
    # x: (B,64). Per-sample random shift by up to 1 pixel. Returns (B,64) and shift codes (B,2) in {-1,0,1}.
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    if shifts is None:
        shifts = torch.randint(0, 3, (B, 2), generator=gen)
    crops = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 0)
    code = shifts[:, 0] * 3 + shifts[:, 1]
    return crops[code, torch.arange(B)], (shifts - 1).float()

def patch_mask(B, n_drop, gen):
    # drop n_drop of 16 2x2 patches per sample (vectorised)
    r = torch.rand(B, 16, generator=gen)
    keep = (r.argsort(1).argsort(1) >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def make_view(x, gen, n_drop=4):
    img, sh = shift_imgs(x, gen)
    mask = patch_mask(x.shape[0], n_drop, gen)
    return torch.cat([img * mask, mask], 1), sh

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean(x): return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.95 + 0.05)
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); steps = 0
    T = time_budget_s * 0.82; B = 128; drops = [0, 2, 5, 8]      # one unmasked "global" view, three masked ones
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, el / T)
        b = Xt[torch.randint(0, N, (B,), generator=gen)]
        v = torch.cat([make_view(b, gen, d)[0] for d in drops], 0)
        z = enc(v)                                        # (4B, 16)
        zv = z.view(len(drops), B, EMB_DIM)
        w = torch.tensor([2.0, 1.0, 1.0, 0.5]).view(-1, 1, 1)   # cleaner views count more in the centroid
        cen = ((zv * w).sum(0) / w.sum()).detach()
        loss_pred = F.mse_loss(pred(z).view_as(zv), cen.expand_as(zv)) + 0.5 * F.mse_loss(zv, cen.expand_as(zv))
        loss_reg = sum(sigreg(zv[i]) for i in range(len(drops))) / len(drops)
        loss = (1 - lam) * loss_pred + lam * loss_reg
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32)); M = x.shape[0]; out = 0
            for dy in range(3):
                for dx in range(3):
                    sh = torch.tensor([[dy, dx]]).expand(M, 2)
                    out = out + enc(clean(shift_imgs(x, None, sh)[0]))
            return (out / 9).numpy()
    return encode
