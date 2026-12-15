# IDEA: Asymmetric masked-to-clean prediction: three heavily masked context views (4-9 of 16 patches dropped) each predict the embedding of a clean, differently shifted full image, which is exactly what encode() sees at test time; no step cap, cosine LR, and a Polyak-averaged encoder is returned.
# TAGS: views, masking, optimisation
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

def shift_bank(Xt):
    # all 9 one-pixel shifts of every image: (9, N, 64). Pure augmentation, nothing fitted.
    img = F.pad(Xt.view(-1, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, :, dy:dy + 8, dx:dx + 8].reshape(-1, 64) for dy in range(3) for dx in range(3)])

def rand_shift(bank, idx):
    return bank[torch.randint(0, 9, (len(idx),)), idx]

def patch_keep(B, n_drop_lo, n_drop_hi):
    # (B,16) 0/1 keep vector over the 4x4 grid of 2x2 patches; per-sample number of dropped patches
    rank = torch.rand(B, 16).argsort(1).argsort(1)
    n_drop = torch.randint(n_drop_lo, n_drop_hi + 1, (B, 1))
    return (rank >= n_drop).float()

def to_pix(keep):
    return keep.view(-1, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(-1, 64)

def view(img, keep=None):
    m = torch.ones_like(img) if keep is None else to_pix(keep)
    return torch.cat([img * m, m], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode

def set_lr(opt, base, frac):
    lr = base * min(1.0, frac / 0.05) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.95 + 0.05)
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed)
    enc = Encoder(); avg = Encoder(); avg.load_state_dict(enc.state_dict())
    pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    bank = shift_bank(torch.from_numpy(X)); N = bank.shape[1]
    lam = 0.05; K = 3; B = 256; t0 = time.time(); T = time_budget_s * 0.85; steps = 0
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, 2e-3, el / T)
        idx = torch.randint(0, N, (B,))
        zt = enc(view(rand_shift(bank, idx)))                      # clean target view
        ctx = torch.cat([view(rand_shift(bank, idx), patch_keep(B, 4, 9)) for _ in range(K)])
        zc = enc(ctx)
        loss_pred = F.mse_loss(pred(zc), zt.repeat(K, 1))
        reg = 0.5 * sigreg(zt) + 0.5 * sum(sigreg(c) for c in zc.chunk(K)) / K
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        d = min(0.995, (1 + steps) / (10 + steps))
        with torch.no_grad():
            for pa, p in zip(avg.parameters(), enc.parameters()): pa.mul_(d).add_(p, alpha=1 - d)
    return make_encode(avg)
