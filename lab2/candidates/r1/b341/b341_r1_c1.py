# IDEA: Drop the assumption that both views must be corrupted and that invariance is symmetric: the target is the encoder's embedding of the CLEAN image, predicted from two heavily masked/shifted contexts; SIGReg is applied to the clean embeddings, so the probed (clean) distribution is the one trained and regularised.
# TAGS: views, masking, objective
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def shift_batch(x, gen, max_shift=1):
    # per-sample random shift (vectorised). returns shifted (B,64) and shift ids (B,2) in [0, 2*max_shift]
    B = x.shape[0]; m = max_shift
    img = F.pad(x.view(B, 1, 8, 8), (m, m, m, m))
    d = torch.randint(0, 2 * m + 1, (B, 2), generator=gen)
    base = torch.arange(8)
    rows = (d[:, 1:2] + base).view(B, 8, 1).expand(B, 8, 8)
    cols = (d[:, 0:1] + base).view(B, 1, 8).expand(B, 8, 8)
    out = img[torch.arange(B).view(B, 1, 1), 0, rows, cols]
    return out.reshape(B, 64), d

def patch_mask(B, gen, n_drop=4):
    # (B,64) binary mask dropping n_drop of 16 2x2 patches, vectorised
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def clean_input(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; t0 = time.time(); steps = 0
    budget = time_budget_s * 0.85
    while time.time() - t0 < budget:
        frac = (time.time() - t0) / budget
        for g in opt.param_groups: g['lr'] = 1e-3 * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac)))
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        B = b.shape[0]
        zc = enc(clean_input(b))                      # clean target, gradients flow (LeJEPA: no stop-grad)
        loss_pred = 0.0; zs = []
        for _ in range(2):
            s, _d = shift_batch(b, gen)
            n_drop = int(torch.randint(4, 11, (1,), generator=gen))   # 25%..62% of patches hidden
            m = patch_mask(B, gen, n_drop)
            zv = enc(torch.cat([s * m, m], 1)); zs.append(zv)
            loss_pred = loss_pred + F.mse_loss(pred(zv), zc)
        reg = sigreg(zc) + 0.25 * (sigreg(zs[0]) + sigreg(zs[1]))
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_input(x)).numpy()
    return encode
