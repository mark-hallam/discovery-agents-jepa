# IDEA: Question the assumption that embeddings should be an isotropic Gaussian: digit classes are clusters, and a Gaussian target fights multimodality. Replace SIGReg with a second-moment-only constraint (mean 0, covariance = identity), which still prevents collapse but leaves higher moments free so the 16 dimensions can form tight class clusters that a 10-shot linear probe can separate.
# TAGS: regularizer, objective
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

def patch_mask(B, n_drop, gen):
    # (B,1,8,8) mask, 1 = visible; drops n_drop of the 16 2x2 patches per sample (vectorised)
    order = torch.rand(B, 16, generator=gen).argsort(1)
    keep = torch.ones(B, 16); keep.scatter_(1, order[:, :n_drop], 0.0)
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)

def shift_each(img, gen):
    # img: (B,C,8,8); independent shift of up to 1 pixel per sample, zero fill
    B = img.shape[0]
    p = F.pad(img, (1, 1, 1, 1))
    s = torch.randint(0, 9, (B,), generator=gen)
    out = torch.empty_like(img)
    for k in range(9):
        m = s == k
        if m.any():
            dy, dx = divmod(k, 3)
            out[m] = p[m][:, :, dy:dy + 8, dx:dx + 8]
    return out

def moment2_reg(z):
    # anti-collapse using only first and second moments; shape of the distribution is left free
    mu = z.mean(0)
    zc = z - mu
    C = zc.T @ zc / (z.shape[0] - 1)
    I = torch.eye(z.shape[1])
    return ((C - I) ** 2).sum() / z.shape[1] + (mu ** 2).mean()

def make_view(x, gen, n_drop=4):
    B = x.shape[0]
    img = shift_each(x.view(B, 1, 8, 8), gen)
    mask = patch_mask(B, n_drop, gen)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X).float(); t0 = time.time(); B = 512; train_s = time_budget_s * 0.82
    while True:
        frac = (time.time() - t0) / train_s
        if frac >= 1: break
        for g in opt.param_groups: g['lr'] = 1e-3 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = loss_pred + 1.0 * (moment2_reg(za) + moment2_reg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode
