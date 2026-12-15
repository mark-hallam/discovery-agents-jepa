# IDEA: Question the assumption that embeddings should be an isotropic Gaussian: replace SIGReg with a rate-distortion tool (maximise the total coding rate log det(I + a Z'Z) of unit-norm embeddings, as in MCR2), which only forbids collapse and leaves cluster structure free, while four views each predict the stop-gradient mean latent of the other views.
# TAGS: regularizer, objective, views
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

_AR = torch.arange(8)

def make_view(x, gen, n_drop=4, shift=True):
    # x: (B, 64). Per-sample random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches (vectorised).
    B = x.shape[0]
    img = x.view(B, 8, 8)
    if shift:
        img = F.pad(img, (1, 1, 1, 1))
        d = torch.randint(0, 3, (B, 2), generator=gen)
        ry = d[:, 0:1] + _AR; rx = d[:, 1:2] + _AR
        img = img[torch.arange(B)[:, None, None], ry[:, :, None], rx[:, None, :]]
    if n_drop > 0:
        rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
        keep = (rank >= n_drop).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, base, prog, warm=0.05):
    lr = base * (prog / warm if prog < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (prog - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp).astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def coding_rate(z, eps2=0.2):
    # total coding rate of the batch (information theory / lossy compression); z rows unit norm
    n, d = z.shape
    return 0.5 * torch.logdet(torch.eye(d) + (d / (n * eps2)) * (z.T @ z))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); t0 = time.time(); T = time_budget_s * 0.85
    B, K, gamma = 256, 4, 0.02
    while True:
        prog = (time.time() - t0) / T
        if prog >= 1: break
        set_lr(opt, 1e-3, prog)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        zs = [F.normalize(enc(make_view(b, gen)), dim=1) for _ in range(K)]
        tot = torch.stack(zs).sum(0)
        loss_pred = 0.0; rate = 0.0
        for z in zs:
            target = F.normalize((tot - z).detach(), dim=1)        # mean latent of the OTHER views
            p = F.normalize(pred(z), dim=1)
            loss_pred = loss_pred + (2 - 2 * (p * target).sum(1)).mean() + 0.5 * (2 - 2 * (z * target).sum(1)).mean()
            rate = rate + coding_rate(z)
        loss = loss_pred / K - gamma * rate / K
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp).astype(np.float32))
            return F.normalize(enc(clean_view(x)), dim=1).numpy()
    return encode
