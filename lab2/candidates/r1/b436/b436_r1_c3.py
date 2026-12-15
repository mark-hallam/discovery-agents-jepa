# IDEA: Question the isotropic-Gaussian target itself: a Gaussian marginal forbids the clustered, multimodal latent a few-shot linear probe wants. Replace SIGReg with the coding-rate term from rate-distortion theory (MCR2): embeddings live on the unit sphere, the predictor minimises cosine distance to the other view's latent, and collapse is prevented by maximising logdet(I + d/(n eps^2) Z'Z), which only demands that the latent span all 16 directions and leaves it free to form clusters.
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

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    d = torch.randint(0, 3, (B, 2), generator=gen)
    ar = torch.arange(8)
    rows = (d[:, 0:1] + ar)[:, :, None]; cols = (d[:, 1:2] + ar)[:, None, :]
    return img[torch.arange(B)[:, None, None], rows, cols]            # (B, 8, 8)

def make_view(x, gen, n_drop=4):
    # shift, then drop n_drop of 16 2x2 patches; n_drop=0 gives a clean (shifted) view
    B = x.shape[0]
    img = shift(x, gen)
    if n_drop > 0:
        rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
        keep = (rank >= n_drop).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def coding_rate(z, eps2=0.5):
    n, d = z.shape
    return 0.5 * torch.logdet(torch.eye(d) + (d / (n * eps2)) * (z.t() @ z))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.1; t0 = time.time(); T = time_budget_s * 0.8
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        for g in opt.param_groups: g['lr'] = 1e-3 * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac)))
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za = F.normalize(enc(make_view(b, gen)), dim=1); zb = F.normalize(enc(make_view(b, gen)), dim=1)
        pa = F.normalize(pred(za), dim=1); pb = F.normalize(pred(zb), dim=1)
        loss_pred = (2 - 2 * (pa * zb).sum(1)).mean() + (2 - 2 * (pb * za).sum(1)).mean()
        loss = loss_pred - lam * (coding_rate(za) + coding_rate(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return (4.0 * F.normalize(enc(clean(x)), dim=1)).numpy()
    return encode
