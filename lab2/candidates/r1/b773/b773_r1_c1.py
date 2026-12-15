# IDEA: Multi-view centre prediction: 2 unmasked (shift-only) "global" views define a centre embedding, and 4 heavily masked views each predict that centre. Training now sees unmasked inputs like the ones encode() gets, and vectorised views plus a time-based cosine LR use the whole 30 s budget instead of 1500 slow steps.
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

def make_view(x, gen, n_drop=4, shift=True):
    # Vectorised: per-sample random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches.
    B = x.shape[0]
    img = x.view(B, 8, 8)
    if shift:
        p = F.pad(img, (1, 1, 1, 1))
        dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
        ar = torch.arange(8)
        rows = (dy[:, None] + ar[None, :])[:, :, None].expand(B, 8, 8)
        cols = (dx[:, None] + ar[None, :])[:, None, :].expand(B, 8, 8)
        img = p[torch.arange(B)[:, None, None], rows, cols]
    keep = torch.ones(B, 16)
    if n_drop > 0:
        idx = torch.rand(B, 16, generator=gen).argsort(1)[:, :n_drop]
        keep.scatter_(1, idx, 0.0)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85
    B, NG, NL = 192, 2, 4
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, el / T)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        views = [make_view(b, gen, n_drop=0) for _ in range(NG)] + [make_view(b, gen, n_drop=6) for _ in range(NL)]
        z = enc(torch.cat(views, 0)).view(NG + NL, B, EMB_DIM)
        centre = z[:NG].mean(0)
        # masked views predict the centre of the unmasked views; unmasked views are pulled to it too
        loss_pred = sum(F.mse_loss(pred(z[i]), centre) for i in range(NG, NG + NL)) / NL
        loss_pred = loss_pred + sum(F.mse_loss(pred(z[i]), centre) for i in range(NG)) / NG
        loss_sig = sum(sigreg(z[i]) for i in range(NG + NL)) / (NG + NL)
        loss = (1 - lam) * loss_pred + lam * loss_sig
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
