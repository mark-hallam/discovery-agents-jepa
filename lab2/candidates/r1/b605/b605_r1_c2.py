# IDEA: Neighbour-bootstrapped latent prediction: besides predicting the other view of the same image, after a warm-up each view also predicts the (stop-grad) embedding of the image's nearest neighbour in a memory bank of embeddings of the unlabeled set. Pulling latent neighbours together should make classes tighter, which matters most for a 10-label-per-class probe.
# TAGS: objective, data-use, target-encoder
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
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); lam = 0.05; t0 = time.time(); B = 256
    T = time_budget_s * 0.82; warm_nn = 0.3; last_refresh = -1.0; nn_idx = None
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T
        set_lr(opt, frac)
        if frac >= warm_nn and frac - last_refresh >= 0.05:
            # refresh neighbour table from clean embeddings of the whole unlabeled set (no labels involved)
            with torch.no_grad():
                bank = F.normalize(enc(clean_input(Xt)), dim=1)
                sim = bank @ bank.T; sim.fill_diagonal_(-2.0)
                nn_idx = sim.topk(3, dim=1).indices          # (N, 3)
            last_refresh = frac
        idx = torch.randint(0, N, (B,), generator=gen)
        b = Xt[idx]
        za = enc(mask_batch(shift_batch(b, gen), gen)); zb = enc(mask_batch(shift_batch(b, gen), gen))
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, zb) + F.mse_loss(pb, za)
        if nn_idx is not None:
            pick = torch.randint(0, 3, (B,), generator=gen)
            nb = Xt[nn_idx[idx, pick]]
            with torch.no_grad():
                zn = enc(mask_batch(shift_batch(nb, gen), gen, n_drop=2))
            w = 0.5 * min(1.0, (frac - warm_nn) / 0.2)
            loss_pred = loss_pred + w * (F.mse_loss(pa, zn) + F.mse_loss(pb, zn))
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
