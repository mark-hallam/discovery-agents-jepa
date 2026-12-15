# IDEA: Latent-neighbour targets: after a warm-up of ordinary two-view JEPA, half of the prediction targets become the embedding of a view of a DIFFERENT image, one of the sample's 4 nearest neighbours in the encoder's own (periodically refreshed) latent space. Predicting a neighbour's latent pulls same-digit images together, which is what a 10-labels-per-class probe needs; SIGReg still prevents collapse.
# TAGS: data-use, objective, views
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

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised). x: (B,64) -> (B,8,8)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    rows = (dy[:, None] + _AR)[:, :, None]; cols = (dx[:, None] + _AR)[:, None, :]
    return img[torch.arange(B)[:, None, None], rows, cols]

def make_view(x, gen, n_drop=4):
    # shifted image with n_drop of 16 2x2 patches removed; returns (B,128) = [image*mask, mask]
    B = x.shape[0]
    img = shift(x, gen)
    if n_drop > 0:
        rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
        keep = (rank >= n_drop).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def set_lr(opt, base, frac, warm=0.03):
    # linear warmup then cosine decay, keyed to elapsed fraction of the time budget
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = max(lr, base * 0.01)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def latent_neighbours(enc, Xt, k):
    # k nearest neighbours of every training image in the current learned latent space (cosine)
    with torch.no_grad():
        z = enc(torch.cat([Xt, torch.ones_like(Xt)], 1))
        z = F.normalize(z - z.mean(0, keepdim=True), dim=1)
        s = z @ z.t(); s.fill_diagonal_(-2.0)
        return s.topk(k, dim=1).indices

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    base_lr = 2e-3
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt)
    lam = 0.05; t0 = time.time(); B = 256; K = 4; warm_frac = 0.25; refresh = 100
    limit = time_budget_s * 0.85; nn_idx = None; since = refresh
    while True:
        el = time.time() - t0
        if el >= limit: break
        frac = el / limit
        set_lr(opt, base_lr, frac)
        idx = torch.randint(0, N, (B,), generator=gen)
        tgt = idx
        if frac > warm_frac:
            if since >= refresh:
                nn_idx = latent_neighbours(enc, Xt, K); since = 0
            since += 1
            pick = nn_idx[idx, torch.randint(0, K, (B,), generator=gen)]
            use = torch.rand(B, generator=gen) < 0.5
            tgt = torch.where(use, pick, idx)
        za, zb = enc(make_view(Xt[idx], gen, 4)), enc(make_view(Xt[tgt], gen, 4))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
