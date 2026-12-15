# IDEA: Assumption questioned: "the other view must come from the same image". After a warm-up, the predictor also predicts the latent of a view of a DIFFERENT image, the mutual nearest neighbour in the current latent space (a diffusion-map / label-propagation idea), pulling same-class images together, which is what a 10-shot probe needs.
# TAGS: views, objective, data-use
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
    # per-sample random shift by up to 1 pixel (vectorised); x: (B,64) -> (B,64)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    patches = img.unfold(2, 8, 1).unfold(3, 8, 1).reshape(B, 9, 64)   # all 9 shifts
    idx = torch.randint(0, 9, (B,), generator=gen)
    return patches[torch.arange(B), idx]

def rand_keep(B, n_drop, gen):
    # (B,16) patch keep-mask with n_drop (int or (B,) tensor) patches dropped per sample
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (rank >= n_drop.view(B, 1)).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def view(x, keep):
    m = up(keep)
    return torch.cat([x * m, m], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def neighbours(enc, Xt, k=4):
    # mutual-kNN graph in the current (learned) latent space; falls back to self where no mutual neighbour
    with torch.no_grad():
        z = enc(torch.cat([Xt, torch.ones_like(Xt)], 1))
        z = F.normalize(z - z.mean(0), dim=1)
        s = z @ z.t(); s.fill_diagonal_(-2)
        nn_idx = s.topk(k, dim=1).indices                       # (N,k)
        N = len(Xt)
        A = torch.zeros(N, N, dtype=torch.bool); A[torch.arange(N).unsqueeze(1), nn_idx] = True
        mutual = A.gather(1, nn_idx) & A.t().gather(1, nn_idx)  # nn_idx[i,j] also lists i
        self_idx = torch.arange(N).unsqueeze(1).expand(N, k)
        return torch.where(mutual, nn_idx, self_idx)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); B = 256; lim = time_budget_s * 0.8
    nbr = None; steps = 0; warm = 0.3; k = 4
    while True:
        el = time.time() - t0
        if el >= lim: break
        frac = el / lim
        set_lr(opt, frac)
        if frac > warm and (nbr is None or steps % 100 == 0):
            nbr = neighbours(enc, Xt, k)
        idx = torch.randint(0, len(Xt), (B,), generator=gen)
        b = Xt[idx]
        if nbr is None: b2 = b
        else: b2 = Xt[nbr[idx, torch.randint(0, k, (B,), generator=gen)]]   # a neighbour image (or itself)
        za = enc(view(shift(b, gen), rand_keep(B, 4, gen)))
        zb = enc(view(shift(b, gen), rand_keep(B, 4, gen)))
        zn = enc(view(shift(b2, gen), rand_keep(B, 4, gen)))
        pa, pb = pred(za), pred(zb)
        loss_self = F.mse_loss(pa, zb) + F.mse_loss(pb, za)
        loss_nbr = F.mse_loss(pa, zn) + F.mse_loss(pb, zn)
        loss_pred = 0.5 * loss_self + 0.5 * loss_nbr
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + sigreg(zn)) / 3
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
