# IDEA: Assumption challenged: "the only valid prediction target is another view of the SAME image". With 1,300 unlabeled images and a 10-shot probe, what matters is cross-image structure, so after a warm-up the predictor must also predict the latent of a view of a latent-space nearest-neighbour image (neighbours re-mined from the encoder's own embeddings every 60 steps). Mask size is random 0..6 patches so clean test images are in-distribution.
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

def shift(x, gen):
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    dx, dy = torch.randint(0, 3, (2,), generator=gen).tolist()
    return img[:, :, dy:dy + 8, dx:dx + 8].reshape(B, 64)

def up(keep):
    # (B,16) patch keep-mask -> (B,64) pixel mask
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def rand_keep(B, n_drop, gen):
    # vectorised: drop n_drop (int or (B,1) tensor) of 16 patches per row
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    return (rank >= n_drop).float()

def view(x, mask):
    return torch.cat([x * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g["lr"] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.82; B = 256
    K = 4; nn_idx = None; steps = 0; last_mine = -10 ** 9
    def mk(x):
        return view(shift(x, gen), up(rand_keep(x.shape[0], torch.randint(0, 7, (x.shape[0], 1), generator=gen), gen)))
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T; set_lr(opt, frac)
        if frac > 0.25 and steps - last_mine >= 60:
            # mine K nearest neighbours in the encoder's own latent space (clean inputs, no labels)
            with torch.no_grad():
                zb_ = enc(torch.cat([Xt, torch.ones_like(Xt)], 1))
                zb_ = F.normalize(zb_ - zb_.mean(0), dim=1)
                s = zb_ @ zb_.T; s.fill_diagonal_(-2.0)
                nn_idx = s.topk(K, dim=1).indices
            last_mine = steps
        idx = torch.randint(0, N, (B,), generator=gen); b = Xt[idx]
        if nn_idx is None:
            z = enc(torch.cat([mk(b), mk(b)], 0)); za, zb = z[:B], z[B:]
            loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
            reg = (sigreg(za) + sigreg(zb)) / 2
        else:
            pick = torch.randint(0, K, (B,), generator=gen)
            nb = Xt[nn_idx[idx, pick]]
            z = enc(torch.cat([mk(b), mk(b), mk(nb)], 0)); za, zb, zn = z[:B], z[B:2 * B], z[2 * B:]
            w = 0.5  # weight of the cross-image (neighbour) prediction term
            loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za) \
                + w * (F.mse_loss(pred(za), zn) + F.mse_loss(pred(zb), zn))
            reg = (sigreg(za) + sigreg(zb) + sigreg(zn)) / 3
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode
