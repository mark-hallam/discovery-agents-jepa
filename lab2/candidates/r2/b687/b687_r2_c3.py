# IDEA: Drop the assumption that the prediction target must be another view of the SAME image. On top of round 1's best (second-moment anti-collapse, symmetric masked views), after a 30% warm-up each image's view also predicts the embedding of a view of its nearest neighbour, mined over all 1,300 clean embeddings and refreshed every ~40 steps, so same-digit images are pulled together into the tight clusters a 10-shot probe needs.
# TAGS: views, data-use, regularizer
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
    # per-sample random shift by up to 1 pixel (vectorised). x: (B,64) -> (B,1,8,8)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    allv = torch.stack([img[:, :, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)
    k = torch.randint(0, 9, (B,), generator=gen)
    return allv[k, torch.arange(B)]

def patch_keep(B, n_drop, gen):
    # (B,16) 0/1 keep map over 2x2 patches; n_drop is an int or a (B,) tensor of per-sample drop counts
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (rank >= n_drop.unsqueeze(1)).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)

def pack(img, mask):
    B = img.shape[0]
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def mlp_pred(): return nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))

def set_lr(opt, frac, peak):
    # time-based schedule: short warmup then cosine decay, so any step speed uses the whole budget well
    lr = peak * min(1.0, frac / 0.03) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g["lr"] = lr

def finish(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode

def moment_reg(z):
    # anti-collapse using only first/second moments: no constraint on distribution shape
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return var_loss + (off ** 2).sum() / z.shape[1]

def clean_embed(enc, Xt):
    with torch.no_grad():
        return enc(torch.cat([Xt, torch.ones_like(Xt)], 1))

def nn_index(enc, Xt):
    z = clean_embed(enc, Xt)
    z = F.normalize(z - z.mean(0), dim=1)
    s = z @ z.T
    s.fill_diagonal_(-2.0)
    return s.argmax(1)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t_start = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = mlp_pred()
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); t0 = t_start; T = time_budget_s * 0.85; B = 256
    nbr = None; step = 0; w_nn = 0.5
    def view(x): return pack(shift(x, gen), up(patch_keep(x.shape[0], torch.randint(0, 7, (x.shape[0],), generator=gen), gen)))
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T
        set_lr(opt, frac, 2e-3)
        idx = torch.randint(0, len(Xt), (B,), generator=gen)
        b = Xt[idx]
        if frac >= 0.3:
            if nbr is None or step % 40 == 0:
                enc.eval(); nbr = nn_index(enc, Xt); enc.train()
            bn = Xt[nbr[idx]]
            z = enc(torch.cat([view(b), view(b), view(bn)], 0)); za, zb, zn = z[:B], z[B:2 * B], z[2 * B:]
        else:
            z = enc(torch.cat([view(b), view(b)], 0)); za, zb = z[:B], z[B:]; zn = None
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, zb) + F.mse_loss(pb, za)
        if zn is not None:
            loss_pred = loss_pred + w_nn * (F.mse_loss(pa, zn) + F.mse_loss(pb, zn))
        loss = loss_pred + 1.0 * (moment_reg(za) + moment_reg(zb))
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
    return finish(enc)
