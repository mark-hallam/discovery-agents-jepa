# IDEA: Invariance-only JEPA lets the code discard everything views disagree on, while PCA wins by keeping content. Make the predictor target-conditioned (I-JEPA structure): given the context latent plus WHICH region is asked for, predict the latent of that region alone (complementary half, a random quarter, or the whole clean image). One 16-d code must then answer queries about every part, so it has to retain where-is-what content, in latent space.
# TAGS: predictor, masking, objective, regularizer
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    win = img.unfold(2, 8, 1).unfold(3, 8, 1)            # (B,1,3,3,8,8)
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    return win[torch.arange(B), 0, dy, dx].reshape(B, 64)

def patch_keep(B, n_drop, gen):
    # (B,16) 0/1 keep map over 2x2 patches; n_drop is an int or a (B,) tensor of per-sample drop counts
    r = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (r >= n_drop.unsqueeze(1)).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def view(img, mask):
    return torch.cat([img * mask, mask], 1)

def set_lr(opt, frac, base=1e-3):
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))) + 1e-5
    for g in opt.param_groups: g["lr"] = lr

def moment_reg(z):
    # second moments only: per-dim std pinned to 1, off-diagonal covariance penalised. Shape left free.
    z = z - z.mean(0)
    std = (z.var(0) + 1e-4).sqrt()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return F.relu(1 - std).pow(2).mean() + (std - 1).pow(2).mean() * 0.1 + off.pow(2).sum() / z.shape[1]

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

class Predictor(nn.Module):
    # conditioned on the 16-patch keep map of the target region (the "query")
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, z, q): return self.net(torch.cat([z, q], 1))

def sub_keep(keep, n, gen):
    # random n-patch subset of each row's kept patches
    r = torch.rand(keep.shape, generator=gen) * keep
    thr = r.topk(n, dim=1).values[:, -1:]
    return ((r >= thr) & (keep > 0)).float()

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = Predictor()
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); t0 = time.time(); T = time_budget_s * 0.8; B = 256
    full = torch.ones(B, 16)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        img = shift(b, gen)                                  # all parts come from ONE shifted image
        ka = patch_keep(B, 8, gen); kb = 1 - ka              # disjoint halves
        qa = sub_keep(ka, 4, gen); qb = sub_keep(kb, 4, gen) # a quarter inside each half
        z = enc(torch.cat([view(img, up(ka)), view(img, up(kb)), view(img, up(qa)), view(img, up(qb)),
                           view(img, up(full))], 0))
        za, zb, zqa, zqb, zf = z.split(B)
        loss_pred = (F.mse_loss(pred(za, kb), zb) + F.mse_loss(pred(zb, ka), za)            # half -> other half
                     + F.mse_loss(pred(za, qb), zqb) + F.mse_loss(pred(zb, qa), zqa)        # half -> unseen quarter
                     + 0.5 * (F.mse_loss(pred(za, full), zf) + F.mse_loss(pred(zb, full), zf))   # half -> whole
                     + 0.5 * (F.mse_loss(pred(zf, qa), zqa) + F.mse_loss(pred(zf, qb), zqb)))    # whole -> any part
        reg = (moment_reg(za) + moment_reg(zb) + moment_reg(zf)) / 3 + 0.25 * (moment_reg(zqa) + moment_reg(zqb))
        loss = loss_pred + 2.0 * reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode
