# IDEA: Kin prediction: after a warm-up, the predictor must predict the latent of a *different image* - a mutual nearest neighbour in the current latent space - instead of another view of the same image. This changes what is selected for (shared-across-individuals structure, i.e. class identity, rather than instance identity), which is what a 10-shot probe rewards.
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

def shift_imgs(x, gen, max_s=1):
    # per-sample random shift in [-max_s, max_s]; returns shifted (B,8,8) and the (B,2) shifts
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (max_s, max_s, max_s, max_s))
    d = torch.randint(0, 2 * max_s + 1, (B, 2), generator=gen)
    ar = torch.arange(8)
    rows = (d[:, 1:2] + ar).view(B, 8, 1).expand(B, 8, 8)
    cols = (d[:, 0:1] + ar).view(B, 1, 8).expand(B, 8, 8)
    out = img[torch.arange(B).view(B, 1, 1), rows, cols]
    return out, (d.float() - max_s) / max(max_s, 1)

def patch_mask(B, gen, n_drop):
    # n_drop: int or (B,) tensor of how many of the 16 2x2 patches to drop. Returns keep (B,16).
    r = torch.rand(B, 16, generator=gen)
    rank = r.argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (rank >= n_drop.view(B, 1)).float()

def assemble(img, keep):
    B = img.shape[0]
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 64)
    return torch.cat([img.reshape(B, 64) * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean(x): return torch.cat([x, torch.ones_like(x)], 1)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean(x)).numpy()
    return encode

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g["lr"] = lr

def neighbours(enc, Xt, k=4):
    # mutual k-NN in latent space of clean images; returns (N,k) index table (self where not mutual)
    with torch.no_grad():
        z = enc(clean(Xt)); z = z - z.mean(0); z = F.normalize(z / (z.std(0) + 1e-6), dim=1)
        s = z @ z.t(); s.fill_diagonal_(-2)
        nn_idx = s.topk(k, 1).indices                      # (N,k)
        N = len(Xt); member = torch.zeros(N, N, dtype=torch.bool)
        member[torch.arange(N).view(N, 1), nn_idx] = True
        mutual = member[nn_idx, torch.arange(N).view(N, 1)]  # is i in knn(j)?
        self_idx = torch.arange(N).view(N, 1).expand(N, k)
        return torch.where(mutual, nn_idx, self_idx)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); steps = 0
    budget = time_budget_s * 0.82; table = None; last_refresh = -10 ** 9; WARM = 0.3
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0: break
        set_lr(opt, frac)
        idx = torch.randint(0, N, (256,), generator=gen)
        jdx = idx
        if frac > WARM:
            if steps - last_refresh >= 60:
                enc.eval(); table = neighbours(enc, Xt); enc.train(); last_refresh = steps
            pick = torch.randint(0, table.shape[1], (256,), generator=gen)
            kin = table[idx, pick]
            use = torch.rand(256, generator=gen) < 0.7        # keep some self-pairs as an anchor
            jdx = torch.where(use, kin, idx)
        ia, _ = shift_imgs(Xt[idx], gen); ib, _ = shift_imgs(Xt[jdx], gen)
        za = enc(assemble(ia, patch_mask(256, gen, 4))); zb = enc(assemble(ib, patch_mask(256, gen, 4)))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    return make_encode(enc)
