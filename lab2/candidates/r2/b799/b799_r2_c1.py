# IDEA: Combine the two best round-1 ideas: a masked, shifted context view predicts (a) the embedding of the clean unshifted image (online encoder, the exact form probed) and (b) an EMA target encoder's embedding of the complementary hidden patches, via a predictor told which target it is; the part-to-part target adds local stroke content the clean target alone does not force.
# TAGS: objective, target-encoder, predictor, masking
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

def shift_bank(Xt):
    # all 9 one-pixel shifts of every image: (9, N, 64). Pure augmentation, nothing fitted.
    img = F.pad(Xt.view(-1, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, :, dy:dy + 8, dx:dx + 8].reshape(-1, 64) for dy in range(3) for dx in range(3)])

def patch_keep(B, lo, hi, gen):
    # (B,16) keep vector over 4x4 grid of 2x2 patches; per-sample number dropped in [lo, hi]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    return (rank >= n_drop).float()

def to_pix(keep):
    return keep.view(-1, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(-1, 64)

def view(img, keep=None):
    m = torch.ones_like(img) if keep is None else to_pix(keep)
    return torch.cat([img * m, m], 1)

def cosine_lr(opt, base, frac):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = Encoder(); tgt.load_state_dict(enc.state_dict())
    for p in tgt.parameters(): p.requires_grad_(False)
    # predictor conditioned on the target's 16-patch keep vector (all ones = clean full image)
    pred = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    base_lr = 2e-3
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); bank = shift_bank(Xt); N = Xt.shape[0]
    lam = 0.05; B = 256; ones = torch.ones(B, 16); horizon = time_budget_s * 0.8
    while True:
        frac = (time.time() - t0) / horizon
        if frac >= 1.0: break
        cosine_lr(opt, base_lr, frac)
        idx = torch.randint(0, N, (B,), generator=gen)
        b = Xt[idx]
        zt = enc(view(b))                                   # clean target, online (as in r1 c1)
        loss_pred = 0.0; reg = sigreg(zt)
        for _ in range(2):
            img = bank[torch.randint(0, 9, (B,), generator=gen), idx]
            keep = patch_keep(B, 4, 9, gen)
            zc = enc(view(img, keep))
            with torch.no_grad():
                t_comp = tgt(view(img, 1 - keep))           # hidden part of the same shifted image
            loss_pred = loss_pred + F.mse_loss(pred(torch.cat([zc, ones], 1)), zt) \
                        + 0.5 * F.mse_loss(pred(torch.cat([zc, 1 - keep], 1)), t_comp)
            reg = reg + 0.5 * sigreg(zc)
        loss = (1 - lam) * loss_pred / 2 + lam * reg / 2
        opt.zero_grad(); loss.backward(); opt.step()
        m = 1 - 0.02 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))   # EMA momentum 0.98 -> 1.0
        with torch.no_grad():
            for pt, p in zip(tgt.parameters(), enc.parameters()): pt.mul_(m).add_(p, alpha=1 - m)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(view(x)).numpy()
    return encode
