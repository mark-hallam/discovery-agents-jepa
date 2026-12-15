# IDEA: Clean-target JEPA with an EMA target encoder and a mask-conditioned predictor: a masked, shifted context predicts (a) the EMA encoder's embedding of the clean unshifted image and (b) the EMA embedding of its own hidden patches (I-JEPA part-to-part), with SIGReg on the online clean embedding; merges the two best round-1 ideas (clean target 0.859, EMA part-to-part 0.849) and the slow teacher removes the moving-target noise of self-prediction.
# TAGS: target-encoder, predictor, masking, objective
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

def shift_batch(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised). returns (B,8,8)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    d = torch.randint(0, 3, (B, 2), generator=gen)
    ar = torch.arange(8)
    rows = (d[:, 1:2] + ar).view(B, 8, 1).expand(B, 8, 8)
    cols = (d[:, 0:1] + ar).view(B, 1, 8).expand(B, 8, 8)
    return img[torch.arange(B).view(B, 1, 1), rows, cols]

def patch_mask(B, n_drop, gen):
    r = torch.rand(B, 16, generator=gen)
    keep = (r.argsort(1).argsort(1) >= n_drop).float()
    return keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)

def ctx_view(b, gen, lo=3, hi=8):
    B = b.shape[0]
    img = shift_batch(b, gen)
    n_drop = int(torch.randint(lo, hi + 1, (1,), generator=gen))
    mask = patch_mask(B, n_drop, gen)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def masked_view(img, keep16):
    B = img.shape[0]
    m = keep16.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)
    return torch.cat([img.reshape(B, 64) * m, m], 1)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time(); torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = Encoder(); tgt.load_state_dict(enc.state_dict())
    for p in tgt.parameters(): p.requires_grad_(False)
    # predictor sees the context embedding plus a 16-d code of which patches the target covers
    pred = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); lam = 0.05
    train_time = time_budget_s * 0.8; B = 256; ones16 = torch.ones(B, 16)
    while True:
        frac = (time.time() - t0) / train_time
        if frac >= 1.0: break
        lr = 2e-3 * min(1.0, frac / 0.03) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups: g['lr'] = lr
        b = Xt[torch.randint(0, N, (B,), generator=gen)]
        zc_on = enc(clean_view(b))                     # online clean embedding (what encode() returns)
        with torch.no_grad():
            t_clean = tgt(clean_view(b))
        loss_pred = F.mse_loss(pred(torch.cat([zc_on, ones16], 1)), t_clean)   # keeps online/teacher aligned
        reg = sigreg(zc_on)
        for _ in range(2):
            img = shift_batch(b, gen)
            n_drop = int(torch.randint(4, 10, (1,), generator=gen))
            r = torch.rand(B, 16, generator=gen)
            keep = (r.argsort(1).argsort(1) >= n_drop).float()
            zc = enc(masked_view(img, keep))
            with torch.no_grad():
                t_hid = tgt(masked_view(img, 1 - keep))
            loss_pred = loss_pred + F.mse_loss(pred(torch.cat([zc, ones16], 1)), t_clean) \
                                  + 0.5 * F.mse_loss(pred(torch.cat([zc, 1 - keep], 1)), t_hid)
            reg = reg + 0.25 * sigreg(zc)
        loss = (1 - lam) * loss_pred / 3 + lam * reg / 1.5
        opt.zero_grad(); loss.backward(); opt.step()
        m = 0.996 - (0.996 - 0.98) * 0.5 * (1 + math.cos(math.pi * frac))   # momentum 0.98 -> 0.996
        with torch.no_grad():
            for pt, p in zip(tgt.parameters(), enc.parameters()): pt.mul_(m).add_(p, alpha=1 - m)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
