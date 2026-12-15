# IDEA: Drop the assumption that latent prediction is scored by MSE alone. Borrow the ranking view from information retrieval / CPC: the predicted latent of a masked, shifted view must not only be near the clean image's latent but closer to it than to the other 255 images' latents (InfoNCE over predictor outputs vs clean targets, plus MSE and SIGReg), which separates digit identities rather than just matching scale; encode() averages the learned embedding over the 9 one-pixel shifts so the probe sees a shift-invariant code.
# TAGS: objective, predictor, views
import time, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    patches = img.unfold(2, 8, 1).unfold(3, 8, 1).reshape(B, 9, 64)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return patches[torch.arange(B), idx]

def all_shifts(x):
    # (B,64) -> (B,9,64): the 9 one-pixel shifts of each image
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    return img.unfold(2, 8, 1).unfold(3, 8, 1).reshape(B, 9, 64)

def patch_mask(B, gen, n_drop):
    r = torch.rand(B, 16, generator=gen)
    keep = (r.argsort(1).argsort(1) >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def make_view(x, gen, n_drop=4, do_shift=True):
    B = x.shape[0]
    img = shift(x, gen) if do_shift else x
    mask = patch_mask(B, gen, n_drop) if n_drop > 0 else torch.ones(B, 64)
    return torch.cat([img * mask, mask], 1)

def clean(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=1e-3):
    lr = base * min(1.0, frac / 0.03) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def nce(p, t, tau=0.15):
    # predicted latents p (B,D) must retrieve their own clean target t (B,D) among the batch
    pn = F.normalize(p, dim=1); tn = F.normalize(t, dim=1)
    logits = pn @ tn.t() / tau
    lab = torch.arange(p.shape[0])
    return 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.t(), lab))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; mu = 0.3; t0 = time.time(); budget = time_budget_s * 0.8
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0: break
        set_lr(opt, frac, base=1.2e-3)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        zt = enc(clean(b))
        za = enc(make_view(b, gen, n_drop=6)); zb = enc(make_view(b, gen, n_drop=6))
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, zt) + F.mse_loss(pb, zt)
        loss_nce = nce(pa, zt) + nce(pb, zt)
        loss_reg = sigreg(zt) + 0.25 * (sigreg(za) + sigreg(zb))
        loss = (1 - lam) * loss_pred + mu * loss_nce + lam * loss_reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            S = all_shifts(x)                                     # (M,9,64)
            z = enc(clean(S.reshape(-1, 64))).view(len(x), 9, EMB_DIM)
            w = torch.tensor([1., 1., 1., 1., 4., 1., 1., 1., 1.])  # centre (unshifted) weighted up
            return ((z * w[None, :, None]).sum(1) / w.sum()).numpy()
    return encode
