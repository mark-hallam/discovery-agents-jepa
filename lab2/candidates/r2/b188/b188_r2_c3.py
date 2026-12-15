# IDEA: I-JEPA-style part-to-part prediction added to the clean-target JEPA: from a masked context view, a predictor told WHICH patches to predict must output the embedding of the complementary (unseen) patches of the same image, as well as the embedding of the whole clean image. Predicting unseen parts (not just being mask-invariant) forces the 16-d code to carry whole-digit shape, and conditioning only on the target mask avoids the shift-conditioning that removed invariance in r1.
# TAGS: objective, predictor, masking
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

def shift(x, gen, dy=None, dx=None):
    # per-sample integer shift by up to 1 pixel (vectorised); returns (B, 64)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    if dy is None:
        dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    ar = torch.arange(8)
    rows = (dy[:, None] + ar)[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + ar)[:, None, :].expand(B, 8, 8)
    return img[torch.arange(B)[:, None, None], rows, cols].reshape(B, 64)

def patch_keep(B, n_drop, gen):
    # drop n_drop[b] of 16 2x2 patches per sample; returns (B, 16) keep flags
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    return (rank >= n_drop[:, None]).float()

def up(keep16):
    B = keep16.shape[0]
    return keep16.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)

class Encoder(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean(img): return torch.cat([img, torch.ones_like(img)], 1)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    pred = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); B = 256; lim = time_budget_s * 0.85
    ones16 = torch.ones(2 * B, 16)
    while True:
        el = time.time() - t0
        if el >= lim: break
        set_lr(opt, 2e-3, el / lim)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        bb = torch.cat([b, b])
        img = shift(bb, gen)                                            # one shift shared by context and its complement
        k = patch_keep(2 * B, torch.randint(5, 11, (2 * B,), generator=gen), gen)
        # complementary target: exactly the patches hidden from the context (5-10 of 16), same shift, so the
        # predictor must infer the unseen strokes in latent space
        comp = (1 - k)
        m_c, m_t = up(k), up(comp)
        ctx = torch.cat([img * m_c, m_c], 1)
        part = torch.cat([img * m_t, m_t], 1)
        tgt = clean(shift(b, gen))                                      # clean whole image, independent shift
        z = enc(torch.cat([ctx, part, tgt])); zc, zp, zt = z[:2 * B], z[2 * B:4 * B], z[4 * B:]
        p_whole = pred(torch.cat([zc, ones16], 1))
        p_part = pred(torch.cat([zc, comp], 1))
        p_back = pred(torch.cat([zp, ones16], 1))                       # the part view also predicts the whole
        zt2 = torch.cat([zt, zt])
        loss_pred = F.mse_loss(p_whole, zt2) + 0.5 * F.mse_loss(p_part, zp) + 0.5 * F.mse_loss(p_back, zt2)
        loss_reg = (sigreg(zt) + 0.5 * sigreg(zc[:B]) + 0.5 * sigreg(zp[:B])) / 2
        loss = (1 - lam) * loss_pred + lam * loss_reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(clean(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
