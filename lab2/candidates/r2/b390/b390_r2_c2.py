# IDEA: Rao-Blackwellise the JEPA (from statistics: replace a noisy estimator by its conditional expectation). Targets and the probed embedding are the encoder averaged over all 9 one-pixel shifts of the clean image, so the target is a deterministic, low-variance, shift-invariant latent; on top, the target is mean-shifted halfway towards its k latent nearest neighbours (the best round-1 idea), pulling same-class images together.
# TAGS: target-encoder, objective, data-use, other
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

def all_shifts(x):
    # (B,64) -> (B,9,64): the 9 one-pixel shifts (zero padded)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    return img.unfold(2, 8, 1).unfold(3, 8, 1).reshape(B, 9, 64)

def make_view(x, gen, max_drop=7):
    B = x.shape[0]
    sh = all_shifts(x)
    img = sh[torch.arange(B), torch.randint(0, 9, (B,), generator=gen)]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(0, max_drop + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def clean(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def rb_embed(net, x, chunk=2048):
    # Rao-Blackwellised embedding: mean of net over the 9 shifts of the clean image
    out = []
    for i in range(0, x.shape[0], chunk):
        s = all_shifts(x[i:i + chunk]); B = s.shape[0]
        out.append(net(clean(s.reshape(B * 9, 64))).view(B, 9, -1).mean(1))
    return torch.cat(out, 0)

def set_lr(opt, frac, base=2e-3, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt)
    lam = 0.05; t0 = time.time(); T = time_budget_s * 0.8; step = 0; K = 6; nn_idx = None; bank = None
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        if step % 25 == 0:
            with torch.no_grad():
                bank = rb_embed(tgt, Xt)                       # (N,16) shift-averaged EMA-teacher latents
                if frac > 0.15:
                    zb_ = (bank - bank.mean(0)) / (bank.std(0) + 1e-6)
                    nn_idx = torch.cdist(zb_, zb_).topk(min(K, N), largest=False).indices   # includes self
        idx = torch.randint(0, N, (256,), generator=gen)
        b = Xt[idx]
        with torch.no_grad():
            if nn_idx is None or nn_idx.shape[1] < 2: target = bank[idx]
            else: target = 0.5 * bank[idx] + 0.5 * bank[nn_idx[idx][:, 1:]].mean(1)
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        zc = rb_embed(enc, b)                                  # online clean, shift-averaged latent
        loss_pred = (F.mse_loss(pred(za), target) + F.mse_loss(pred(zb), target)
                     + 0.5 * (F.mse_loss(pred(za), zb.detach()) + F.mse_loss(pred(zb), za.detach())))
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + 0.25 * (sigreg(za) + sigreg(zb)))
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        with torch.no_grad():
            for pt, po in zip(tgt.parameters(), enc.parameters()): pt.mul_(0.98).add_(po, alpha=0.02)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return rb_embed(enc, torch.from_numpy(Xnp.astype(np.float32))).numpy()
    return encode
