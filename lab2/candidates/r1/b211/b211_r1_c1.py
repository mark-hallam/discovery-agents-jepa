# IDEA: Drop the assumption that both views come from the same image. An EMA target encoder embeds all images; each masked view must predict the latent of the clean image OR of one of its nearest neighbours in the learned latent space (a diffusion-map style random walk on the latent graph), pulling same-class images together for the 10-shot probe.
# TAGS: data-use, target-encoder, views, objective
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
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

def shifted_bank(Xt):
    # all 9 one-pixel shifts of every image, (9, N, 64); lets each sample get its own shift cheaply
    N = Xt.shape[0]
    img = F.pad(Xt.view(N, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(N, 64) for dy in range(3) for dx in range(3)])

def make_view(bank, idx, gen, n_drop=4):
    # per-sample random shift, then drop n_drop of 16 2x2 patches (vectorised)
    B = idx.shape[0]
    s = torch.randint(0, 9, (B,), generator=gen)
    x = bank[s, idx]
    r = torch.rand(B, 16, generator=gen)
    keep = (r.argsort(1).argsort(1) >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([x * mask, mask], 1)

def full_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self, h=384):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, base, frac):
    # time-based schedule: short warm-up then cosine decay, so any budget is used fully
    lr = base * min(1.0, frac / 0.03) * (0.5 * (1 + np.cos(np.pi * min(frac, 1.0))) * 0.95 + 0.05)
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = Encoder(); tgt.load_state_dict(enc.state_dict())
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); bank = shifted_bank(Xt)
    K = 4; nn_idx = torch.arange(N).unsqueeze(1).repeat(1, K)   # column 0 = self
    lam = 0.3; tau = 0.99; budget = time_budget_s * 0.85; t0 = time.time(); steps = 0
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        if frac > 0.25 and steps % 40 == 0:
            # refresh the latent neighbour graph from the target encoder (learned space, no closed-form fit)
            with torch.no_grad():
                zt = F.normalize(tgt(full_view(Xt)) - 0, dim=1)
                zt = F.normalize(zt - zt.mean(0, keepdim=True), dim=1)
                nn_idx = (zt @ zt.T).topk(K, dim=1).indices
                nn_idx[:, 0] = torch.arange(N)
        idx = torch.randint(0, N, (256,), generator=gen)
        za, zb = enc(make_view(bank, idx, gen)), enc(make_view(bank, idx, gen))
        with torch.no_grad():
            # one step of a random walk on the latent graph picks whose latent each view must predict
            ja = nn_idx[idx, torch.randint(0, K, (256,), generator=gen)]
            jb = nn_idx[idx, torch.randint(0, K, (256,), generator=gen)]
            ta, tb = tgt(full_view(Xt[ja])), tgt(full_view(Xt[jb]))
        loss_pred = F.mse_loss(pred(za), ta) + F.mse_loss(pred(zb), tb) + 0.5 * (F.mse_loss(pred(za), zb.detach()) + F.mse_loss(pred(zb), za.detach()))
        zc = enc(full_view(Xt[idx]))   # regularise the clean-image distribution too: that is what the probe sees
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + 2 * sigreg(zc)) / 4
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        with torch.no_grad():
            for pt, po in zip(tgt.parameters(), enc.parameters()): pt.mul_(tau).add_(po, alpha=1 - tau)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(full_view(x)).numpy()
    return encode
