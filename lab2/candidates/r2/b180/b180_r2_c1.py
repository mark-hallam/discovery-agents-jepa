# IDEA: Clean-target EMA JEPA plus cross-image latent prediction with FIXED pixel-space neighbours: each masked view also predicts the teacher embedding of a clean image drawn from its shift-invariant pixel k-NN (mutual neighbours preferred). Round-1 neighbour variants mined neighbours in a noisy learned space on the symmetric baseline; raw-pixel neighbours of digits are almost always the same class from step 0, so this pulls classes into tight clusters for the 10-shot probe.
# TAGS: data-use, objective, target-encoder, views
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
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    allv = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 1)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return allv[torch.arange(B), idx]

def patch_keep(B, n_drop, gen):
    # (B,16) 0/1 keep map over 2x2 patches; n_drop: int or (B,) tensor of per-sample drop counts
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (rank >= n_drop.unsqueeze(1)).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def view(x, keep):
    m = up(keep)
    return torch.cat([x * m, m], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=2e-3):
    # short warmup then cosine decay, driven by elapsed-time fraction
    lr = base * min(1.0, frac / 0.03) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g["lr"] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode

def pixel_knn(Xt, k=4):
    # shift-invariant squared distance: min over the 9 one-pixel shifts of the other image; used only to pick prediction targets
    N = Xt.shape[0]
    img = F.pad(Xt.view(N, 1, 8, 8), (1, 1, 1, 1))
    d = None
    for dy in range(3):
        for dx in range(3):
            s = img[:, 0, dy:dy + 8, dx:dx + 8].reshape(N, 64)
            dd = torch.cdist(Xt, s)
            d = dd if d is None else torch.minimum(d, dd)
    d = torch.minimum(d, d.t()); d.fill_diagonal_(float("inf"))
    nn_idx = d.topk(k, largest=False).indices                    # (N,k)
    # mutual-neighbour weights: neighbour j of i counts fully if i is also in j's list, else half
    mutual = (nn_idx[nn_idx] == torch.arange(N).view(N, 1, 1)).any(-1).float()
    w = 0.5 + 0.5 * mutual
    return nn_idx, w / w.sum(1, keepdim=True)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tea = Encoder(); tea.load_state_dict(enc.state_dict())
    for p in tea.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; B = 256; T = time_budget_s * 0.85
    nn_idx, nn_w = pixel_knn(Xt)
    ones = torch.ones(B, 16); alpha = 0.4
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        i = torch.randint(0, N, (B,), generator=gen)
        j = nn_idx[i, torch.multinomial(nn_w[i], 1, generator=gen).squeeze(1)]
        b = Xt[i]
        clean = view(b, ones)
        with torch.no_grad():
            tgt = tea(clean); tgt_n = tea(view(Xt[j], ones))
        zc = enc(clean)
        loss_pred = 0; reg = sigreg(zc)
        for _ in range(2):
            nd = torch.randint(4, 11, (B,), generator=gen)       # drop 4..10 of 16 patches
            za = enc(view(shift(b, gen), patch_keep(B, nd, gen)))
            p = pred(za)
            loss_pred = loss_pred + ((1 - alpha) * F.mse_loss(p, tgt) + alpha * F.mse_loss(p, tgt_n)) / 2
            reg = reg + sigreg(za)
        loss = (1 - lam) * loss_pred + lam * reg / 3
        opt.zero_grad(); loss.backward(); opt.step()
        m = 0.99 + 0.009 * min(frac, 1.0)
        with torch.no_grad():
            for pt, ps in zip(tea.parameters(), enc.parameters()): pt.mul_(m).add_(ps, alpha=1 - m)
    return make_encode(enc)
