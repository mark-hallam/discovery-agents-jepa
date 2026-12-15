# IDEA: Other view = a masked view of one of the image's 5 nearest neighbours in pixel space (half the time) or of itself. Predicting a neighbour's latent with SIGReg is a Laplacian-eigenmaps-style objective (graph smoothness under a Gaussian constraint), which on digits separates classes far better than PCA's global variance.
# TAGS: views, data-use
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
    D = z.shape[1]
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A                                     # (N, n_dirs)
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t                      # (N, n_dirs, n_t)
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

def make_view(x, gen):
    # x: (B, 64). Random shift by up to 1 pixel, then drop 4 of 16 2x2 patches.
    B = x.shape[0]
    img = x.view(B, 1, 8, 8)
    img = F.pad(img, (1, 1, 1, 1))
    dx, dy = torch.randint(0, 3, (2,), generator=gen).tolist()
    img = img[:, :, dy:dy + 8, dx:dx + 8]
    keep = torch.ones(B, 16)
    for b in range(B):
        keep[b, torch.randperm(16, generator=gen)[:4]] = 0
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X)
    # kNN graph in pixel space (pairing only, not an embedding): K=5 nearest neighbours per image
    d2 = torch.cdist(Xt, Xt); d2.fill_diagonal_(float('inf'))
    nbr = d2.topk(5, largest=False).indices                 # (N, 5)
    lam = 0.05; steps = 0
    dt_step = 0.0
    while time.time() - t0 + 3 * dt_step < time_budget_s * 0.8 and steps < 1500:
        ts = time.time()
        idx = torch.randint(0, len(Xt), (256,), generator=gen)
        # half the pairs use a graph neighbour as the other view, half the same image
        j = nbr[idx, torch.randint(0, 5, (256,), generator=gen)]
        use_nb = torch.rand(256, generator=gen) < 0.5
        b = Xt[idx]; b2 = Xt[torch.where(use_nb, j, idx)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b2, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        dt_step = max(dt_step * 0.9, time.time() - ts)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
