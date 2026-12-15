# IDEA: Drop the assumption that both views must come from the same image. Borrowing diffusion maps / random walks on a graph, the target is the embedding of a random nearest neighbour of the image in the encoder's own (periodically refreshed) latent space, so latent prediction pulls together whole neighbourhoods (same digit, different writer), which is what a 10-shot probe needs.
# TAGS: data-use, views, objective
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
    allsh = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 0)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return allsh[idx, torch.arange(B)]

def make_view(x, gen, n_drop=4):
    # shift, then drop n_drop of 16 2x2 patches (vectorised); returns (B,128) = [masked image, mask]
    B = x.shape[0]
    img = shift(x, gen)
    order = torch.rand(B, 16, generator=gen).argsort(1)
    keep = (order >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, base, prog):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.8
    KNN = 4; warm = 0.2; steps = 0
    nbr = torch.arange(N).unsqueeze(1).repeat(1, KNN + 1)        # column 0 = self; before warm-up ends all = self
    last_refresh = -1.0
    while True:
        el = time.time() - t0
        if el >= T: break
        prog = el / T
        set_lr(opt, 1e-3, prog)
        if prog > warm and (last_refresh < 0 or prog - last_refresh > 0.04):
            # refresh the neighbour graph from the encoder's own latents (learned, not a fixed pixel metric)
            with torch.no_grad():
                Z = enc(clean_view(Xt)); Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
                d = torch.cdist(Z, Z); d.fill_diagonal_(float('inf'))
                nn_idx = d.topk(KNN, largest=False).indices
                # keep only mutual neighbours (else fall back to self) to limit cross-class links
                mutual = (nn_idx[nn_idx] == torch.arange(N).view(N, 1, 1)).any(2)
                nn_idx = torch.where(mutual, nn_idx, torch.arange(N).unsqueeze(1).expand(N, KNN))
                nbr = torch.cat([torch.arange(N).unsqueeze(1), nn_idx], 1)
            last_refresh = prog
        i = torch.randint(0, N, (256,), generator=gen)
        j = nbr[i, torch.randint(0, KNN + 1, (256,), generator=gen)]   # one step of a lazy random walk on the kNN graph
        za = enc(make_view(Xt[i], gen)); zb = enc(make_view(Xt[j], gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
