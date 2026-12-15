# IDEA: Question the assumption that embeddings should be an isotropic Gaussian: SIGReg penalises multimodal (clustered) projections, which is exactly what a 10-shot probe wants. Replace it with a coding-rate (log-det, from lossy compression / rate-distortion theory) term that only asks the batch to span all 16 dimensions, on hypersphere-normalised latents, leaving higher-order cluster structure free.
# TAGS: regularizer, objective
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

def coding_rate(z, eps2=0.2):
    # z rows have norm sqrt(D); R = 1/2 logdet(I + Z^T Z / (B eps^2 ... )) in the MCR^2 normalisation
    B, D = z.shape
    zc = z - z.mean(0, keepdim=True)
    C = zc.T @ zc / B                      # ~ identity when isotropic
    return 0.5 * torch.logdet(torch.eye(D) + C / eps2)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); bank = shifted_bank(Xt)
    scale = EMB_DIM ** 0.5
    def emb(v): return F.normalize(enc(v), dim=1) * scale
    gamma = 1.0; budget = time_budget_s * 0.85; t0 = time.time(); steps = 0
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        idx = torch.randint(0, N, (256,), generator=gen)
        za, zb = emb(make_view(bank, idx, gen)), emb(make_view(bank, idx, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        rate = (coding_rate(za) + coding_rate(zb)) / 2
        loss = loss_pred - gamma * rate
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return emb(full_view(x)).numpy()
    return encode
