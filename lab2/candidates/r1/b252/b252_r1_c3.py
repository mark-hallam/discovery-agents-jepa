# IDEA: Drop the "embeddings must be isotropic Gaussian" assumption: replace SIGReg with a coding-rate (rate-distortion, log-det) anti-collapse term on unit-normalised latents, do the latent prediction in a wide 128-d expander space so the 16-d bottleneck is not forced to be fully view-invariant, and average embeddings over the 9 one-pixel shifts at encode time.
# TAGS: regularizer, objective, architecture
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

def shift_all(x):
    # x: (B,64) -> (9,B,64): all shifts by up to 1 pixel
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)])

def make_view(x, gen, n_drop=4, shift=True):
    # per-sample random shift (vectorised), then drop n_drop of 16 2x2 patches (n_drop=0: clean view)
    B = x.shape[0]
    if shift:
        s = torch.randint(0, 9, (B,), generator=gen)
        img = shift_all(x)[s, torch.arange(B)]
    else:
        img = x
    if n_drop > 0:
        r = torch.rand(B, 16, generator=gen)
        keep = (r.argsort(1).argsort(1) >= n_drop).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean(x): return torch.cat([x, torch.ones_like(x)], 1)

def coding_rate(z, eps2=0.5):
    # rate-distortion coding rate of unit-normalised, centred codes (higher = more spread, non-collapsed)
    z = F.normalize(z - z.mean(0, keepdim=True), dim=1)
    N, D = z.shape
    C = torch.eye(D) + (D / (N * eps2)) * (z.T @ z)
    return 0.5 * torch.logdet(C)

def train(X, seed, time_budget_s):
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    exp = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, 128))
    pred = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))
    params = list(enc.parameters()) + list(exp.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); t0 = time.time(); T = time_budget_s * 0.82
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        for g in opt.param_groups: g['lr'] = 1e-3 * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac)))
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        ha, hb = exp(za), exp(zb)
        loss_pred = (2 - F.cosine_similarity(pred(ha), hb, dim=1).mean() - F.cosine_similarity(pred(hb), ha, dim=1).mean())
        rate = (coding_rate(za) + coding_rate(zb)) / 2 / EMB_DIM + (coding_rate(ha) + coding_rate(hb)) / 2 / 64
        scale = ((za.std(0) - 1) ** 2).mean() + ((zb.std(0) - 1) ** 2).mean()   # pins per-dim scale only (rate term is scale-free)
        loss = loss_pred - 0.5 * rate + 0.5 * scale
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            S = shift_all(x)                                   # (9, M, 64)
            z = torch.stack([enc(clean(s)) for s in S]).mean(0)
            z = torch.nan_to_num(z)
            return z.numpy()
    return encode
