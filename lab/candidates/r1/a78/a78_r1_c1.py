# IDEA: Asymmetric I-JEPA-style views: the target is the embedding of the CLEAN, unshifted image (exactly what encode() sees at test time), the context is a masked+shifted view, and the predictor is told which patches were hidden. Baseline trains only on corrupted pairs but probes clean inputs; this removes that train/test mismatch. Also vectorised per-sample views and uses the full time budget instead of a 1500-step cap.
# TAGS: views, target-encoder, predictor, optimisation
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

def make_view(x, gen, n_drop=4):
    # per-sample random shift (up to 1 px) and per-sample drop of n_drop of 16 2x2 patches
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    crops = F.unfold(img, 8).transpose(1, 2)            # (B, 9, 64)
    idx = torch.randint(0, 9, (B,), generator=gen)
    img = crops[torch.arange(B), idx]
    order = torch.rand(B, 16, generator=gen).argsort(1)
    keep = torch.ones(B, 16); keep.scatter_(1, order[:, :n_drop], 0.)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1), keep

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    pred = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))  # conditioned on hidden-patch map
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; t0 = time.time(); steps = 0
    while True:
        el = time.time() - t0
        if el + 3 * el / max(steps, 1) > time_budget_s * 0.8: break
        steps += 1
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        n_drop = int(torch.randint(2, 7, (1,), generator=gen))
        va, keep = make_view(b, gen, n_drop)
        za = enc(va); zc = enc(clean_view(b))
        loss_pred = F.mse_loss(pred(torch.cat([za, 1 - keep], 1)), zc)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + sigreg(za)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
