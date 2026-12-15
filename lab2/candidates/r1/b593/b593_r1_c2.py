# IDEA: Questions the assumption that the latent target should be a continuous Gaussian vector: the predictor instead predicts the other view's latent CLUSTER CODE, where codes are balanced assignments to learned prototypes computed by Sinkhorn optimal transport (tool from OT / SwAV). A discrete, equipartitioned latent target yields cluster-structured embeddings that suit a 10-shot linear probe; a light SIGReg keeps the 16-d space well-conditioned.
# TAGS: objective, regularizer, predictor, other
import time, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    d = torch.randint(0, 3, (B, 2), generator=gen)
    out = torch.empty(B, 1, 8, 8)
    for dy in range(3):
        for dx in range(3):
            m = (d[:, 0] == dy) & (d[:, 1] == dx)
            if m.any(): out[m] = img[m][:, :, dy:dy + 8, dx:dx + 8]
    return out

def drop_mask(B, gen, n_drop=4):
    keep = (torch.rand(B, 16, generator=gen).argsort(1) >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)

def pack(img, mask):
    B = img.shape[0]
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def make_view(x, gen):
    return pack(shift(x, gen), drop_mask(x.shape[0], gen))

def clean(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def ema_update(tgt, src, m):
    with torch.no_grad():
        for pt, ps in zip(tgt.parameters(), src.parameters()): pt.mul_(m).add_(ps, alpha=1 - m)

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean(x)).numpy()
    return encode

@torch.no_grad()
def sinkhorn(scores, eps=0.05, iters=3):
    Q = torch.exp((scores - scores.max()) / eps).T          # (K, B)
    Q = Q / Q.sum(); K, B = Q.shape
    for _ in range(iters):
        Q = Q / Q.sum(1, keepdim=True) / K
        Q = Q / Q.sum(0, keepdim=True) / B
    return (Q * B).T

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); NP = 40
    pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    proto = nn.Linear(EMB_DIM, NP, bias=False)
    params = list(enc.parameters()) + list(pred.parameters()) + list(proto.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); t0 = time.time(); steps = 0
    T = time_budget_s * 0.8; temp = 0.1; lam = 0.02
    def scores(z):
        return F.normalize(z, dim=1) @ F.normalize(proto.weight, dim=1).T
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, N, (256,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        # latent targets: balanced prototype codes of each view's own embedding
        qa, qb = sinkhorn(scores(za).detach()), sinkhorn(scores(zb).detach())
        # predictions: code of the OTHER view, predicted from this view's embedding via the predictor
        la = F.log_softmax(scores(pred(za)) / temp, dim=1)
        lb = F.log_softmax(scores(pred(zb)) / temp, dim=1)
        loss_code = -((qb * la).sum(1).mean() + (qa * lb).sum(1).mean()) / 2
        loss_lat = F.mse_loss(pred(za), zb.detach()) + F.mse_loss(pred(zb), za.detach())
        loss = loss_code + 0.25 * loss_lat + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad()
        loss.backward()
        if frac < 0.03: proto.weight.grad = None   # freeze prototypes briefly at the start
        opt.step(); steps += 1
    return make_encode(enc)
