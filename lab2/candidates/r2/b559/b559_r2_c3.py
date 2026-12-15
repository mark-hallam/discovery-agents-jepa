# IDEA: Borrow optimal transport (Sinkhorn-Knopp balanced assignment) from transport theory: besides predicting the EMA teacher's clean-image latent, the predictor must predict the teacher latent's balanced soft assignment to 40 learned prototypes on the sphere (a discrete latent code), forcing the 16-d space to organise into many equal-mass clusters, the structure a 10-shot linear probe needs and PCA lacks. Prototypes are training targets only; the embedding is the encoder output, SIGReg still prevents collapse.
# TAGS: objective, target-encoder, predictor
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

def make_view(x, gen, max_drop=6, shift=True):
    # Vectorised: per-sample shift by up to 1 pixel, then drop 0..max_drop of 16 2x2 patches (per sample).
    B = x.shape[0]
    img = x.view(B, 8, 8)
    if shift:
        pad = F.pad(img, (1, 1, 1, 1))
        dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
        ar = torch.arange(8)
        ys = (dy[:, None] + ar)[:, :, None]; xs = (dx[:, None] + ar)[:, None, :]
        img = pad[torch.arange(B)[:, None, None], ys, xs]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(0, max_drop + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=2e-3, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr


def sinkhorn(scores, eps=0.05, iters=3):
    # Balanced soft assignment (Sinkhorn-Knopp): every prototype gets equal mass in the batch.
    Q = torch.exp((scores - scores.max()) / eps).t()      # (K, B)
    Q = Q / Q.sum()
    K, B = Q.shape
    for _ in range(iters):
        Q = Q / Q.sum(1, keepdim=True) / K
        Q = Q / Q.sum(0, keepdim=True) / B
    return (Q * B).t()                                    # (B, K), rows sum to 1

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    K = 40
    protos = nn.Parameter(F.normalize(torch.randn(K, EMB_DIM), dim=1))
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW([{'params': list(enc.parameters()) + list(pred.parameters())},
                             {'params': [protos], 'weight_decay': 0.0}], lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt)
    lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85; step = 0; tau = 0.1
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, N, (256,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        C = F.normalize(protos, dim=1)
        with torch.no_grad():
            target = tgt(clean_view(b))
            q = sinkhorn(F.normalize(target, dim=1) @ C.detach().t())
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, target) + F.mse_loss(pb, target) \
            + 0.5 * (F.mse_loss(pa, zb.detach()) + F.mse_loss(pb, za.detach()))
        w_code = 0.0 if frac < 0.1 else 0.3
        la = F.log_softmax(F.normalize(pa, dim=1) @ C.t() / tau, 1)
        lb = F.log_softmax(F.normalize(pb, dim=1) @ C.t() / tau, 1)
        loss_code = -(q * (la + lb)).sum(1).mean() / 2
        loss = (1 - lam) * (loss_pred + w_code * loss_code) + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        with torch.no_grad():
            m = 0.98
            for pt, po in zip(tgt.parameters(), enc.parameters()): pt.mul_(m).add_(po, alpha=1 - m)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
