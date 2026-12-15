# IDEA: Add a discrete latent target from optimal transport (SwAV-style Sinkhorn codes): the predictor must predict, from a masked+shifted context, the balanced soft assignment of the CLEAN image's embedding to 40 learned prototypes, alongside the usual latent MSE to the clean embedding. Equal-partition codes force the 16-d space into many tight, well-separated, shift/mask-invariant clusters, which is what a 10-label linear probe needs; moments-only regularisation avoids SIGReg's penalty on clusters.
# TAGS: objective, predictor, regularizer, views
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

def moment_reg(z):
    # first two moments only: zero mean, unit std (hinge), decorrelated
    zc = z - z.mean(0)
    std = torch.sqrt(zc.var(0) + 1e-4)
    var_l = F.relu(1.0 - std).mean()
    C = (zc.T @ zc) / (z.shape[0] - 1)
    off = C - torch.diag(torch.diag(C))
    return var_l + (off ** 2).sum() / z.shape[1] + (z.mean(0) ** 2).mean()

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

K_PROTO = 40

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

@torch.no_grad()
def sinkhorn(scores, eps=0.05, iters=3):
    # balanced soft assignment of a batch to prototypes (equal-partition optimal transport)
    Q = torch.exp((scores - scores.max()) / eps).T     # (K, B)
    Q /= Q.sum()
    K, B = Q.shape
    for _ in range(iters):
        Q /= Q.sum(1, keepdim=True); Q /= K
        Q /= Q.sum(0, keepdim=True); Q /= B
    return (Q * B).T                                    # (B, K) rows sum to 1

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    pred = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))  # conditioned on hidden-patch map
    protos = nn.Parameter(F.normalize(torch.randn(K_PROTO, EMB_DIM), dim=1))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()) + [protos], lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); N = len(Xt); tau = 0.1
    t0 = time.time(); steps = 0
    while True:
        el = time.time() - t0
        if el + 3 * el / max(steps, 1) > time_budget_s * 0.8: break
        steps += 1
        with torch.no_grad(): protos.data = F.normalize(protos.data, dim=1)
        b = Xt[torch.randint(0, N, (256,), generator=gen)]
        n_drop = int(torch.randint(2, 7, (1,), generator=gen))
        va, keep = make_view(b, gen, n_drop)
        Z = enc(torch.cat([va, clean_view(b)], 0))
        za, zc = Z.split(256, 0)
        p = pred(torch.cat([za, 1 - keep], 1))
        loss_lat = F.mse_loss(p, zc)
        P = F.normalize(protos, dim=1)
        s_c = F.normalize(zc, dim=1) @ P.T; s_a = F.normalize(za, dim=1) @ P.T; s_p = F.normalize(p, dim=1) @ P.T
        q_c, q_a = sinkhorn(s_c), sinkhorn(s_a)
        # swapped prediction of codes: context(predicted) -> clean codes, clean -> context codes
        loss_code = -(q_c * F.log_softmax(s_p / tau, 1)).sum(1).mean() - (q_a * F.log_softmax(s_c / tau, 1)).sum(1).mean()
        w_code = min(1.0, steps / 200) * 0.5
        loss = loss_lat + w_code * loss_code + moment_reg(zc) + 0.5 * moment_reg(za)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
