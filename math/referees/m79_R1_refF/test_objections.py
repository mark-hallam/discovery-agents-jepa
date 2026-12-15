#!/usr/bin/env python3
"""Referee refF: targeted objection tests for m79/R1 (run: python3 -I test_objections.py)."""
import math, numpy as np
from scipy.special import hyp1f1
SQ2PI, SQPI = math.sqrt(2*math.pi), math.sqrt(math.pi)
TAU = SQ2PI - SQPI/2; S0 = SQ2PI*(1-math.sqrt(2)+1/math.sqrt(3))
def SIG(F, mu, d):
    D2 = ((F[:,None,:]-F[None,:,:])**2).sum(-1); n2 = (F**2).sum(-1)
    return SQ2PI*mu@hyp1f1(.5,d/2,-D2/2)@mu - 2*SQPI*mu@hyp1f1(.5,d/2,-n2/4) + SQ2PI/math.sqrt(3)
def Lpred(F, G, P): return float(np.einsum("xy,xyk->", P, (G[:,None,:]-F[None,:,:])**2))

# O2: the author's own witness D2 on a NON-exchangeable chain (fixed, exact numbers), d=2.
K = np.array([[.1,.8,.1],[.1,.1,.8],[.8,.1,.1]]); mu = np.ones(3)/3; P = mu[:,None]*K   # doubly stochastic, not symmetric
Q = P/np.sqrt(np.outer(mu,mu)); sm = np.sqrt(mu)
U,s,Vt = np.linalg.svd(Q-np.outer(sm,sm)); rho = s[0]; a = U[:,0]/sm; b = Vt[0]/sm
ev = np.linalg.eigvalsh((Q+Q.T)/2 - np.outer(sm,sm)); rho_s = max(abs(ev))
print("O2 chain: rho_m=%.6f rho_s=%.6f  E a(x)b(x')=%.6f" % (rho, rho_s, a@P@b))
d=2; al=1.0; be = al*d*(1-rho**2)*1.02/TAU    # 2% above the claimed threshold
ok = False
for eps in [1e-1, 3e-2, 1e-2, 1e-3]:
    F = np.stack([eps*b, eps**2*a],1); G = np.stack([rho*F[:,1]/eps, np.zeros(3)],1)
    L = Lpred(F,G,P); dJ = al*L + be*(SIG(F,mu,d)-S0)
    print("   eps=%g  L_pred=%.12g  formula eps^2(1-rho^2)+eps^4=%.12g  J-J0=%.4e" % (eps, L, eps**2*(1-rho**2)+eps**4, dJ))
    assert abs(L-(eps**2*(1-rho**2)+eps**4)) < 1e-12*max(1,L/eps**4)
    ok |= dJ < 0
print("   author's witness gives J<J0 for small eps:", ok)
be2 = al*d*(1-rho**2)/TAU   # exactly at threshold: witness must NOT beat collapse (C)
for eps in [1e-1, 1e-2, 1e-3]:
    F = np.stack([eps*b, eps**2*a],1); G = np.stack([rho*F[:,1]/eps, np.zeros(3)],1)
    assert al*Lpred(F,G,P) + be2*(SIG(F,mu,d)-S0) >= 0
print("   at exact threshold the same witness has J>=J0: True")

# O4: title's unqualified 'iff' in d=1 when rho_s<rho_m.  3-cycle x'=x+1 mod 3: rho_m=1, rho_s=1/2.
P3 = np.roll(np.eye(3),1,axis=1)/3; mu3 = np.ones(3)/3
al, be = 1.0, 0.3     # alpha(1-rho_s^2)=0.75 >= beta*tau=0.486 (so (D,d=1) is silent); alpha*d*(1-rho_m^2)=0 < beta*tau
for eps in [1.0, .1, .01]:
    f = eps*np.array([-1.,0.,1.])[:,None]*math.sqrt(1.5); gof = np.roll(f,-1,axis=0)  # g(f(x)) = f(x+1), g a function of z since f injective
    print("O4 d=1 3-cycle eps=%g: L_pred=%.3g  J-J0=%.4e" % (eps, Lpred(f,gof,P3), al*Lpred(f,gof,P3)+be*(SIG(f,mu3,1)-S0)))
print("   => collapse is NOT optimal here, as the rho_m (title) condition predicts; no contradiction with the statement.")

# O5: remark 'EP_N carries a factor N' is only a remark; E[EP_N] = N*S + int (1-|psi|^2) w, extra term >= 0 (not claimed).
