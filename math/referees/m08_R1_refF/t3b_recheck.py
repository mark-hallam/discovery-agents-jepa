#!/usr/bin/env python3
# Follow-up to attack.py T3 "FAIL" at (d,k)=(2,1): the QP over centred Gaussian scale mixtures returned a value 8.4e-6 BELOW m.
# Hypothesis: Gauss-Jacobi quadrature (200 nodes) cannot resolve kernels with scales v up to 1e5 near B=0, and the QP exploits
# the error.  Test: (i) re-solve QP with v capped at 1e3 and 400 nodes in variable r=sqrt(B); (ii) evaluate the returned mixture
# with adaptive mpmath quadrature in r and compare to m.
import math, numpy as np, mpmath as mp
from scipy import special, optimize
mp.mp.dps = 20
rng = np.random.default_rng(1)
def m_dk(d,k):
    a,b = mp.mpf(k)/2, mp.mpf(d-k)/2
    N = lambda s: mp.gamma(a+b)/mp.gamma(a)*mp.exp(-s*s)*mp.hyperu(b, mp.mpf(3)/2-a, s*s)
    return mp.sqrt(2*mp.pi/3) - 2*mp.quad(lambda s: N(s)**2/N(s/mp.sqrt(2)), [0,1e-6,1e-3,0.05,0.3,1,2,4,8,14])
def exact_value(d,k,V,p):
    # SIGReg_pop of sum p_i N(0, v_i P_V): E_r[ sum_ij p_i p_j sqrt(2pi/(1+r^2(vi+vj))) - 2 sum_i p_i sqrt(2pi/(2+r^2 vi)) ] + sqrt(2pi/3)
    a,b = mp.mpf(k)/2, mp.mpf(d-k)/2
    dens = lambda r: 2*r**(2*a-1)*(1-r*r)**(b-1)/mp.beta(a,b)
    V = [mp.mpf(float(v)) for v in V]; p = [mp.mpf(float(x)) for x in p]
    def f(r):
        r2 = r*r
        s = sum(p[i]*p[j]*mp.sqrt(2*mp.pi/(1+r2*(V[i]+V[j]))) for i in range(len(V)) for j in range(len(V)))
        s -= 2*sum(p[i]*mp.sqrt(2*mp.pi/(2+r2*V[i])) for i in range(len(V)))
        return s*dens(r)
    brk = sorted(set([0,1]+[min(0.999,1/math.sqrt(float(v))) for v in V if v>1]+[0.001,0.01,0.1,0.5,0.9]))
    return mp.quad(f, brk) + mp.sqrt(2*mp.pi/3)
def qp(d,k,V,n):
    a,b = k/2,(d-k)/2
    x,w = special.roots_jacobi(n, b-1, 2*a-1); r=(1+x)/2
    w = w*(0.5)**(b-1+2*a-1+1)*2*(1+r)**(b-1)/special.beta(a,b); B=r*r
    K = np.einsum('q,ijq->ij', w, np.sqrt(2*np.pi/(1+B[None,None,:]*(V[:,None,None]+V[None,:,None]))))
    c = np.einsum('q,iq->i', w, np.sqrt(2*np.pi/(2+B[None,:]*V[:,None])))
    f = lambda p: p@K@p-2*c@p+math.sqrt(2*math.pi/3); nV=len(V)
    R = optimize.minimize(f, np.ones(nV)/nV, jac=lambda p:2*K@p-2*c, method='SLSQP', bounds=[(0,1)]*nV,
        constraints=[{'type':'eq','fun':lambda p:p.sum()-1,'jac':lambda p:np.ones(nV)}], options={'maxiter':3000,'ftol':1e-15})
    return R.fun, R.x
for (d,k) in [(2,1)]:
    m = m_dk(d,k)
    # (ii) original grid, original method: reproduce then evaluate exactly
    V = np.concatenate([[0,0.25,0.5,0.75,0.9], np.geomspace(1,1e5,70)])
    xg,wg = special.roots_jacobi(200,(d-k)/2-1,k/2-1); Bg=(1+xg)/2; wg=wg/wg.sum()
    K = np.einsum('q,ijq->ij', wg, np.sqrt(2*np.pi/(1+Bg[None,None,:]*(V[:,None,None]+V[None,:,None]))))
    c = np.einsum('q,iq->i', wg, np.sqrt(2*np.pi/(2+Bg[None,:]*V[:,None]))); nV=len(V)
    f = lambda p: p@K@p-2*c@p+math.sqrt(2*math.pi/3)
    R = optimize.minimize(f, np.ones(nV)/nV, jac=lambda p:2*K@p-2*c, method='SLSQP', bounds=[(0,1)]*nV,
        constraints=[{'type':'eq','fun':lambda p:p.sum()-1,'jac':lambda p:np.ones(nV)}], options={'maxiter':3000,'ftol':1e-15})
    keep = R.x > 1e-9
    ex = exact_value(d,k,V[keep],R.x[keep]/R.x[keep].sum())
    print(f"d={d},k={k}: m={mp.nstr(m,10)}  QP(quadrature)={R.fun:.10f}  same mixture, adaptive quad={mp.nstr(ex,10)}  exact-m={mp.nstr(ex-m,3)}", flush=True)
    # (i) capped grid, better quadrature
    V2 = np.concatenate([[0,0.25,0.5,0.75,0.9], np.geomspace(1,1e3,60)])
    val,p = qp(d,k,V2,400); keep=p>1e-9
    ex2 = exact_value(d,k,V2[keep],p[keep]/p[keep].sum())
    print(f"d={d},k={k}: capped grid QP={val:.10f}  adaptive quad={mp.nstr(ex2,10)}  exact-m={mp.nstr(ex2-m,3)}  mass(v<1)={p[V2<1].sum():.2e}", flush=True)
