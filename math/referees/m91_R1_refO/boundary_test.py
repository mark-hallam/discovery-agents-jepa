# Objection test: attack.py flagged 'nopos' at lam = lam_c exactly. Check with mpmath whether tau(lam_c)=thr exactly.
import mpmath as mp
mp.mp.dps=50
thr=mp.sqrt(2)-mp.mpf(1)/2
for eps in [mp.mpf('0.1'),mp.mpf('0.5')]:
    lamc=4*eps/(4*eps+mp.sqrt(mp.pi)*thr)
    tau=4*(1-lamc)*eps/(lamc*mp.sqrt(mp.pi))
    print(eps, tau-thr)
