# Objection to item 6 ("if 0<lam<=1 and M PSD: (W,b) global minimiser  <=>  Wx+b=0 a.s."), 'if' direction.
# Exact instance: n=d=1, x = 0 a.s., x' = +1/-1 w.p. 1/2, lam = 1/2, (W,b) = (1,0), instance (P).
# Then Sigma=0, D=1, M=(1-lam)D-(lam c/d)Sigma = 1/2 >= 0, z = Wx+b = 0 a.s., z' = x'.
import mpmath as mp
mp.mp.dps = 30
lam = mp.mpf(1)/2
S0 = mp.quad(lambda t: (1-mp.e**(-t*t/2))**2*mp.e**(-t*t/2), [-mp.inf, 0, mp.inf])   # S of the constant 0 = SIGReg(z), d=1
pred = mp.mpf(1)                     # E|z-z'|^2 = E|x'|^2 = 1
L_W = (1-lam)*pred+lam*S0            # L(1,0)
L_0 = lam*S0                         # L(0,0): z=z'=0
print("M =", (1-lam)*1, " L(1,0) =", L_W, " L(0,0) =", L_0, " difference =", L_W-L_0)
print("objection confirmed:", L_W > L_0)
