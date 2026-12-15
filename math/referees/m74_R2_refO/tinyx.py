import mpmath as mp
mp.mp.dps=200
F=lambda x:(1+mp.e**(-2*x/(3-2*x)))/(2*mp.sqrt(3-2*x))-2*mp.e**(-x/(2*(3-x)))/mp.sqrt(3-x)+1/mp.sqrt(3)
c=mp.sqrt(2*mp.pi/3)*35/mp.mpf(3888)
for k in range(1,16):
    x=mp.mpf(10)**-k; print(k, mp.nstr((mp.sqrt(2*mp.pi)*F(x)-c*x**4)/x**5,12))
# Taylor coeffs of sqrt(2pi)F
print([mp.nstr(v,12) for v in mp.taylor(lambda x: mp.sqrt(2*mp.pi)*F(x),0,6)])
# worst ratio on fine grid
print(max(abs(mp.sqrt(2*mp.pi)*F(x)-c*x**4)/x**5 for x in mp.linspace(mp.mpf(1)/10**6,1,5001)))
