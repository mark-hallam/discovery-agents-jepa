# High-precision check of (c) exactly at lam = lam*_id, d=1 (u=+-1 exact), random discrete data, along v* (worst direction)
import mpmath as mp, random
mp.mp.dps=60; random.seed(7)
P2=mp.sqrt(2*mp.pi); P=mp.sqrt(mp.pi); c0=P2-P/2; S0=P2-2*P+mp.sqrt(2*mp.pi/3)
def S(v,p):
    return P2*sum(p[i]*p[j]*mp.e**(-(v[i]-v[j])**2/2) for i in range(len(v)) for j in range(len(v)))-2*P*sum(p[i]*mp.e**(-v[i]**2/4) for i in range(len(v)))+mp.sqrt(2*mp.pi/3)
worst=mp.inf; cnt=0
for t in range(40):
    k=random.randint(2,5)
    xs=[mp.mpf(random.gauss(0,1)) for _ in range(k)]; xps=[mp.mpf(random.gauss(0,1))*0.7+xs[i]*mp.mpf(random.uniform(-1,1)) for i in range(k)]
    xs+= [-a for a in xs]; xps+=[-a for a in xps]; p=[mp.mpf(1)/(2*k)]*(2*k)
    Sx=sum(p[i]*xs[i]**2 for i in range(2*k)); Sxp=sum(p[i]*xps[i]**2 for i in range(2*k)); Kk=sum(p[i]*xs[i]*xps[i] for i in range(2*k))
    D=Sx+Sxp-2*Kk; Sb=(Sx+Sxp)/2; mu=D/Sb; lam=mu/(mu+c0)  # n=1,d=1
    for w in [mp.mpf('1e-6'),mp.mpf('1e-3'),mp.mpf('0.1'),mp.mpf(1),mp.mpf(10)]:
        L=(1-lam)*w**2*D+lam*(S([w*a for a in xs],p)+S([w*a for a in xps],p))/2
        m=(L-lam*S0)/w**4 if w<1 else L-lam*S0; worst=min(worst,m); cnt+=1
print("tests",cnt,"min normalized margin",mp.nstr(worst,10),"(positive => (c) holds strictly at threshold)")
