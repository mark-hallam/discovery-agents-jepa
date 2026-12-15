import mpmath as mp
mp.mp.dps = 50
def H(x):
    return (1 + mp.exp(-2*x/(3-2*x)))/(2*mp.sqrt(3-2*x)) - 2*mp.exp(-x/(2*(3-x)))/mp.sqrt(3-x) + 1/mp.sqrt(3)
for k in (1,2,3,4,5):
    vals = [mp.diff(H, mp.mpf(i)/20, k) for i in range(0,21)]
    print(k, "min", mp.nstr(min(vals),8), "max", mp.nstr(max(vals),8), [mp.nstr(v,4) for v in vals[:3]], [mp.nstr(v,4) for v in vals[-3:]])
