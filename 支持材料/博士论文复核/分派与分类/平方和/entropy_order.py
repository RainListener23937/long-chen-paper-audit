"""Exact outward bounds. Five loads may be any nonnegative real numbers."""
from fractions import Fraction as F
from math import log
def logrange(x,n=32):
    u=(F(x)-1)/(F(x)+1)
    assert 0<u<1
    lo=2*sum(u**(2*k+1)/(2*k+1) for k in range(n))
    return lo,lo+2*u**(2*n+1)/(2*n+1)/(1-u*u)
ln5low,ln5high=logrange(5)
mlo,mhi=F('12.55'),F('12.65')
a,b=F(5,12),F(2,3)
def bound(q,h):
    q,h=F(q),F(h)
    qlo,qhi=q-F('.05'),q+F('.05')
    dlo,dhi=ln5low-h-F('.00005'),ln5high-h+F('.00005')
    assert qhi < mlo**2/4 and 5*dhi<a/4
    return (ln5low-b*qhi/(5*mlo**2),ln5high-a*qlo/(5*mhi**2),
            5*mlo**2*dlo/b,5*mhi**2*dhi/a)
left=bound('29.2','1.5914')
right=bound('13.2','1.6010')
print("Bounds from Q to H, followed by bounds from H to Q (screen rounded):")
for out in left,right: print(' '.join(f'{float(x):.12f}' for x in out))
assert left[1] < F('1.5943') < F('1.5982') < right[0]
assert left[2] > F('21.24') > F('16.30') > right[3]
def entropy(xs):
    return -sum(x/sum(xs)*log(x/sum(xs)) for x in xs)
def sqdev(xs):
    return sum((x-sum(xs)/len(xs))**2 for x in xs)
x=(10,11,11,15,16)
y=(8,13,14,14,14)
print("Example showing disagreement at other observed pairs:")
for v in (x,y):print(v,entropy(v),sqdev(v))
# H(x) > H(y) iff the product of z_i**z_i is smaller, for same total.
def power(v):
    n=1
    for x in v:n*=x**x
    return n
assert sum(x)==sum(y)
assert power(x)<power(y) and sum(a*a for a in x)>sum(a*a for a in y)

