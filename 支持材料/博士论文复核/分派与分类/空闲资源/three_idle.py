"""Five servers, capacity test. Loads measured in percentage points."""
from math import log,prod,exp
from fractions import Fraction as F

# Equal resource columns yield the scalar case for every admission candidate.
def H(v):
    return -sum(a/sum(v)*log(a/sum(v)) for a in v if a)
def less_after(z,before):
    # H(z) < H(before). Cross multiplication after exponentiating.
    s,t=sum(z),sum(before)
    a,b=prod(x**x for x in z if x),prod(x**x for x in before if x)
    return (s**s)**t*b**s < (t**t)**s*a**t

old=(1,1,0,0,0)
for i in range(5):
    z=list(old)
    z[i]+=10
    assert less_after(z,old)
    print('ABCDE'[i],z,H(z))
# If any earlier loads may be redistributed, each of the three totals is still 12,
# and at least 10 is on the destination. Its share is at least 5/6.
upper=(20,1,1,1,1)
assert 24*6**5 < 2**6*5**5 and less_after(upper,old)
print('post-migration upper', H(upper),'old',H(old))
print('integer test',24*6**5,2**6*5**5)
p=F(4,4+1)*F(4,4+2)
assert p==F(8,15)
print('probability of both still active',p)
print('mean delay lower bound in mean service times, ongoing arrivals',p/6)
print('if arrivals stop after three, minimum mean delay',p/2)
print('if arrivals stop after three, late probability lower bound for D=1/mu',float(p)*exp(-2))

