"""对前六档作精确有理数检验。接收原图前六档，不读末两档。"""
from fractions import Fraction as F
from itertools import combinations,product
from math import gcd

def choices(limit=4,full=False):
    for x,y in combinations('FLQ',2):
        for t,p,q in product(range(-2,3),range(1,limit+1),range(-limit,limit+1)):
            if q and (gcd(p,abs(q))==1 if full else min(p,abs(q))==1):yield x,y,t,p,q

def arrays(N,V,rule):
    x,y,t,p,q=rule
    ij=[(i+max(0,t),i+max(0,-t))for i in range(len(N)-abs(t))]
    return [p*V[x][j]+q*V[y][k] for j,k in ij],[abs(N[j]-N[k])for j,k in ij]

def fit(N,V,rule,stepa=10,stepb=1,stepc=1,limit=10):
    # z, A, B 均以十分之一为单位，A步长10即整分。候选C的刻度是1/10。
    assert stepa>=stepb
    z,d=arrays(N,V,rule)
    m=len(z); u=sum(range(m)); v=sum(i*i for i in range(m))
    W=rule[3]+abs(rule[4])
    def sides(x,y,s):
        a=x//(y*s)*s
        return (a,a+s) if a*y!=x else (a,)
    # A给定时，B在条件最优实数的左右网格。A离连续解超过一格则不可能胜过最近网格，
    # 因为最近 A,B 的增量上界为 (m-u²/v)stepa²/4+v stepb²/4。
    assert 3*(m*v-u*u)*stepa**2>v*v*stepb**2
    for c in range(-limit,limit+1,stepc)if any(d) else [0]:
        y=[10*t-c*r for t,r in zip(z,d)]
        sy=sum(y); iy=sum(i*y[i]for i in range(m))
        for a in sides(sy*v-iy*u,m*v-u*u,stepa):
            for b in sides(iy-a*u,v,stepb):
                e=tuple(v-a-i*b for i,v in enumerate(y))
                yield F(sum(k*k for k in e),m*100*W*W),rule,F(a,10),F(b,10),F(c,10),tuple(F(i,10)for i in e)

def search(N,V,limit=4,full=False,**kw):
    assert len(N)==6 and all(len(v)==6 for v in V.values())
    allfits=[]
    for rule in choices(limit,full):
        r=sorted(fit(N,V,rule,**kw));allfits.extend(r)
    return sorted(allfits)
