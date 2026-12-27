from build import *
from functools import lru_cache
@lru_cache(None)
def rows(m,d,extra):
    sets=[]
    for r in range(2,6):
        for I in combinations(range(m-d),r):
            u=nullspace([(1,j,N[j+d]-N[j],N[j] if extra=='n' else j*j if extra=='square' else 0) for j in I])
            if u:
                a=[0]*(m-d)
                for j,v in zip(I,u):a[j]=v
                sets.append(tuple(a))
    return sets
def dot(x,y):return sum(p*q for p,q in zip(x,y))
def bounds(m,d,x,y,extra):
    X=[F,L,Q][x][max(d,0):]
    Y=[F,L,Q][y][max(-d,0):]
    d=abs(d)
    obs=[(dot(r,X),dot(r,Y),sum(map(abs,r))) for r in rows(m,d,extra)]
    terms=[]
    for (u,v,s),(w,z,t) in combinations(obs,2):
        if u*z==w*v:continue
        terms.append(((s*abs(z)+t*abs(v))//(2*abs(u*z-w*v)),(s*abs(w)+t*abs(u))//(2*abs(u*z-w*v))))
    assert terms
    a,b=[min(L) for L in zip(*terms)]
    for p,q in product(range(1,a+1),range(-b,b+1)):
        if not q:continue
        err=max(R(abs(u*p+v*q),s) for u,v,s in obs)
        if err<=R(1,2):yield (x,y,d,p,q,err)
for m,extra,lag in [(7,'',2),(8,'',3),(8,'n',2),(8,'square',2)]:
    valid=[]
    for x,y in combinations(range(3),2):
        for d in range(-lag,lag+1):
            valid.extend((d,*v) for v in bounds(m,d,x,y,extra))
    print(m,extra,lag,valid)
    assert len(valid)==1 and valid[0][:6]==(2,0,1,2,1,2)

