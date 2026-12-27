"""Independent check for the first m+2 arrivals in an initially empty M/M/m. Python standard library.
Every event path is counted. The coefficients returned by tail() multiply exp(-r D).
"""
from fractions import Fraction as F
from collections import defaultdict
from math import factorial

def add(c,k,x):
    c[k]+=x
    if not c[k]:del c[k]

def tail(rates,D):
    if not rates:return {}
    # Densities are sums of c t^p exp(-r t). Convolve with each successive exponential.
    q={(rates[0],0):rates[0]}
    for s in rates[1:]:
        z=defaultdict(F)
        for (r,p),c in q.items():
            d=r-s
            if d==0:
                add(z,(s,p+1),c*s/(p+1))
            else:
                h=c*s*factorial(p)/d**(p+1)
                add(z,(s,0),h)
                for j in range(p+1):add(z,(r,j),-h*d**j/factorial(j))
        q=z
    z=defaultdict(F)
    for (r,p),c in q.items():
        h=c*factorial(p)/r**(p+1)
        add(z,r,h*sum((r*D)**j/factorial(j) for j in range(p+1)))
    return z

def all_paths(m,lam,lifo,D):
    n=m+2
    late=defaultdict(F)
    score=weight=F(0);count=0
    def walk(k,active,queue,p,rates):
        nonlocal weight,count,score
        if k==n and not active:
            count+=1
            weight+=p
            for l in rates:
                h=p
                for r in l:h*=r/(r+1/D)
                score+=h
                for v,c in tail(l,D).items():add(late,v,p*c)
            return
        total=F(len(active))+(lam if k<n else 0)
        rates=tuple(l+(total,) if i in queue else l for i,l in enumerate(rates))
        if k<n:
            a,b=active,queue
            if len(a)<m:a=a+(k,)
            else:b=b+(k,)
            walk(k+1,a,b,p*lam/total,rates)
        for i in active:
            a=tuple(j for j in active if j!=i);b=queue
            if b:
                a=a+(b[-1] if lifo else b[0],)
                b=b[:-1] if lifo else b[1:]
            walk(k,a,b,p/total,rates)
    walk(0,(),(),F(1),((),)*n)
    assert weight==1
    return score,late,count

def run(m,lam,D):
    sf,f,k=all_paths(m,lam,False,D)
    sl,l,h=all_paths(m,lam,True,D)
    assert k==h
    inc=defaultdict(F,l)
    for r,t in f.items():add(inc,r,-t)
    rate=F(m)
    p=lam/(lam+m)
    for i in range(1,m+1):p*=lam/(lam+i)
    s=1/D
    assert sl-sf==p*rate*s*s/((rate+s)**2*(rate+lam+s))
    q=p*rate/(lam*lam)
    assert inc=={rate:q*(rate*lam*D-rate-lam),rate+lam:q*(rate+lam)}
    if m==2 and lam==1 and D==F(5,2):
        assert sl-sf==F(5,5508)
        assert inc=={2:F(2,9),3:F(1,3)}
        print('E late FCFS',dict(f),'LCFS',dict(l))
    print('m',m,'lambda',lam,'D',D,'paths',k,'score increase',sl-sf,'late increase coefficients',dict(inc))

if __name__=='__main__':
    for m in (1,2,3):
        for lam in (F(1),F(2,5)):
            run(m,lam,F(5,2))
