"""Thesis [1], printed pp. 22, 50--53, 77. Python 3 standard library.
Exact finite checks. The general statements are proved in the accompanying note.
"""
from collections import defaultdict
import csv
from fractions import Fraction as F
from functools import lru_cache
from math import comb

def slots(a,u,m):
    # Service durations in order of service starts, independent of request identity.
    s=[]
    free=[0]*m
    for t,p in zip(a,u):
        x=max(t,min(free))
        free[free.index(min(free))]=x+p
        s.append(x)
    return tuple(s)

def order(a,s,lifo):
    pending=[];p=[];j=0
    for t in s:
        while j<len(a) and a[j]<=t:
            pending.append(j)
            j+=1
        p.append(pending.pop(-1 if lifo else 0))
    return tuple(p)

def waits(a,s,p):
    w=[0]*len(a)
    for t,i in zip(s,p):
        w[i]=t-a[i]
    assert min(w)>=0
    return tuple(w)

def all_orders(a,s,p=()):
    if len(p)==len(a):
        yield p
    else:
        for i,t in enumerate(a):
            if t<=s[len(p)] and i not in p:
                yield from all_orders(a,s,p+(i,))

def stats(w):
    x=sorted(w,reverse=True)
    # D=1/ln 2 gives exact scores 2^(-w) for integer waits.
    return [sum(x[:h]) for h in range(1,len(x)+1)]+[sum(u*u for u in x),sum(F(1,2**u) for u in x)]

def check_profiles():
    examples=[
        ((0,1,2,3,4,5,6,7), (4,)*8, 2),
        ((0,1,2,3,4,5,6,7), (8,)*8, 1),
        ((0,1,2,3,4,5,6,7,8,9), (11,9,5,6,4,4,2,8,1,5), 3),
        ((0,0,1,2,2,3,4,4,5), (5,4,8,2,3,4,5,2,1), 2)]
    for a,u,m in examples:
        s=slots(a,u,m)
        fw=waits(a,s,order(a,s,False));lw=waits(a,s,order(a,s,True))
        lower=stats(fw);upper=stats(lw)
        count=0
        for p in all_orders(a,s):
            count+=1
            w=waits(a,s,p);v=stats(w)
            assert all(l<=t<=h for l,t,h in zip(lower,v,upper))
            assert sum(w)==sum(fw)==sum(lw)
            if v[-1]==lower[-1]:assert sorted(w)==sorted(fw)
            if v[-1]==upper[-1]:assert sorted(w)==sorted(lw)
        for d in range(max(lw)+1):
            e=sum(x>d for x in lw)
            f=sum(x>d for x in fw)
            assert e-f<=len(a)-m-e
        print("Majorization check",len(a),"jobs",m,"servers",count,"feasible permutations")

def check_pairs():
    with open('fairness-pairs.csv','w',encoding='utf-8',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['r','request','source','arrival','FCFS_start','LCFS_start','FCFS_wait','LCFS_wait'])
        for r in [1,2,3,5,9,20,50]:
            a=(0,1)+tuple(k for j in range(r) for k in (4*j+2,4*j+3))
            n=len(a);s=slots(a,(4,)*n,2)
            assert s==(0,1)+tuple(k for j in range(r) for k in (4*j+4,4*j+5))
            fw=waits(a,s,order(a,s,False));lw=waits(a,s,order(a,s,True))
            assert fw==(0,0)+(2,2)*r and lw==(0,0)+(3,1)*r
            assert sum(w>F(5,2) for w in fw)==0
            assert sum(w>F(5,2) for w in lw)==(n-2)//2==r
            assert sum(fw)==sum(lw)==4*r
            assert sum(x*x-y*y for x,y in zip(lw,fw))==2*r
            for i,(t,f,l) in enumerate(zip(a,fw,lw)):
                writer.writerow([r,i+1,'AB'[i%2],t,t+f,t+l,f,l])
        print("Paired cycles checked r =",[1,2,3,5,9,20,50])

def by_size(lam,m=2,n=5):
    """Occupancy just before each arrival. Single-server service rate is 1."""
    d={0:F(1)}
    w=[]
    for k in range(n):
        w.append(sum(max(i-m+1,0)*q for i,q in d.items())/m)
        if k==n-1:break
        a=defaultdict(F)
        for i,p in d.items():
            for c in range(i+1,-1,-1):
                chance=lam/(lam+min(c,m))
                a[c]+=p*chance
                p*=1-chance
        assert sum(a.values())==1
        d=a
    gain=sum(max(i-m,0)*q for i,q in d.items())/m
    return w,gain

def by_order(lam,lifo,m=2,n=5,discount=F(2,5)):
    """Independent event tree keeping job identities. Exact means and E[exp(-W/D)].
    Each active job departs at rate 1. Stop arrivals after job n. All event paths included.
    """
    @lru_cache(maxsize=None)
    def rec(k,active,pending):
        if k==n and not active:
            return (F(0),)*n,(F(1),)*n
        events=[]
        if k<n:
            a,b=active,pending
            if len(a)<m:a=a+(k,)
            else:b=b+(k,)
            events.append((lam,k+1,a,b))
        for i in active:
            a=tuple(j for j in active if j!=i);b=pending
            if b:
                a=a+(b[-1] if lifo else b[0],)
                b=b[:-1] if lifo else b[1:]
            events.append((F(1),k,tuple(sorted(a)),b))
        rate=sum(v for v,*_ in events)
        w=[F(0)]*n;g=[F(0)]*n
        for v,k1,a,b in events:
            y,z=rec(k1,a,b)
            for j in range(n):
                w[j]+=v*y[j]/rate
                g[j]+=v*z[j]/rate
        for j in pending:
            w[j]+=1/rate
            g[j]*=rate/(rate+discount)
        return tuple(w),tuple(g)
    return rec(0,(),())

def gap(w):
    return (w[0]+w[4])/2-(w[1]+w[2]+w[3])/3

def check_mm():
    with open('fairness-MM2.csv','w',encoding='utf-8',newline='') as out:
        wr=csv.writer(out)
        wr.writerow(['lambda','policy','EW1','EW2','EW3','EW4','EW5','user_A_minus_B','expected_total_score_at_D_5over2'])
        for rate,df,dl in [(F(2,5),-F(383,2667168),-F(14173,2667168)),
                           (F(1,2),F(413,337500),-F(2687,337500))]:
            wf,gain=by_size(rate)
            f,sf=by_order(rate,False);l,sl=by_order(rate,True)
            assert wf==list(f) and sum(f)==sum(l) and f[4]-l[4]==gain>0
            assert gap(f)==df and gap(l)==dl and df-dl==F(5,6)*gain
            assert sum(sl)>sum(sf)
            print("MM2",rate,"gap first",df,"gap last",dl,"last job gain",gain)
            wr.writerow([rate,'FCFS',*f,df,sum(sf)])
            wr.writerow([rate,'LCFS',*l,dl,sum(sl)])
    lo,hi=F(2,5),F(1,2)
    for _ in range(43):
        r=(lo+hi)/2
        if gap(by_size(r)[0])<0:lo=r
        else:hi=r
    assert gap(by_size(lo)[0])<0<gap(by_size(hi)[0])
    print("FCFS equal-means root bracket",lo,hi,round(float((lo+hi)/2),12))

if __name__=='__main__':
    check_profiles()
    check_pairs()
    check_mm()
