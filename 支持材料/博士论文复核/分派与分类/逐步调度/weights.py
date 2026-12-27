"""Interval verification with rational comparisons, no float decisions."""
from fractions import Fraction as F
from math import floor,ceil
from functools import lru_cache
import csv
NAMES="ABCDE"
RAW=((4,3,6),(8,8,6),(11,4,7),(6,1,9),(1,1,8),(7,8,5),(7,7,9),(5,12,9),(4,9,1),(10,10,3))
GREEDY="BDCEAAEBCD"
LEFT=(11,11,16,15,10)
RIGHT=(10,13,12,15,13)
YA=((8,9,13),(9,15,15),(15,13,8),(18,18,9),(13,8,18))
Z=10**16
def band(lo,hi):
    assert lo<=hi
    return F(floor(lo*Z),Z),F(ceil(hi*Z),Z)
@lru_cache(None)
def logunit(t):
    assert 1<=t<=2
    u=F(t-1,t+1)
    n=20
    partial=sum(2*u**(2*j+1)/(2*j+1) for j in range(n))
    return partial,partial+2*u**(2*n+1)/((2*n+1)*(1-u*u))
@lru_cache(None)
def ln(t):
    assert t>=1
    k=0
    while t>2:
        t=F(t,2)
        k+=1
    return band(*(a+k*b for a,b in zip(logunit(t),logunit(2))))
def add(seq):
    return tuple(map(sum,zip(*seq)))
def probs(L):
    c,d=add(L)
    assert d>=c>0
    return [(F(a,d),min(F(1),F(b,c))) for a,b in L]
def H(L):
    low=high=F(0)
    for a,b in probs(L):
        if a==b==0:continue
        assert 0<a<=b<=1
        low+=a*ln(1/b)[0]
        high+=b*ln(1/a)[1]
    return band(low,high)
@lru_cache(None)
def deficit(col):
    a,b=H([(t,t) for t in col])
    u,v=ln(F(5))
    assert u>b
    return u-b,v-a
def entweights(x):
    return probs([deficit(tuple(sorted(c))) for c in zip(*x)])
def score(x,w):
    loads=[add([(v*a,v*b) for v,(a,b) in zip(row,w)]) for row in x]
    return H(loads)
def newstate(x,k,t):
    return [tuple(a+b for a,b in zip(row,t)) if i==k else row for i,row in enumerate(x)]
def display(p):
    return f'{float((p[0]+p[1])/2):.9f}'
def run(tasks,greedy,name,order="BDCEA"):
    x=[(0,0,0)]*5
    y=x.copy()
    bestgap=F(2)
    with open(name+".csv","w",newline="") as f:
        wr=csv.writer(f)
        wr.writerow(["id","CPU","RAM","disk","RR","chosen","weight_mode","H_old","H_A","H_B","H_C","H_D","H_E","winning_margin_lower"])
        for i,(t,m) in enumerate(zip(tasks,greedy)):
            j=NAMES.index(m)
            x=newstate(x,NAMES.index(order[i%5]),t)
            choices=[newstate(y,k,t) for k in range(5)]
            old=(F(0),F(0)) if not i else score(y,entweights(y))
            for mode in ("new","previous"):
                if i==0 and mode=="previous":continue
                cand=[score(v,entweights(v if mode=="new" else y)) for v in choices]
                same=[k for k in range(5) if y[k]==y[j]]
                assert j==min(same,key=lambda k:order.index(NAMES[k]))
                assert all(cand[k]==cand[j] for k in same)
                others=[p[1] for k,p in enumerate(cand) if k not in same]
                if i:
                    delta=cand[j][0]-max([old[1]]+others)
                    assert delta>0,(i,m,mode,delta,list(map(display,cand)))
                    bestgap=min(bestgap,delta)
                wr.writerow([i+1,*t,order[i%5],m,mode,display(old),*map(display,cand),str(delta) if i else "initial"])
            y=choices[j]
    print(name,"#tasks",len(tasks),"min margin >",float(floor(bestgap*10**8)/10**8))
    assert len(tasks)==len(greedy)
    assert all(min(t)>0 for t in tasks)
    assert x==[(t,t,t) for t in LEFT]
    assert tuple(y)==YA
    for i,(v,w) in enumerate(zip((x,y),(LEFT,RIGHT))):
        assert all(sum(row)==3*t for row,t in zip(v,w))
        assert len({tuple(sorted(c)) for c in zip(*v)})==1
        col=[r[0] for r in v]
        assert sum(col)==63
        print("state",v,"workload H",display(score(v,entweights(v))),"individual H",display(H([(t,t) for t in col])),"max",max(col),"Q",F(5*sum(t*t for t in col)-63**2,5))
    return bestgap

def expanded(u):
    d=(12,-12,4,-4,-20)
    start=[tuple(v+a*u for v in t) for t,a in zip(RAW[:5],d)]
    end=[tuple(v-(8+a)*u for v in t) for t,a in zip(RAW[5:],d)]
    return start+[(u,u,u)]*40+end,GREEDY[:5]+'A'*40+GREEDY[5:]

if __name__=="__main__":
    assert run(RAW,GREEDY,"ten")>F(1,100)
    assert run(*expanded(F(1,40)),"fifty")>F(1,100000)

