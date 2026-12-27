"""One input for the two scalar and two vector routes.
Every comparison of entropies uses rigorous rational intervals.
"""
from fractions import Fraction as F
from functools import lru_cache
import csv
from weights import NAMES, LEFT, RIGHT, entweights, score, H, newstate, display
from alternatives import metrics, better

# First and last five jobs. The fifty-job extension is defined in units of 1/200.
TEN=((8,8,8),(2,2,2),(9,9,9),(5,8,8),(2,8,2),
     (8,8,8),(9,9,9),(6,6,6),(6,3,3),(8,2,8))
BIG=((1612,1612,1612),(380,380,380),(1796,1796,1796),(1004,1604,1604),(388,1588,388),
     (1580,1580,1580),(1812,1812,1812),(1196,1196,1196),(1188,588,588),(1604,404,1604))
FIFTY=tuple(tuple(F(a,200) for a in v) for v in (BIG[:5]+((1,1,1),)*40+BIG[5:]))
ORDER='CADBE'
GREEDY='AEBCD'
ALT='EABDC'
G_END=((10,10,10),(11,14,14),(14,11,11),(17,11,17),(11,17,11))

def h(c):
    return H([(a,a) for a in c])

def step(v,t,k):
    return tuple(newstate(v,k,t))

@lru_cache(None)
def calc(x,w):
    return score(x,w)

@lru_cache(None)
def wt(x):
    return tuple(entweights(x))

@lru_cache(None)
def scalar(x):
    assert all(a==b==c for a,b,c in x)
    return h(tuple(a[0] for a in x))

def assigned(tasks,route):
    v=((0,0,0),)*5
    assert len(tasks)==len(route)
    for t,dst in zip(tasks,route):
        v=step(v,t,NAMES.index(dst))
    return v

def test(tasks,route,best,wr,use_scalar):
    label='greedy' if best else 'other'
    y=((0,0,0),)*5
    assert len(tasks)==len(route)
    margins=[]
    for i,(t,l) in enumerate(zip(tasks,route)):
        k=NAMES.index(l)
        candidates=[step(y,t,j) for j in range(5)]
        if i==0:
            assert l==ORDER[0]
            y=candidates[k]
            continue
        old=scalar(y) if use_scalar else calc(y,wt(y))
        for mode in (('scalar',) if use_scalar else ('new','previous')):
            if use_scalar:scores=[scalar(z) for z in candidates]
            else:scores=[calc(z,wt(z) if mode=='new' else wt(y)) for z in candidates]
            delta=scores[k][0]-old[1]
            assert delta>0,(len(tasks),i+1,mode,delta)
            if best:
                equal=[j for j in range(5) if y[j]==y[k]]
                assert k==min(equal,key=lambda j:ORDER.index(NAMES[j]))
                assert all(scores[k]==scores[j] for j in equal)
                other=[v[1] for j,v in enumerate(scores) if j not in equal]
                if other:delta=min(delta,scores[k][0]-max(other))
                assert delta>0,(len(tasks),i+1,mode,delta)
            margins.append(delta)
            wr.writerow([len(tasks),label,i+1,l,mode,display(old),*map(display,scores),str(delta)])
        y=candidates[k]
    print(len(tasks),route,'scalar' if use_scalar else 'vector','minimum margin',float(min(margins)))
    return y

def verify(tasks,wr,mw,inputs):
    n=len(tasks)
    prefix=ORDER+'A'*(n-10)
    rr=ORDER*(n//5)
    means=tuple((F(sum(t),3),)*3 for t in tasks)
    for i,(t,m,r,g,z) in enumerate(zip(tasks,means,rr,prefix+GREEDY,prefix+ALT),1):
        inputs.writerow((n,i,*t,m[0],r,g,z))
        assert all(x>0 for x in t)
    assert assigned(tasks,rr)==assigned(means,rr)==tuple((x,x,x) for x in LEFT)
    y=test(tasks,prefix+GREEDY,True,wr,False)
    ys=test(means,prefix+GREEDY,True,wr,True)
    z=test(tasks,prefix+ALT,False,wr,False)
    assert y==G_END and ys==tuple((a,a,a) for a in RIGHT)
    assert tuple(sum(row)//3 for row in y)==RIGHT
    assert all(sum(row)==3*a for row,a in zip(y,RIGHT))
    assert len({tuple(sorted(c)) for c in zip(*y)})==1
    base=metrics(assigned(tasks,rr))
    g,other=metrics(y),metrics(z)
    assert better(g[0],base[0])
    for j in [1,2,3]:assert better(base[j],g[j])
    for j,(a,b) in enumerate(zip(g,other)):
        assert better(b,a)
        for label,v in (('greedy',a),('other',b)):
            print(n,j,label,*map(display,v))
            mw.writerow([n,('all','CPU','RAM','disk')[j],label,*map(display,v)])
    if n==50:
        zs=test(means,prefix+ALT,False,wr,True)
        result=metrics(zs)[0]
        assert better(result,g[0])
        print(n,'scalar alt',*map(display,result))
        mw.writerow([n,'scalar','other',*map(display,result)])

def obstruction():
    # A machine with at most one large job cannot sustain the initial entropy.
    assert max(map(max,BIG))==1812 and min(map(min,BIG))>1
    cap=F(1812+40,200)
    hi=h((cap,)+((63-cap)/4,)*4)
    lo=h(RIGHT)
    assert hi[1]<lo[0]
    print('one large job',cap,'H upper bound',display(hi),'<',display(lo))
    # A generalization for arbitrarily different scalar and vector reassignments.
    # On the scalar scale the impossibility survives nearest-integer rounding.
    for vals in ([F(sum(row),600) for row in BIG],[F(max(row),200) for row in BIG]):
        assert min(vals)==F(190,100) and max(vals)==F(906,100)
        assert min(vals)+max(vals)+F(40,200)<F(23,2)
    s=sorted(F(sum(row),600) for row in BIG)
    assert s==[F(v,100) for v in (190,394,394,598,602,702,790,806,898,906)]
    assert s[2]+s[7]+F(40,200)<F(25,2)
    assert sum(s)+F(40,200)==63
    print('smallest with largest',float(s[0]+s[-1]+F(40,200)))
    print('third smallest with third largest',float(s[2]+s[-3]+F(40,200)))

if __name__=='__main__':
    with open('route_steps.csv','w',newline='') as f, open('route_metrics.csv','w',newline='') as g, open('route_input.csv','w',newline='') as t:
        wr,mw,iw=csv.writer(f),csv.writer(g),csv.writer(t)
        wr.writerow(('n','rule','id','to','weight','H_before','H_A','H_B','H_C','H_D','H_E','lower_bound_margin'))
        mw.writerow(('n','resource','rule','H','max','Q'))
        iw.writerow(('n','id','CPU','RAM','disk','scalar','rr','greedy','other'))
        verify(TEN,wr,mw,iw)
        verify(FIFTY,wr,mw,iw)
    obstruction()

