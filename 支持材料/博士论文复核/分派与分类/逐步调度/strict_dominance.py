"""A second witness in which every alternative placement raises both scores."""
from fractions import Fraction as F
from weights import NAMES,LEFT,RIGHT,entweights,score,newstate,display
from alternatives import metrics,better
import csv

T=((11,11,5),(8,8,5),(1,1,7),(2,8,5),(6,6,9),
   (5,5,11),(7,7,10),(10,10,4),(9,3,6),(4,4,1))
ORDER='CDABE'
GREEDY='ABDEC'
OTHER='BAEDC'
RAW_END=((6,6,18),(9,15,15),(15,15,6),(18,18,9),(15,9,15))
def data(extra):
    if not extra:return T,ORDER
    d=(12,-12,-20,-4,4)
    u=F(1,200)
    early=[tuple(v+a*u for v in t) for t,a in zip(T[:5],d)]
    late=[tuple(v-(8+a)*u for v in t) for t,a in zip(T[5:],d)]
    return early+[(u,u,u)]*40+late,ORDER+'A'*40
def test(tasks,route,best,wr):
    y=[(0,0,0)]*5
    margins=[]
    for i,(t,l) in enumerate(zip(tasks,route)):
        k=NAMES.index(l)
        candidates=[newstate(y,j,t) for j in range(5)]
        if i==0:
            assert l==ORDER[0]
            y=candidates[k]
            continue
        oldw=entweights(y)
        old=score(y,oldw)
        for mode in ('new','previous'):
            scores=[score(z,entweights(z) if mode=='new' else oldw) for z in candidates]
            delta=scores[k][0]-old[1]
            assert delta>0,(len(tasks),i+1,mode,delta)
            if best:
                equal=[j for j in range(5) if y[j]==y[k]]
                assert k==min(equal,key=lambda j:ORDER.index(NAMES[j]))
                assert all(scores[k]==scores[j] for j in equal)
                delta=min(delta,scores[k][0]-max(v[1] for j,v in enumerate(scores) if j not in equal))
                assert delta>0,(len(tasks),i+1,mode,delta)
            margins.append(delta)
            wr.writerow([len(tasks),'greedy' if best else 'other',i+1,l,mode,display(old),*map(display,scores),str(delta)])
        y=candidates[k]
    print(len(tasks),route,'min margin',float(min(margins)))
    return y

def check(extra,wr,mw):
    tasks,prefix=data(extra)
    greedy=test(tasks,prefix+GREEDY,True,wr)
    alt=test(tasks,prefix+OTHER,False,wr)
    rr=[(0,0,0)]*5
    for i,t in enumerate(tasks):
        assert min(t)>0
        rr=newstate(rr,NAMES.index(ORDER[i%5]),t)
    assert tuple(greedy)==RAW_END
    assert rr==[(x,x,x) for x in LEFT]
    assert [sum(row) for row in greedy]==[3*x for x in RIGHT]
    assert len(set(tuple(sorted(c)) for c in zip(*greedy)))==1
    n,m=metrics(greedy),metrics(alt)
    for j,(a,b) in enumerate(zip(n,m)):
        assert better(b,a)
        for label,v in (('greedy',a),('other',b)):
            print(len(tasks),j,label,*map(display,v))
            mw.writerow([len(tasks),('all','CPU','RAM','disk')[j],label,*map(display,v)])
if __name__=='__main__':
    with open('strong_steps.csv','w',newline='') as f, open('strong_metrics.csv','w',newline='') as g:
        wr,mw=csv.writer(f),csv.writer(g)
        wr.writerow(('n','rule','i','to','mode','H_original','H_A','H_B','H_C','H_D','H_E','lower_bound_margin'))
        mw.writerow(('n','resource','rule','H','max','Q'))
        check(False,wr,mw)
        check(True,wr,mw)

