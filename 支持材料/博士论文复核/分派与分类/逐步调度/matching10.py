"""Finite check: all terminal pairings and every strict ascent path above the greedy score."""
import csv
from fractions import Fraction as F
from weights import NAMES,display
from routing50 import TEN,ORDER,GREEDY,ALT,G_END,assigned,h,wt,calc,step,RIGHT
from alternatives import metrics,better

def pairings(ids):
    if not ids:
        yield ()
        return
    for j,k in enumerate(ids[1:],1):
        for tail in pairings(ids[1:j]+ids[j+1:]):
            yield ((ids[0],k),)+tail
def monotone(route):
    if route[0]==route[1]:return False,False # Entropy remains exactly zero.
    old=F(0),F(0)
    z=((0,0,0),)*5
    fresh=prev=True
    for i,(t,d) in enumerate(zip(TEN,route)):
        v=step(z,t,NAMES.index(d))
        nxt=calc(v,wt(v))
        if i:
            prior=calc(v,wt(z))
            def gt(new):
                if new[0]>old[1]:return True
                assert new[1]<old[0],(route,i,old,new)
                return False
            fresh=fresh and gt(nxt)
            prev=prev and gt(prior)
        old,z=nxt,v
    return fresh,prev
if __name__=='__main__':
    assert max(map(max,TEN))==9
    target=h(RIGHT)
    ceiling=h((F(9),)+(F(27,2),)*4)
    assert ceiling[1]<target[0]
    base=metrics(G_END)
    above=[]
    terminal=[]
    with open('match10.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(('route','H','above_greedy','fresh_strict','previous_strict','all12better'))
        for p in pairings(tuple(range(10))):
            r=''.join(ORDER[next(i for i,v in enumerate(p) if j in v)] for j in range(10))
            z=assigned(TEN,r)
            v=calc(z,wt(z))
            terminal.append((v,r))
            if v[1]<target[0]:
                wr.writerow((r,display(v),'<','','',''))
            elif v[0]>target[1]:
                both=monotone(r)
                m=metrics(z)
                dominates=all(better(a,b) for a,b in zip(m,base))
                above.append((v,r,*both,dominates))
                wr.writerow((r,display(v),'>',*both,dominates))
            else:
                # Exact ties certified by equal positive weights and row means.
                assert sorted(map(sum,z))==sorted(3*u for u in RIGHT)
                assert len({tuple(sorted(c)) for c in zip(*z)})==1
                wr.writerow((r,display(v),'=','','',''))
    assert len(terminal)==945 and len(above)==44
    both=[(v,r) for v,r,a,b,d in above if a and b]
    assert len(both)==7 and not any(a!=b for _,_,a,b,_ in above)
    same=[(v,r) for v,r in both if r.startswith(ORDER)]
    assert len(same)==3
    assert [r for v,r,a,b,d in above if a and b and d and r.startswith(ORDER)]==[ORDER+ALT]
    print('singleton bound',display(ceiling))
    for label,choices in [('terminal',terminal),('strict',both),('first five unchanged, strict',same)]:
        interval=(max(v[0] for v,r in choices),max(v[1] for v,r in choices))
        print(label,'maximum H',display(interval),'routes among best',[(r,display(v)) for v,r in choices if v[1]>=interval[0]])

