"""Same first five placements, compare two other final assignments."""
import csv
from fractions import Fraction as F
from weights import GREEDY,RAW,NAMES,YA,add,band,entweights,score,H,newstate,display

def metrics(v):
    def peak(z):
        return tuple(max(r[i] for r in z) for i in range(2))
    def dev(z): # All totals are exactly 63.
        low=hi=0
        for a,b in z:
            x,y=a-F(63,5),b-F(63,5)
            low+=0 if x<=0<=y else min(x*x,y*y)
            hi+=max(x*x,y*y)
        return band(low,hi)
    assert all(sum(c)==63 for c in zip(*v))
    w=entweights(v)
    totals=[add([(a*i,b*i) for i,(a,b) in zip(row,w)]) for row in v]
    vecs=[totals]+[[(F(t),F(t)) for t in col] for col in zip(*v)]
    return [(H(z),peak(z),dev(z)) for z in vecs]
def better(new,old):
    return new[0][0]>old[0][1] and new[1][1]<old[1][0] and new[2][1]<old[2][0]
def evaluate(route,strict,wr,mw):
    y=[(0,0,0)]*5
    for i,(t,dst) in enumerate(zip(RAW,route)):
        z=newstate(y,NAMES.index(dst),t)
        if i:
            h=score(y,entweights(y))
            new=score(z,entweights(z))
            old=score(z,entweights(y))
            if strict:assert h[1]<min(new[0],old[0])
            if i==5 and not strict:assert h[0]>max(new[1],old[1])
            wr.writerow([route,i+1,dst,display(h),display(new),display(old)])
        y=z
    assert route[:5]==GREEDY[:5] and sorted(route[5:])==sorted(NAMES)
    print(route,y)
    m=metrics(y)
    for name,stat in zip(("combined","CPU","RAM","disk"),m):
        print(name,*map(display,stat))
        mw.writerow([route,name,*map(display,stat)])
    return m,y

if __name__=="__main__":
    with open("alternative_steps.csv","w",newline="") as f,open("metrics.csv","w",newline="") as g:
        w,mw=csv.writer(f),csv.writer(g)
        w.writerow(("route","request","to","H_before","H_after_new","H_after_previous"))
        mw.writerow(("route","measure","H","maximum","Q"))
        base,y=evaluate(GREEDY,True,w,mw)
        assert tuple(y)==YA
        alt,z=evaluate("BDCEAABECD",True,w,mw)
        assert better(alt[0],base[0])
        for i in (1,2):
            assert alt[i][0][0]>base[i][0][1] and alt[i][2][1]<base[i][2][0]
            assert max(t[i-1] for t in y)==max(t[i-1] for t in z)
        assert sorted(t[2] for t in y)==sorted(t[2] for t in z)
        allbetter,v=evaluate("BDCEADABCE",False,w,mw)
        assert all(better(a,b) for a,b in zip(allbetter,base))

