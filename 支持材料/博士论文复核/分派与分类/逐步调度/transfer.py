"""Full enumeration of batch transfers from B,D,E to A,C in two ten-job cases."""
from itertools import product
import csv
from weights import NAMES,RAW,GREEDY,display
from routing50 import assigned,calc,wt,h
import strict_dominance as other

def run(label,tasks,route,wr):
    y=assigned(tasks,route)
    assert tuple(sum(r) for r in y)==(30,39,36,45,39)
    assert len(set(tuple(sorted(c)) for c in zip(*y)))==1
    old=calc(y,wt(y));bound=h((1,1,1,1))
    assert bound[1]<old[0]
    options=[]
    for origin in 'BDE':
        ids=[i for i,c in enumerate(route) if c==origin]
        assert len(ids)==2
        options.append([None]+[(i,dst) for i in ids for dst in 'AC'])
    results=[]
    for case in product(*options):
        if not any(case):continue
        alt=list(route)
        for m in case:
            if m:alt[m[0]]=m[1]
        alt=''.join(alt)
        v=assigned(tasks,alt)
        new=calc(v,wt(v));prior=calc(v,wt(y))
        assert max(new[1],prior[1])<old[0]
        results.append((new,prior))
        wr.writerow([label,alt,display(new),display(prior)])
    assert len(results)==124
    print(label,'before',display(old),'best fresh',display(max(k[0] for k in results)),'best previous',display(max(k[1] for k in results)))

if __name__=='__main__':
    with open('transfer.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(('case','new_route','fresh','previous'))
        run('first',RAW,GREEDY,wr)
        run('larger',other.T,other.ORDER+other.GREEDY,wr)

