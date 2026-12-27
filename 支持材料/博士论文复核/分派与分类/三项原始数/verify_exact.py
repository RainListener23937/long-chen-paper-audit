"""Verify the integer and fractional examples with rational coefficients of ln(prime)."""
from collections import Counter
import csv
from fractions import Fraction as Q
from functools import lru_cache

goals = [(11,11,16,15,10),(10,13,12,15,13)]
def add(coeff, x, k):
    # 0 ln 0 contributes zero
    p=2
    while x>1:
        if x%p==0:
            coeff[p]+=k
            x//=p
        else:
            p+=1

@lru_cache(maxsize=None)
def deficit(col):
    t=sum(col)
    assert min(col)>=0 and t>0 and min(col)!=max(col)
    c=Counter()
    add(c,5,1)
    add(c,t,-1)
    for x in col:
        add(c,x,Q(x,t))
    return {p:v for p,v in c.items() if v}

def check(q,cols,scale=1,weights=None):
    B=list(map(deficit,cols))
    primes=set().union(*B)
    assert all(B) and max(max(x) for x in cols)<=100*scale
    for p in primes:
        b=[u.get(p,0) for u in B]
        for row,m in zip(zip(*cols),goals[q]):
            assert sum((x-scale*m)*v for x,v in zip(row,b))==0
        if weights is not None:
            assert all(b[i]*weights[0]==b[0]*weights[i] for i in (1,2))
    if len({tuple(sorted(c.items())) for c in B})==3:
        return 'distinct'
    if any(sum(row)!=3*scale*m for row,m in zip(zip(*cols),goals[q])):
        return 'exception'
    if B[0]==B[1]==B[2]:
        return 'equal'
    assert tuple(scale*m for m in goals[q]) in cols
    return 'copy'

def ints(s):
    return tuple(map(int,s.split()))

def run():
    solutions=[{(v,v,v):'equal'} for v in goals]
    for name in ('audit-rays.csv','audit-lines.csv'):
        for r in csv.DictReader(open(name,encoding='utf-8')):
            q=int(r['target'])
            cols=tuple(ints(r['raw'+str(i)]) for i in (1,2,3))
            weights=ints(r['weight_ratio']) if 'weight_ratio' in r else None
            tag=check(q,cols,weights=weights)
            assert tag!='distinct'
            solutions[q][tuple(sorted(cols))]=tag
    totals=[set(),set()]
    for q,S in enumerate(solutions):
        assert len(S)==(1337,1603)[q]
        print(q,'unordered solutions',len(S),Counter(S.values()))
        print(q,'positive',Counter(v for x,v in S.items() if min(map(min,x))>0))
        print(q,'fixed total 63 in each',Counter(v for x,v in S.items() if set(map(sum,x))=={63}))
        for cols,tag in S.items():
            s=tuple(sorted(map(sum,cols)))
            totals[q].add(s)
            if tag=='exception':
                assert s==[(45,45,135),(24,60,300)][q]
            else:
                assert sum(s)==189
        print(q,'totals',sorted(totals[q]))
    shared=totals[0]&totals[1]
    assert all(sum(s)==189 for s in shared)
    print('shared totals',sorted(shared))
    for q,s in enumerate(('FCFS','QoS')):
        for r in csv.DictReader(open('decimal-'+s+'.csv',encoding='utf-8')):
            cols=tuple(ints(r['raw'+str(i)]) for i in (1,2,3))
            weights=tuple(int(r['w'+str(i)]) for i in (1,2,3))
            assert min(map(min,cols))>0 and int(r['scale'])==10 and weights==(3,2,1)
            assert check(q,cols,10,weights)=='distinct'
            print(q,'exact rational witness',cols,weights)

if __name__=='__main__':
    run()
