"""Exhaust the changes of all neighbor sets as one feature's weight ranges from 0 to 1.
All rational crossing points are considered, along with every permitted tie resolution.
The first six samples and all labels are identical in tables 4-1 and 4-2.
"""
from fractions import Fraction as F
from itertools import combinations
from math import comb
from collections import Counter
import csv

samples=((15,13),(12,8),(5,7),(7,5),(9,12),(4,5))
bad={1,2,5}
def vote(subset):
    return '坏' if len(set(subset)&bad)>len(subset)/2 else '好'
def possible(lines,w,k):
    d=[a*w+b*(1-w) for a,b in lines]
    t=sorted(d)[k-1]
    fixed=tuple(i+1 for i,s in enumerate(d) if s<t)
    ties=[i+1 for i,s in enumerate(d) if s==t]
    return {tuple(sorted(fixed+part)) for part in combinations(ties,k-len(fixed))}
def check(table,scaled,writer):
    pts=samples+((1,4-table),)
    dx,dy=[max(a)-min(a) for a in zip(*pts)] if scaled else (1,1)
    lines=[(F(x-3,dx)**2,F(y-7,dy)**2) for x,y in pts]
    knots={F(0),F(1)}
    for (a,b),(c,d) in combinations(lines,2):
        den=a-b-c+d
        if den:
            w=(d-b)/den
            if 0<w<1:knots.add(w)
    knots=sorted(knots)
    tests=sorted(set(knots)|{(l+r)/2 for l,r in zip(knots,knots[1:])})
    for k in (1,3):
        for w in tests:
            ans=possible(lines,w,k)
            assert {vote(s) for s in ans}=={'好'}
            writer.writerow([table,int(scaled),k,str(w),'knot' if w in knots else 'open',str(sorted(ans)),'好'])
        half=possible(lines,F(1,2),k)
        print('table 4-'+str(table),'scale',scaled,'K',k,'knots',len(knots),'tests',len(tests),'equal weights',sorted(half))
        if k==3:
            # when is the set in the example, rows 3, 4 and 6, the unique set?
            a,b=F(3,65),F(1 if table==1 else 7,1 if table==1 else 4)
            lo=a*dx**2/(dy**2+a*dx**2)
            hi=b*dx**2/(dy**2+b*dx**2)
            for w in tests:
                ans=possible(lines,w,k)
                assert (ans=={(3,4,6)})==(lo<w<hi)
            print('unique rows 3,4,6 iff',str(lo),'< w <',str(hi))
if __name__=='__main__':
    with open('knn_flow.csv','w',encoding='utf-8',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['table','scaled','k','w1','position','all_possible_rows','vote'])
        for table in (1,2):
            for scaled in (False,True):check(table,scaled,writer)
    for k in (1,3):
        count=Counter(vote(s) for s in combinations(range(1,8),k))
        print('K',k,'initial subsets',count,'P(bad)',F(count['坏'],comb(7,k)))
