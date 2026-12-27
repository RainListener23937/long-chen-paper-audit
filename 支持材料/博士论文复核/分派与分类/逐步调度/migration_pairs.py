"""Check whether the first migration column is attainable under fresh entropy weights."""
from fractions import Fraction as F
from itertools import permutations
from functools import lru_cache
from weights import ln,display
from routing50 import BIG
import csv

t=F(1,5)
avg=F(63,5)
M=tuple(tuple(F(x,200) for x in row) for row in BIG)

@lru_cache(None)
def log_ratio(x):
    if x>=avg:return ln(x/avg)
    p,q=ln(avg/x)
    return -q,-p
@lru_cache(None)
def f(x):
    return tuple(x*v for v in log_ratio(x))

def interval(col):
    # For raw loads s_i+z_i and sum z_i=t,
    # sum f(s_i)+t*f'(min s_i) <= sum f(s_i+z_i)
    #                         <= sum f(s_i)+f(max s_i+t)-f(max s_i).
    lo=sum(f(x)[0] for x in col)
    hi=sum(f(x)[1] for x in col)
    low=lo+t*(1+log_ratio(min(col))[0])
    high=hi+f(max(col)+t)[1]-f(max(col))[0]
    assert 0<low<=high
    return low,high
def upper_diff(row,bounds):
    # For each of four rows destined for 13, we need weighted loads
    # at least 12.5, even if this row gets every small job.
    cm=F(25,2)-t
    top=sum(max((x-cm)*d for d in b) for x,b in zip(row,bounds))
    return top/sum(b[1 if top<=0 else 0] for b in bounds)
def cases():
    assert M[1]==(F(19,10),)*3
    assert sorted(i for i,r in enumerate(M) if max(r)+M[1][0]+t>=F(21,2))==[2,6]
    assert M[1][0]+F(906,100)+t<F(25,2)
    for j in (2,6):
        centres=(0,5,8-j,7) # 8.06, 7.90, 9.06 or 8.98, 5.98
        assert all(len(set(M[i]))==1 for i in centres)
        assert min(M[i][0]+M[k][0] for i in centres for k in centres if i!=k)>F(27,2)
        for v in permutations((3,4,8,9)):
            m=((1,j),)+tuple(zip(centres,v))
            y=[tuple(a+b for a,b in zip(M[c],M[d])) for c,d in m]
            b=[interval(c) for c in zip(*y)]
            r=[upper_diff(row,b) for row in y[1:]]
            assert min(r)<0
            yield m,r
if __name__=='__main__':
    values=list(cases())
    assert len(values)==48
    ids=(1,2,3,4,5,46,47,48,49,50)
    with open('pairs48.csv','w',newline='') as f1:
        wr=csv.writer(f1)
        wr.writerow(['pair_target11','pair_a','pair_b','pair_c','pair_d','a_minus_12.5_upper','b_minus_12.5_upper','c_minus_12.5_upper','d_minus_12.5_upper'])
        for m,r in values:
            wr.writerow([*(f'{ids[a]}+{ids[b]}' for a,b in m),*map(str,r)])
    mm=max(min(r) for m,r in values)
    print('All',len(values),'cases ruled out; upper bound on smallest of the four rows',float(F(25,2)+mm))

