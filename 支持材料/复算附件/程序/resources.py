"""针对文献1第61至70、76至78页的代数构造。均为反例或人工校录，不是作者原始数据。"""
from decimal import Decimal as D, getcontext
from fractions import Fraction as Q
from math import prod
getcontext().prec=55

def H(x):
    y=[D(str(i)) for i in x]
    s=sum(y)
    return s.ln()-sum(i*i.ln() for i in y)/s
def sse(x):return sum(i*i for i in x)-Q(sum(x)**2,len(x))
def greater(a,b):
    # e^(H(x) * s) = s^s / product(x_i^x_i)
    score=lambda x: Q(sum(x)**sum(x),prod(i**i for i in x))
    return score(a)**sum(b)>score(b)**sum(a)
def triplet(x):
    return tuple(f"{k:.10f}" for k in x)
def calc(rows,weights=None):
    rows=[[D(str(x)) for x in line] for line in rows]
    columns=list(zip(*rows))
    entropy=[H(col) for col in columns]
    f=[1-e/D(len(rows)).ln() for e in entropy]
    if weights is None: weights=[a/sum(f) for a in f]
    load=[sum(w*y for w,y in zip(weights,line)) for line in rows]
    print(f'w={triplet(weights)}, L={triplet(load)}, H={H(load):.10f}, attribute H={triplet(entropy)}')
    return weights,load,H(load),entropy
print("1. Two resource datasets giving the same published aggregates.")
l=(11,11,16,15,10); r=(10,13,12,15,13)
M1=[(i,i,i) for i in l];M2=[(i,i,i) for i in r]
M3=[(8,9,13),(9,15,15),(15,13,8),(18,18,9),(13,8,18)]
W1,L1,H1,J1=calc(M1); W2,L2,H2,J2=calc(M2); W3,L3,H3,J3=calc(M3)
close=lambda x,y: abs(x-y)<D('1e-48')
assert all(close(i,j) for i,j in zip(L1,l)) and all(close(i,j) for i,j in zip(L2,r)) and all(close(i,j) for i,j in zip(L3,r)) and close(H2,H3)
for mat in [M1,M2,M3]:
    col=next(zip(*mat));print('column sorted',sorted(col),'sse',float(sse(col)),'max',max(col))
    for vec in zip(*mat):assert sorted(vec)==sorted(col) and sum(vec)==63
    assert all(tuple(Q(sum(row),3) for row in mat)==vec for vec in [l if mat is M1 else r])
assert greater(l,next(zip(*M3))) and greater(r,l)
# Fixed, common 50 positive demands for each pair of margins; no assertion on routing.
for mat in [M2,M3]:
    a=[[Q(0)]*3 for _ in l];b=[[Q(0)]*3 for _ in l]
    for i,li in enumerate(l):
        for j,row in enumerate(mat):
            for _ in range(2):
                for k,elem in enumerate(row):
                    demand=Q(li*elem,2*63)
                    assert demand>0
                    a[i][k]+=demand
                    b[j][k]+=demand
    assert list(map(tuple,a))==M1 and list(map(tuple,b))==mat
print("2. One positive assignment, all five alternatives, natural-log entropy and peak share.")
print('initial',r,H(r),Q(max(r),sum(r)))
for i in range(5):
    v=list(r);v[i]+=7
    print('candidate',i+1,v,H(v),Q(max(v),sum(v)), 'gain',greater(v,r))
    assert greater(v,r)==(i==0)
    if i==0:assert Q(max(v),sum(v))>Q(max(r),sum(r))
print('3. Dynamic reweighting, 2 nodes as rows; entries are percentages.')
orig=[[93,3,2],[89,2,1]]; ca=[[99,3.2,2.1],[89,2,1]];cb=[[93,3,2],[95,2.2,1.1]]
W,L,h,j=calc(orig)
wa,la,ha,ja=calc(ca);wb,lb,hb,jb=calc(cb)
assert ha>hb>h>D('0.65') and all(x<y<z for x,y,z in zip(ja,j,jb))
assert all(v>0 for v in W+wa+wb)
print('3b. Weights fixed at initial values.')
hfa=calc(ca,W)[2];hfb=calc(cb,W)[2]
assert hfa<h<hfb
print('4. Horizontal axis labels transcribed from Sun 2007 Figure 4 and Chen 2014 Figure 3.')
s='0 0.03 0.04 0.14 0.15 2 4 6 8 10 10.1 10.2 10.3 10.4 10.5 10.6 10.7'.split()
c='0 0.03 0.04 0.14 0.15 2 4 6 8 9.6 9.8 10 10.1 10.2 10.3 10.4'.split()
assert len(s)==17 and len(c)==16 and len(set(s)&set(c))==14 and s[:9]==c[:9]
print('intersection', [x for x in c if x in s])
for p in [s,c]: print('offsets', [str(D(x)-D(p[-1])) for x in p[-5:]])
