"""第 61–62、66、76–78 页的舍入反例。仅用 Python 3 标准库。
要求原始百分数和表中数先后分别进入公式，检验在计算完所有统计量后才对各项舍入。
构造两份同批请求分派，未设定到达次序，不声称采用某款调度器。
"""
from fractions import Fraction as F
from math import floor,ceil
from itertools import product
from collections import Counter
import csv
from tryflow import A,B,M,subsets,jobs
Z=10**18
def band(lo,hi):
    assert lo<=hi
    return F(floor(lo*Z),Z),F(ceil(hi*Z),Z)
def lnunit(t):
    # 1 <= t <= 2, positive series in u=(t-1)/(t+1)
    assert 1<=t<=2
    u=F(t-1,t+1)
    low=sum(2*u**(2*j+1)/(2*j+1) for j in range(26))
    return low,low+2*u**53/(53*(1-u*u))
def ln(t):
    assert t>=1
    k=0
    while t>2:t=F(t,2);k+=1
    return band(*(a+k*b for a,b in zip(lnunit(t),lnunit(2))))
def H(p):
    # p is a list of positive probability intervals, not log inputs
    low=high=F(0)
    for a,b in p:
        assert 0<a<=b<1
        low+=a*ln(1/b)[0]
        high+=b*ln(1/a)[1]
    return band(low,high)
def plus(p):
    return tuple(map(sum,zip(*p)))
def fits(p,v,decimals):
    tol=F(1,2*10**decimals)
    assert F(v)-tol<p[0]<=p[1]<F(v)+tol,(p,v,decimals)
def emit(name,tag,p,rows):
    print(name,tag,f'{float(p[0]):.10f}',f'{float(p[1]):.10f}')
    rows.append([name,tag,int(p[0]*Z),int(p[1]*Z)])
def verify(name,cols,goal,h,q,rows):
    assert all(sum(x)==63 for x in cols)
    deficits=[]
    for x in cols:
        ent=H([(F(u,63),F(u,63)) for u in x])
        lo,hi=ln(F(5))
        deficits.append((lo-ent[1],hi-ent[0]))
    a,b=plus(deficits)
    assert a>0
    w=[band(u/b,v/a) for u,v in deficits]
    for j,t in enumerate(w):
        assert t[0]>F('0.15')
        if j:assert t[0]-w[j-1][1]>F('0.14')
        emit(name,'weight'+str(j+1),t,rows)
    L=[]
    for i,row in enumerate(zip(*cols)):
        t=band(*plus([(x*u,x*v) for x,(u,v) in zip(row,w)]))
        fits(t,goal[i],0)
        L.append(t)
        emit(name,'L'+str(i+1),t,rows)
    # Total is exactly 63, since all three raw columns sum to 63 and weights sum to one.
    m=F(63,5)
    assert all(not (u<=m<=v) for u,v in L)
    Q=band(*plus([tuple(sorted(((u-m)**2,(v-m)**2))) for u,v in L]))
    E=H([(u/63,v/63) for u,v in L])
    fits(E,h,4);fits(Q,q,1)
    assert any(sum(row)!=3*y for row,y in zip(zip(*cols),goal))
    emit(name,'H',E,rows);emit(name,'Q',Q,rows)
def same_jobs():
    for a,b,c in product(*[subsets(k) for k in range(3)]):
        data=jobs(a,b,c)
        if len(set(t[2:] for t in data))==8:break
    assert len(data)==50 and len(set(t[2:] for t in data))==8
    for j,cols in enumerate((A,B)):
        for k,col in enumerate(cols):
            assert tuple(sum(t[2+k] for t in data if t[j]==i) for i in range(1,6))==col
    print('same tasks',len(data),Counter(t[2:] for t in data))
    with open('rounding-tasks.csv','w',newline='') as f:
        csv.writer(f).writerows([['id','left_node','right_node','CPU','memory','disk']]+[[i+1,*r] for i,r in enumerate(data)])
if __name__=='__main__':
    rows=[['column','quantity','lower_times_10pow18','upper_times_10pow18']]
    verify('left',A,[11,11,16,15,10],'1.5914','29.2',rows)
    verify('right',B,[10,13,12,15,13],'1.6010','13.2',rows)
    with open('rounding-bounds.csv','w',newline='') as f:csv.writer(f).writerows(rows)
    same_jobs()
