"""图 6-3 同清单前缀检验，输入七档读图外界与结果目录，只用标准库。"""
from fractions import Fraction as F
from functools import lru_cache
from math import ceil, floor, prod
from pathlib import Path
from csv import DictReader,writer
import sys

def curves(path):
    with path.open(encoding='utf-8-sig')as f:
        return {(r['strategy'],int(r['n'])):(F(r['outer_min']),F(r['outer_max'])) for r in DictReader(f)}

def save(out,filename,header,rows):
    with (out/(filename+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=writer(f);w.writerow(header.split());w.writerows(rows)

def rounds(d,m):
    return sum(1+i//m for i in range(d))

@lru_cache(None)
def verify_cost(d,m,side):
    # 不直接用均分公式，把 d 项在各机间的所有数量分配拆开求最小值。
    def f(k):
        return k*(k+1)//2 if side else max(k-1,0)*max(k-2,0)//2
    if m==1:return f(d)
    return min(f(i)+verify_cost(d-i,m-1,side)for i in range(d+1))

def bound(m,d,delta,U):
    A=rounds(130,m)
    left=sum(max(0,i//m-1) for i in range(d))
    assert left==verify_cost(d,m,False)
    for z in range(1,m):
        right=rounds(d,m-z)
        assert right==verify_cost(d,m-z,True)
        B=left+right
        h=F(B*U+delta*(A-z),z*(U-delta))
        yield [m,z,A,left,right,B,h,f'{float(h):.8f}']

def single(c):
    """同一清单正逆序。相邻两档在一个总和与一个单线上的必要条件。"""
    for n,N in zip([7,30,70,100,130,160],[30,70,100,130,160,190]):
        f,l,G,H=[c[a,k]for a,k in (('T1',n),('T2',n),('T1',N),('T2',N))]
        def limits(r):
            vals=[b2-b1-r*((a2+b2)/(N+1)-(a1+b1)/(n+1))
                  for a1 in f for b1 in l for a2 in G for b2 in H]
            return min(vals),max(vals)
        hi=limits(n+1)[1]
        lo=limits(N)[0]
        yield [n,N,f'{ceil(hi*100)/100:.2f}',f'{floor(lo*100)/100:.2f}',
               '排除' if hi<0 or lo>0 else '两项未排除']


def test(m,ratio):
    terms=[max(1,F(j,m))for j in range(1,31)]
    terms.extend(ratio*F(j,m)for j in range(1,101-m))
    k=m-1
    # 到达上述独立指数和时，单位速率泊松计数不超过 k-1。每段计数为几何分布。
    p=[F(1)]+[F(0)]*(k-1)
    for c in terms:
        for j in range(k):
            p[j]=(p[j]+(p[j-1]*c if j else 0))/(1+c)
    t=F(91 if ratio else 79,100)
    mgf=F(1,(1-t)**k)/prod(1+t*c for c in terms)
    assert sum(p)<=mgf
    return sum(p),mgf,t

def up(x):
    a=0
    while x<1:
        a+=1; x*=10
    return f'{ceil(x*1000)/1000:.3f}e-{a}'

def run(src,out):
    out.mkdir(parents=True,exist_ok=True)
    G=curves(src)
    top=ceil(G['T1',100][1]);middle=floor(G['T1',130][0]);bottom=ceil(G['T1',160][1])
    U=ceil(G['T0',130][1])
    delta=2*middle-top-bottom
    assert (top,middle,bottom,delta,U)==(761,1644,2468,59,885)
    rows=[row for m in range(2,11)for row in bound(m,30,delta,U)]
    assert min(r[-2]for r in rows if r[0]<=6)==F(2805,28)
    save(out,'前缀极差','机器数 只服务左块的机器数 130项轮次和 左块扣减 右块扣减 合计 时长比下界精确值 下界约',rows)
    save(out,'单机正逆序前缀','前一档 下一档 应非负量上界 应非正量下界 结果',single(G))
    rows=[]
    for ratio in [F(delta,top),F(0)]:
        for m in range(2,11):
            prob,mgf,t=test(m,ratio)
            rows.append([m,str(ratio),up(prob),str(t),up(mgf)])
    save(out,'前缀时长尾界','机器数 增量下降占100项比的下界 单轮上界向上 指数参数 多轮上界向上',rows)
    fixed=[]
    # 转到同一原点。右块比左块到达和多至多 30a，前130项共加至多129a。
    for a in (F(0),F(1,10),F(1,2),F(1),F(3,2),F(19,10)):
        delta2=delta-30*a
        U2=U+129*a
        h,z=min((r[-2],r[1])for r in bound(6,30,delta2,U2))
        fixed.append([a,delta2,U2,z,h,f'{float(h):.8f}'])
    save(out,'前缀到达跨度','跨度上界 修正增量下界 修正黑线时长上界 最宽时z 时长比下界精确值 下界约',fixed)
    print('FCFS 累计量增量差至少',delta,'黑线 130 项至多',U,'比值至少',F(delta,U))

if __name__=='__main__':run(*map(Path,sys.argv[1:]))

