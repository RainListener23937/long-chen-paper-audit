"""图 6-3 累计响应时长的三种检验。用标准库即可运行，无抽样。
第一参数为七档刻度/读数/outer.csv，第二参数为结果目录。
所有纳入报告的上界均按整数乘积作为分数复核。浮点只选取指数矩的参数。
"""
from csv import DictReader, writer
from fractions import Fraction as Fr
from math import prod, floor, ceil, gcd
from pathlib import Path
import sys

def store(out, name, header, data):
    with (out/(name+'.csv')).open('w', encoding='utf-8-sig', newline='') as f:
        w = writer(f)
        w.writerow(header.split())
        w.writerows(data)

def read(path):
    with path.open(encoding='utf-8-sig') as f:
        rows = {(int(r['n']),r['strategy']):r for r in DictReader(f)}
    for n in [130,160,190]:
        def get(s,side):
            return Fr(rows[n,s]['outer_'+side])
        yield n,floor(get('T1','min')),floor(get('T2','min')),ceil(get('T0','max'))

def coeffs(n,m):
    # n*w；下标从 0 开始，w 的单位为等待人数。
    k,r=divmod(n,m)
    return [(k-q)*m*(n-m+r) - (m*(r+q*m) if j>=r else 0)
            for q,j in (divmod(i,m) for i in range(n))]

def verify(n,m):
    r=n%m
    w=coeffs(n,m)
    assert w[-1]==0 and all(x>=y for x,y in zip(w,w[1:]))
    c=n*(n-m)+r*(m-r)
    assert all(x+y==c for x,y in zip(w,reversed(w)))
    s=sum(w[:m])
    for i in range(m,n+1):
        v=i%m
        assert s-n*m*(n-i)==m*(min(v,r)*m-v*r)>=0
        if i<n: s+=w[i]-w[i-m]
    # 全等时长时正逆两种调度轮次相同，给出可达的最优常数。
    weights=[1+j//m for j in range(n)]
    assert 2*m*sum(weights)==2*m*n+c
    return sum(weights), weights

def two_tails(n,ratio,t):
    # 门限 a, 2-a。m=1 时系数关于 1 对称。
    a=2/(1+ratio)
    d=[1+t*(Fr(2*k,n+1)-a) for k in range(1,n+1)]
    assert min(d)>0
    return 2/prod(d)

def direct_check(n,m,ratio,t):
    # 直接对 m 台机器核对正负两侧。下式与 two_tails 用不同的系数表达。
    a=2/(1+ratio)
    s=sum(max(m,j) for j in range(1,n+1))
    t_num,t_den=t.numerator,t.denominator
    z=s*a.denominator*t_den
    def one(side):
        v=prod(z+t_num*(s*(a.denominator-a.numerator)
                        +side*a.denominator*(n*max(m,j)-s))
               for j in range(1,n+1))
        return Fr(z**n,v)
    return one(-1)+one(1)

def bound(n,m,ratio,c,b):
    # r=ratio, b=平均的完工轮次。z=m*(b/r-1)。系数乘 z 的公分母化成整数。
    z=m*(b/ratio-1)
    if z<=0:
        return Fr(0),0
    d=z.denominator*c.denominator
    v=[]
    for j in range(1,n+1):
        a=max(j-m,0)*z.denominator-z.numerator
        v.append(a*(c.denominator if a>=0 else c.numerator))
    if sum(v)<=0:
        return Fr(1),0
    # 在可用范围内试选 t，保留到 1e-8。无需主张最优。
    l,h=0.,-d/min(v)
    for _ in range(32):
        v0=(l+h)/2
        if sum(x/(d+v0*x) for x in v)>0: l=v0
        else: h=v0
    it=floor(l*10**8)
    denom=d*10**8
    assert min(denom+it*x for x in v)>0
    upper=Fr(denom**n, prod(denom+it*x for x in v))
    return min(Fr(1),upper),it

def range_ratio(weights,r):
    n=len(weights)
    v=sum(weights)
    gap=sum(max(0,v*r.denominator-r.numerator*n*w) for w in weights)
    if not gap: return None
    return 1+Fr(n*v*(r.numerator-r.denominator),gap)

def fmt(x):
    # 按十进制 6 位有效数字向上取整。先核对输出确实向外。
    if not x:return '0'
    k=6+len(str(x.denominator))-len(str(x.numerator))
    while x*10**k >=10**6: k-=1
    while x*10**k < 10**5: k+=1
    s=str(ceil(x*10**k))+'e-'+str(k)
    assert Fr(s)>=x
    return s

def run(file,out):
    out.mkdir(parents=True,exist_ok=True)
    alone=[]; paired=[]; spreads=[]; data=[]
    for N,F,L,Q in read(file):
        data.append((N,F,L,Q,f'{F/Q:.6f}',f'{(F+L)/(2*Q):.6f}'))
        for A in ([0,95,190,380,570,760,950] if N==190 else [0]):
            r=Fr(F,Q+A)
            t=min(Fr(1),3*(r-1)/(r+1))
            by_n=[]
            for n in range(N-1,N+2):
                x=two_tails(n,r,t)
                assert x==max(direct_check(n,m,r,t) for m in range(1,n+1))
                by_n.append((x,n))
            x,n=max(by_n)
            alone.append((N,A,str(r),str(t),n,fmt(x)))
        inputs=[('外界',Fr(F+L,2*Q))]
        if N==190:
            inputs += [('下调至1.80',Fr(9,5)),('下调至1.75',Fr(7,4))]
        params={(n,m):verify(n,m) for n in range(N-1,N+2) for m in range(1,n+1)}
        for name,r in inputs:
            for c in ([Fr(1),Fr(3,2),Fr(2),Fr(5,2),Fr(3)] if N==190 else [Fr(1),Fr(2)]):
                choices=[]
                for (n,m),(v,w) in params.items():
                    p,it=bound(n,m,r,c,Fr(v,n))
                    choices.append((p,n,m,it))
                p,n,m,it=max(choices)
                paired.append((N,name,str(r),str(c),n,m,it,fmt(p)))
            for ref in [0,1,2,5,6,10]:
                choices=[]
                for (n,m),(v,w) in params.items():
                    if ref and m!=ref: continue
                    h=range_ratio(w,r)
                    if h is not None:
                        # 按最重的 j 项取 H，其他取 1，独立核对分式的极值。
                        a=0;best=None
                        for j,u in enumerate(w,1):
                            a+=u
                            if j*v>r*n*a:
                                b=1+Fr((r-1)*n*v,j*v-r*n*a)
                                if best is None or b<best[0]:best=(b,j)
                        assert best[0]==h
                        choices.append((h,n,m,best[1]))
                h,n,m,j=min(choices)
                spreads.append((N,name,str(r),ref if ref else '任意',n,m,str(h),f'{float(h):.8f}',j))
    store(out,'图6-3整数外界','请求数 红下界 蓝下界 黑上界 红黑比约 红蓝平均除以黑约',data)
    store(out,'两策略累计响应界','请求数 总到达偏移上限 比值门限 指数参数 最宽时请求数 上界向上',alone)
    store(out,'正反序累计响应界','请求数 门限来源 比值门限 速率比 最宽时请求数 最宽时机器数 参数乘1亿 上界向上',paired)
    store(out,'工时极差必要条件','请求数 门限来源 比值门限 机器数 最宽时请求数 最宽时机器数 下界精确值 下界约 重任务数',spreads)

if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

