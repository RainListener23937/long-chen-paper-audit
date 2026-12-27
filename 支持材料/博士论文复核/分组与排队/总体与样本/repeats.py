"""同速独立指数服务时长。比较两串指数阶段谁先走完。无抽样。"""
from fractions import Fraction as F
from pathlib import Path
import csv
import sys
from math import ceil
from decimal import Decimal, localcontext, ROUND_CEILING

GRID = 10**80

def show(x):
    with localcontext() as ctx:
        ctx.prec=8
        ctx.rounding=ROUND_CEILING
        return str(Decimal(x.numerator)/Decimal(x.denominator))

def save(path,header,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as g:
        w=csv.writer(g)
        w.writerow(header.split())
        w.writerows(rows)

def data(file,scorefile):
    with file.open(encoding='utf-8-sig') as f:
        reader=csv.reader(f);next(reader)
        times={(s,int(n)):(F(a),F(b))for s,n,a,b in reader}
    with scorefile.open(encoding='utf-8-sig') as f:
        reader=csv.reader(f);next(reader)
        scores={(int(d),s):F(v[-1])for d,s,*v in reader}
    assert len({n for _,n in times})==7
    assert times['T2',7][0]>F(15201,1000)
    assert times['T2',100][1]<F(661752,1000)
    assert scores[40,'蓝7']==F(25,2)
    assert scores[40,'黑30']==72
    return times,scores

def upper(h,n,m,q,k,ratio):
    # h 档全体提前到 0。n 档前 k 项只计服务，后 n-k 项从空系统同刻开始。
    # 先除去公共 1/m 和服务时长尺度。再将两侧乘以 ratio 的分母。
    a,b=ratio.numerator,ratio.denominator
    left=[max(m,i)*b for i in range(1,h+1)] * q
    right=[max(m,j-k)*a for j in range(1,n+1)] * q
    # p[j] 表示剩余的右串先走完。右串长零时直接为 1。其它格向上取整。
    p=[0]*len(right)+[GRID]
    for x in left:
        for j in range(len(right)-1,-1,-1):
            y=right[j]
            p[j]=(y*p[j]+x*p[j+1]+x+y-1)//(x+y)
    # 沿一条路径，移动次数至多是两串长度之和。
    return F(p[0],GRID)

def small(h,n,m,q,k,ratio):
    # 只用作小例的逐格精确分数核对。反转同一串的次序不得改变概率。
    import functools
    a,b=ratio.numerator,ratio.denominator
    x=[max(m,i)*b for i in range(1,h+1)] * q
    y=[max(m,j-k)*a for j in range(1,n+1)] * q
    @functools.lru_cache(None)
    def rec(i,j):
        if j==len(y):return F(1)
        if i==len(x):return F(0)
        return (y[j]*rec(i+1,j)+x[i]*rec(i,j+1))/(x[i]+y[j])
    return rec(0,0)

def check():
    for v in [(2,5,1,2,1,F(3,7)),(5,7,3,2,0,F(11,4)),(7,9,2,3,5,F(123,400)),(3,3,2,4,0,F(1))]:
        z=small(*v)
        assert 0<=upper(*v)-z<=(v[0]+v[1])*v[3]*F(1,GRID)
    assert z==F(1,2)
    # 三轮的主比较也按未舍入分数独立核对最高的一格。
    v=(7,100,4,3,4,F(15201,661752))
    z=small(*v)
    assert 0<=upper(*v)-z<=321*F(1,GRID)
    return z

def run(outer,scorefile,out):
    out.mkdir(parents=True,exist_ok=True)
    t,s=data(outer,scorefile)
    cases=[(m,q)for q in range(1,13)for m in range(1,8)
           if 30*q>=s[40,'黑30'] and min(m,7)*q<=s[40,'蓝7']]
    assert max(m for m,q in cases)==4 and min(q for m,q in cases)==3
    assert len(cases)==17
    spec=[(7,100,F(15201,661752)),(7,100,F(15,662)),(7,100,F(14,670)),
          (7,100,F(12,680)),(8,99,F(15201,661752)),(8,99,F(14,670))]
    rows=[]
    maxima=[]
    for h,n,r in spec:
        for K in ['0','m','10','20','30','40']:
            top=[]
            for m,q in cases:
                k=m if K=='m' else int(K)
                p=upper(h,n,m,q,k,r)
                top.append((p,m,q))
                rows.append((h,n,str(r),K,m,q,show(p),str(p)))
            u,m,q=max(top)
            maxima.append((h,n,str(r),K,m,q,show(u),show(min(F(1),84*u))))
            if (h,n,r)==spec[0]:
                print(K,m,q,show(u),show(min(F(1),84*u)),flush=True)
                if K=='m':
                    assert (m,q)==(4,3)
                    assert check()<=u<F(55,10**10)
    save(out/'独立轮次.csv','小批量 大批量 先后比值 门限k 机器数 轮数 向上近似 分数上界',rows)
    save(out/'独立轮次上界.csv','小批量 大批量 先后比值 门限k 最宽机器数 最宽轮数 单对上界 颜色和档位选择乘84',maxima)
    # 不用图 6-4 对轮数加限制时可比较第一、二轮及更多轮。
    extra=[]
    for m in range(1,6):
        for q in [1,2,3,4,6,11]:
            for k in [0,m,10,20,30]:
                u=upper(7,100,m,q,k,spec[0][-1])
                extra.append((m,q,k,show(u)))
    save(out/'改变轮次.csv','机器数 轮数 门限k 单对上界',extra)
if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

