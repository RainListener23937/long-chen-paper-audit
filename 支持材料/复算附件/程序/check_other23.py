"""两份刊文表1、2与图3的条件核算。构造序列均非原文实验。只用标准库。
可选参数为核心论文包目录，若提供则另用 PyMuPDF 复核原表数字。
"""
from collections import deque
from fractions import Fraction as F
from math import log,prod
from pathlib import Path
import re
import sys
NAMES="ABCDE"
t=(11,11,16,15,10); t2=(13,11,13,13,13)
a=(10,13,12,15,13); b=(12,13,12,13,13)

def h(x):
    s=sum(x)
    return log(s)-sum(z*log(z) for z in x if z)/s

def proof_term(x):
    # 同一总量时此乘积越小，熵越大，故严格比较无需浮点。
    return prod(z**z for z in x if z)

def jump(x,i,j,d):
    y=list(x);y[i]-=d;y[j]+=d;y=tuple(y)
    assert d>0 and d<x[i]-x[j] and min(y)>=0
    assert sum(x)==sum(y) and proof_term(y)<proof_term(x)
    return y

def original(root):
    import pymupdf
    for n in (2,3):
        with pymupdf.open(next(root.glob(f'文献{n}*.pdf'))) as doc:
            words=' '.join(' '.join(doc[j-1].get_text().split()) for j in ([7,8] if n==2 else [14]))
            rows=re.findall(r'Node ([ABCDE]) (\d+) (\d+)',words)
            assert [i for i,_,_ in rows]==list('ABCDEABCDE')
            assert [int(l) for _,l,_ in rows]==list(t+t2)
            assert [int(r) for _,_,r in rows]==list(a+b)
            for col in (t,a,t2,b):assert f'{h(col):.4f}' in words
            print(f'文献 {n} 的表1、2及四个熵值已与刊本核对。')

def compare():
    print('各行依次为调度后、迁移后、熵增量、消除至 ln5 差额的比例、最大负载变化、离均差平方和减量')
    for x,y in [(t,t2),(a,b)]:
        old,new=h(x),h(y)
        print(round(old,8),round(new,8),round(new-old,8),round((new-old)/(log(5)-old),5),max(x),max(y),sum(u*u-v*v for u,v in zip(x,y)))
    print('新方法的熵领先量，调度后及迁移后',round(h(a)-h(t),8),round(h(b)-h(t2),8))
    assert max(t2)*sum(b)==max(b)*sum(t2) and proof_term(t2)>proof_term(b)

def same_items():
    # 同一份假设任务清单。各项以半单位整数表示。
    jobs=[17,4]+[1]*31+[7,7,8,17]+[1]*9+[2,6,7,11]
    route=[];x=(0,)*5
    for d in jobs:
        j=min((1,3,0,4,2),key=x.__getitem__)
        route.append(j)
        y=list(x);y[j]+=d;y=tuple(y)
        if sum(x):
            # 精确检查调度后熵上升
            assert sum(y)**(sum(y)*sum(x))*proof_term(x)**sum(y)>sum(x)**(sum(x)*sum(y))*proof_term(y)**sum(x)
        x=y
    assert x==tuple(2*q for q in a)
    sched=[[7,8]+[1]*7,[7,7]+[1]*8,[17,6]+[1]*9,[17,4]+[1]*9,[2,11]+[1]*7]
    base=[]
    for d in jobs:
        k=next(j for j,z in enumerate(sched) if d in z)
        sched[k].remove(d);base.append(k)
    assert all(not v for v in sched)
    runs=[('对照',base,t,t2,[(48,2,4),(2,3,0)]),('新方法方案甲',route,a,b,[(2,3,0)]),('新方法方案乙',route,a,b,[(k,3,0) for k in (15,19,23,27)])]
    for label,origin,u,v,moves in runs:
        loc=origin[:]
        x=tuple(2*q for q in u)
        def recalc():return tuple(sum(k for k,j in zip(jobs,loc) if j==i) for i in range(5))
        assert recalc()==x
        hs=[h(x)]
        for k,i,j in moves:
            assert loc[k-1]==i
            x=jump(x,i,j,jobs[k-1])
            loc[k-1]=j
            assert recalc()==x
            hs.append(h(x))
        assert x==tuple(2*q for q in v)
        print(label,'假设迁移各步的熵',[round(k,8) for k in hs],'首次达到1.607的迁移次数',next(j for j,g in enumerate(hs) if g>=1.607))

def divide(x):
    return (tuple(i for i,k in enumerate(x) if 5*k>=sum(x)),tuple(i for i,k in enumerate(x) if 5*k<sum(x)))

def integer_rounds():
    # 放开队首先后次序，任何源与任何目标都允许，能继续时不限制轮数。
    q=deque([(a,*divide(a))]);seen=set();steps=set();round_ends=set()
    while q:
        x,s,r=q.popleft()
        if (x,s,r) in seen: continue
        seen.add((x,s,r))
        if x==b:
            steps.add((s,r))
            assert s and r
        if not s or not r:
            round_ends.add(x)
            q.append((x,*divide(x)));continue
        for i in s:
            for j in r:
                for d in range(1,x[i]-x[j]):
                    y=jump(x,i,j,d)
                    ns=tuple(k for k in s if 5*y[k]>=sum(y))
                    nr=tuple(k for k in r if 5*y[k]<sum(y))
                    q.append((y,ns,nr))
    assert steps and b not in round_ends
    print('全部正整数迁移，任意队内次序，含轮间重分前的扩展状态数',len(seen),'能作为完整轮结束的不同向量数',len(round_ends))
    print('所有已完成轮的可能终点', sorted(round_ends))
    print('命中表2右列时，所有可达的剩余队列组合',[(tuple(NAMES[k] for k in s),tuple(NAMES[k] for k in r)) for s,r in sorted(steps)])

def free_order():
    # 反向检验。若每次允许跳过队首，按三分之一单位计量，则能在第二轮收尾。
    x=tuple(3*v for v in a)
    print('若允许轮内跳过队首，分数迁移反例。每行最后为剩余来源、接收队列成员')
    for iteration,shifts in enumerate([[(3,0,1),(3,2,2),(3,0,9)],[(2,3,2),(0,3,4)]],1):
        s,r=divide(x)
        for idx,(i,j,d) in enumerate(shifts,1):
            assert i in s and j in r
            x=jump(x,i,j,d)
            s=tuple(k for k in s if 5*x[k]>=sum(x))
            r=tuple(k for k in r if 5*x[k]<sum(x))
            assert (not r or not s)==(idx==len(shifts))
            print(iteration,NAMES[i]+'→'+NAMES[j],str(d)+'/3',x,'/3',round(h(x),8),''.join(NAMES[k] for k in s),''.join(NAMES[k] for k in r) or '∅')
    assert x==tuple(3*v for v in b)
def no_cross_bounds():
    # [3] 定理2条件。按有理数核实札记内用到的每个临界值。
    m=F(sum(a),len(a))
    upper=(max(a)+m)/2
    need=2*min(b)-m
    low=(min(a)+m)/2
    print('定理2条件下均值、重回12所需的接收节点上界、第一轮来源下界、目标严格上界',m,need,low,upper)
    assert need==F(114,10) and low==F(113,10) and upper==F(138,10)
    assert sum(a)-3*m-upper==need
    first=2*need-m
    assert first==F(102,10) and min(a)+m-need>first
    assert (m+low)/2>need and low+(m-min(b))>need
    print('低至11.4所需的接收节点上界、低至此值后原目标下界',first,min(a)+m-need)
    print('两目标均出队后，新来源下界、降至12的接收方事后下界',(m+low)/2, low+m-min(b))
    # 不限制首轮配对且允许超过两端差的一半，即便各次至少移1也能完成两轮。
    x=tuple(2*v for v in a)
    for it,actions in enumerate([[(3,2,2),(3,0,7)],[(2,3,2),(0,3,3)]],1):
        s,r=divide(x)
        for k,(i,j,d) in enumerate(actions,1):
            assert i in s and j in r and d>=2
            x=jump(x,i,j,d)
            s=tuple(v for v in s if 5*x[v]>=sum(x))
            r=tuple(v for v in r if 5*x[v]<sum(x))
            assert (not s or not r)==(k==len(actions))
        print('非队首先行且可越过均分，半单位反例第',it,'轮末',x,'/2')
    assert x==tuple(2*v for v in b)

def figure3():
    # 图3按原图中标记中心读取，0.04 分钟约1.5618，0.14 分钟约2.1408。
    # 十分保守的三位小数界。换一种读取方式如达不到该精度，不能照搬本界。
    floor,ceil=2.135,1.565
    print('只改变一个源和一个目标的单次熵增不超过',round(log(2),8))
    for touched,parts in [(3,3),(4,2)]:
        r=(floor-ceil)/log(parts)
        bound=-r*log(r/touched)-(1-r)*log((1-r)/(9-touched))
        assert r>touched/9 and bound<floor
        print('至多两次单对迁移，受影响节点数至多',touched,'质量占比下界',round(r,6),'终态熵上界',round(bound,6))
    x=(236,92)+(100,)*7
    y=jump(x,0,1,72)
    print('0.14 至 0.15 分钟最后一次小幅上升可由单次搬移解释',round(h(x),6),round(h(y),6))
if __name__=='__main__':
    if len(sys.argv)>1:original(Path(sys.argv[1]))
    compare();same_items();integer_rounds();free_order();no_cross_bounds();figure3()
