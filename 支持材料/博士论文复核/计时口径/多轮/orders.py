"""运行 python3 -B orders.py，逐项重放 80 轮等权清单。
若加一个参数“项目根目录”，另从文献 [1] 原图逐列验线。
"""
import csv
from fractions import Fraction as Q
from pathlib import Path
from heapq import heapreplace
import sys

N=(7,30,70,100,130,160,190)
machines=16
def lists():
    reference=sorted([1]*160+[132*j for j in range(1,16)]*2)
    with Path(__file__).with_name("orders.csv").open(encoding="utf-8-sig") as f:
        r=csv.reader(f)
        assert tuple(map(int,next(r)[1:-1]))==N
        for row in r:
            c=int(row[0])
            pos=tuple(map(int,row[1:-1]))
            long_jobs=[132*int(x,16) for x in row[-1]]
            jobs=[]
            k=0
            for n,h in zip(N,pos):
                assert k<=h<=30 and h-k<=n-len(jobs)
                jobs.extend(long_jobs[k:h])
                jobs.extend([1]*(n-len(jobs)))
                k=h
            assert sorted(jobs)==reference
            yield c,jobs
def dispatch(jobs,rule):
    # S/T=e^{-w/D}/p，T=p。p=1 时 1/D=20，p=132j 时 1/D=16-j。
    # w=0 优先短项。w>=1 时相邻两档的分数比从下列严格界得出。
    assert Q(8,3)>2 and Q(8,3)**5>132
    times=[0]*machines
    pending=list(enumerate(jobs))
    for _ in jobs:
        start=times[0]
        if rule=="F": j=0
        elif rule=="L": j=-1
        elif rule=="Q":
            # 开工时刻均为整数，同耗时按原清单先后次序。
            j=min(range(len(pending)),key=lambda k:pending[k][1] if start==0 else -pending[k][1])
        else: raise ValueError(rule)
        _,p=pending.pop(j)
        heapreplace(times,start+p)
    return max(times)
def results():
    rows=list(lists())
    assert len(rows)==16 and sum(c for c,_ in rows)==80
    grand=sorted(rows[0][1])
    print("最长一档总工作量",sum(grand))
    c,s=rows[0]
    first=[[dispatch(s[:n],rule) for n in (160,190)] for rule in "QFL"]
    assert c==25 and first==[[10,1990],[10,3838],[10,3828]]
    print("首种排列的 160 与 190 项，黑红蓝",first)
    values={}
    for rule in "QFL":
        total=[]
        for n in N:
            t=sum(c*dispatch(j[:n],rule) for c,j in rows)
            total.append(Q(t,80))
        values[rule]=total
        print(rule,*(f"{float(v):.4f}" for v in total))
    assert [80*values[r][-1] for r in "QFL"]==[159200,306780,282971]
    for n in (30,70,130,160,190):
        vol=sum(c*sum(j[:n]) for c,j in rows)
        singles=sum(c*sum(x==1 for x in j[:n]) for c,j in rows)
        print(n,"每项平均工作量",Q(vol,n*80),"长项数合计",n*80-singles)
    return values
def pixels(root,values):
    from math import ceil
    sys.path.insert(0,str(root/"支持材料"/"博士论文复核"/"曲线溯源"/"七档刻度"))
    import raw
    _,_,d,c,axes=raw.raw()
    sx,bx,sy,by,_=axes
    X=[Q(float(bx+sx*n)) for n in N]
    for rule,seq in values.items():
        D=[]
        C=[]
        horizontal=[]
        err=[]
        for j,(x0,x1) in enumerate(zip(X,X[1:])):
            for x in range(ceil(x0),ceil(x1)):
                v=seq[j]+(x-x0)*(seq[j+1]-seq[j])/(x1-x0)
                row=Q(float(by))+Q(float(sy))*v
                y=round(row)
                err.append(abs(y-row))
                assert abs(y-row)<=Q(1,2) and d[y,x]>=40
                D.append(d[y,x])
                if j>=3:
                    a=int(c[y,x])
                    C.append(a)
                    if rule=="Q":assert abs(a)<=5 and 1500<=y<1665
                    if rule=="F":assert a>0
                    if rule=="L":assert a<0
                horizontal.append(x)
        assert horizontal==list(range(497,985))
        print(rule,len(D),"处命中，最小亮度差",min(D),"后段红减蓝范围",min(C),max(C),"最大纵向取整误差",float(max(err)))
if __name__=="__main__":
    v=results()
    if len(sys.argv)>1:pixels(Path(sys.argv[1]).resolve(),v)
