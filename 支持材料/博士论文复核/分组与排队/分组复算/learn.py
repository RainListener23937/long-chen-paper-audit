"""图 6-4 不相交分组。第 1 组只看 30、70、130、190 档。
本文件只用标准库搜索整数直线和一般直线，没有调用 C++ 的筛选逻辑。
"""
import csv
from fractions import Fraction as Z
from math import gcd, floor, ceil
from itertools import combinations, product
from pathlib import Path
import sys

N=(7,30,50,70,110,130,160,190)
NAMES=('FCFS','LCFS','QoSbased')
# 各项依次为训练档起点、检验档起点与下标步长。训练和检验各四档。
GROUPS=[(1,0,2),(0,1,2),(4,0,1),(0,4,1)]
KNOWN=(0,1,2,1,2)

def pairs(start,d,t):
    return [(i+max(t,0),i+max(-t,0)) for i in range(start,start+4*d-abs(t),d)]

def rules(d,expanded=False):
    mx=8 if expanded else 4
    for x,y in combinations(range(3),2):
        for t,p,q in product((-d,0,d),range(1,mx+1),range(-mx,mx+1)):
            if q==0 or gcd(p,abs(q))>1 or (not expanded and min(p,abs(q))!=1):
                continue
            yield x,y,t,p,q

def train(visible,group=0,integer=True,expanded=False):
    """visible 用原档位序号作键，每个值依次含红、蓝、黑。未给其他四档。"""
    start,_,d=GROUPS[group]
    assert sorted(visible)==list(range(start,start+4*d,d))
    fits=[]
    for c in rules(d,expanded):
        x,y,t,p,q=c
        ij=pairs(start,d,t)
        z=[p*visible[i][x]+q*visible[j][y] for i,j in ij]
        v=[min(i,j) for i,j in ij]
        m=len(z);h=sum(v); s=sum(z)
        slope=Z(m*sum(i*k for i,k in zip(v,z))-h*s,m*sum(i*i for i in v)-h*h)
        # 对实斜率 b0，最小二乘目标另加 G*(b-b0)^2+m*(a-a(b))^2。
        # G=Σ(i-均值)^2≥2，m≤4，m<3G。就近取整时增量至多 (G+m)/4<G。
        # 故 |b-b0|≥1 不可能最优，截距也只需取两侧整数。保留所有并列。
        opt=None
        for b in sorted({floor(slope),ceil(slope)} if integer else {slope}):
            a0=Z(s-b*h,m)
            for a in sorted({floor(a0),ceil(a0)} if integer else {a0}):
                e=tuple(k-a-b*i for i,k in zip(v,z))
                score=Z(sum(r*r for r in e),m*(p+abs(q))**2)
                f=(score,c,a,b,e)
                if opt is None or score<opt:
                    opt=score; baseline=[f]
                elif score==opt:
                    baseline.append(f)
        fits.extend(baseline)
    return sorted(fits)

def test(fit,held,group):
    _,start,d=GROUPS[group]
    _,(x,y,t,p,q),a,b,_=fit
    return tuple(p*held[i][x]+q*held[j][y]-a-b*min(i,j)
                 for i,j in pairs(start,d,t))

def run(P,out):
    out.mkdir(parents=True,exist_ok=True)
    def split(P,group):
        u,v,d=GROUPS[group]
        return tuple({i:tuple(row[i] for row in P)for i in range(start,start+4*d,d)} for start in (u,v))
    bytest=[]
    for group in range(4):
        vis,hid=split(P,group)
        for integer,larger in product([True,False],[False,True]):
            fits=train(vis,group,integer,larger)
            assert len(set(row[1] for row in fits))==(774 if larger else 126)
            for i,fit in enumerate(fits):
                score,(x,y,t,p,q),a,b,err=fit
                delta=test(fit,hid,group)
                if i==0 or fit[1]==KNOWN or score==fits[0][0]:
                    print(group,'整数' if integer else '实值',774 if larger else 126,i+1,
                          fit[1],str(a),str(b),str(score),' '.join(map(str,delta)))
                if i==0 and group==0 and not larger:
                    assert fit[1]==KNOWN and score<fits[1][0]
                    if integer:assert (a,b,err,delta)==(81,94,(-1,0,0),(-1,1,-1))
                if i>=6 and fit[1]!=KNOWN and score!=fits[0][0]:continue
                bytest.append((' '.join(str(N[j])for j in vis),'整数'if integer else'实值',
                               774 if larger else 126,i+1,score,NAMES[x],NAMES[y],t,p,q,a,b,
                               ' '.join(map(str,err)),' '.join(map(str,delta))))
    save(out,'四档拟合','训练请求数 直线 候选数 排序位置含并列 归一均方 行一 行二 行一下标减行二下标 系数一 系数二 截距 斜率 训练偏差 检验偏差',bytest)
    # 检验每次只移动一个训练读数一分。
    v,h=split(P,0)
    changed=[]
    for j,k,e in product(sorted(v),range(3),[-1,1]):
        g=v.copy()
        g[j]=tuple(a+e*(u==k)for u,a in enumerate(v[j]))
        row=[N[j],NAMES[k],e]
        for integer in [True,False]:
            f=train(g,integer=integer);score=f[0][0]
            win=[a for a in f if a[0]==score]
            row.extend((len(win),int(any(a[1]==KNOWN for a in win))))
            if integer:row.append(int(any(a[1:4]==(KNOWN,81,94)for a in win)))
        changed.append(row)
    save(out,'四档改动一分','档 行 改动 整数并列数 整数配对在第一名中 含原整直线 实数并列数 实数配对在第一名中',changed)
    # 把其余四档作为预测对象时，不借助红蓝合计。三个红点的可用区间只取决于可见红点和黑线。
    preds=[(i,81+94*(i-2)-2*P[1][i-2]) for i in (2,4,6)]
    cases=[]
    for i,pred in preds:
        cases.append((N[i-2],P[1][i-2],N[i],pred,P[0][i],P[0][i]-pred,
                      P[0][i-1]+1,P[0][i+1]-1))
    save(out,'三点复原','蓝线请求数 蓝分 红线请求数 预测 红分 红减预测 单调下界 单调上界',cases)

def save(out,name,header,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(rows)

if __name__=='__main__':
    P=[tuple(map(int,s.split()))for s in Path(sys.argv[1]).read_text().splitlines()]
    run(P,Path(sys.argv[2]))

