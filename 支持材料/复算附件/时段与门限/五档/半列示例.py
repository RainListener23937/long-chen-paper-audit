"""[6] 图 5，横坐标逐点可变动至 13/32 列时，第 105 期可换档的精确例子。
python3 -B 半列示例.py 论文目录或PDF
"""
from pathlib import Path
import csv
import sys
from fractions import Fraction as F
import numpy as np
import 五档 as w
from 位置复核 import centers

a,b,table=w.source(Path(sys.argv[1]))
d=np.minimum(a,b)
strong=np.maximum(a,b)
root=Path(__file__).resolve().parent


def read(file):
    with (root/file).open(encoding='utf-8-sig',newline='')as f:
        return [tuple(map(int,v))for v in list(csv.reader(f))[1:]]


v={i:(x,y,z)for i,x,y,z in read('半列示例.csv')}
original={i:(z-y)//184400 for i,y,z in read('相容示例.csv')}
assert set(v)==set(w.SLOTS)
levels=(1844000,2024000,2212800,2391000,2555000)
swaps=[]
for i in w.RUN:
    _,y,z=v[i]
    k=levels.index(z-y)+10
    if k!=original[i]:
        swaps.append((i,original[i],k))
assert swaps==[(105,13,14)]
moves={i:v[i][0]-w.X(i)for i in w.SLOTS}
assert moves[105]==13 and max(abs(m)for i,m in moves.items()if i!=105)==12
assert sum(not m for m in moves.values())==252
print('更换期号、原档、另档',[(i,j-9,k-9)for i,j,k in swaps])
for (t,j),q in table.items():
    H=1-(F(v[t][j+1],10000)-15)/1840
    value=H*F(95,100)
    assert abs(value-F(q,10000))<F(1,20000)
    print('同一期门限',t,j,float(value),q/10000)

seen=np.zeros_like(d,bool)
for i in w.SLOTS:
    x,*ys=v[i]
    assert abs(x-w.X(i))<=13
    for y,ranges in zip(ys,centers(d,x,100,50)):
        assert any(10000*l<=y<=10000*h for l,h in ranges)
        seen[-(-(y-55000)//10000):(y+55000)//10000+1,
             -(-(x-176)//32):(x+176)//32+1]=True
    if i==w.SLOTS[-1]:
        continue
    u,*zs=v[i+1]
    delta=u-x
    assert delta>0
    # 横向间距不再固定。每个开列区间单独做连续线段覆盖检验。
    for m in range(x//32,(u+31)//32):
        p,q=max(0,32*m-x),min(delta,32*(m+1)-x)
        ink=np.flatnonzero(d[:,m:m+2].max(1)>=60).tolist()
        support=w.merge((k-1,k+1) for k in ink)
        for y,z in zip(ys,zs):
            l,h=sorted(y*(delta-j)+z*j for j in (p,q))
            assert any(10000*delta*s<=l and h<=10000*delta*e for s,e in support)
    # 每个像素列对应的精确反查范围。
    for m in range(-(-(x-64)//32),(u+64)//32+1):
        p,q=max(0,32*m-x-64),min(delta,32*m-x+64)
        for y,z in zip(ys,zs):
            l,h=sorted(y*(delta-j)+z*j for j in(p,q))
            seen[-(-l//(10000*delta))-2:h//(10000*delta)+3,m]=True
missing=strong*(~seen)
peak=missing[93:591,104:878].max()
assert peak<50
print('横坐标最大偏移 13/32 列，252 期横坐标不动')
print('554 个标记与 552 条线均通过，未能覆盖处的最大色深',int(peak))
