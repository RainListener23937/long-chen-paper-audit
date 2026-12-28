"""若 [6] 图 5 的五档是逐五分钟更新的预测，反推输入间距的必要结构。
先运行 五档.py。运行 python3 -B 反推.py 论文目录或PDF [已有读数目录]
"""
from fractions import Fraction as F
from collections import Counter
from itertools import groupby, combinations, product
from argparse import ArgumentParser
from pathlib import Path
import csv
import 五档 as w


def report(source,out):
    _,_,tab=w.source(source)
    def gap(t):
        diff=tab[t,0]-tab[t,1]
        # 两个门限分别允许前后半个末位。这里保留共同纵轴尺度。
        return F(diff-1,9500),F(diff+1,9500)
    with (out/'五档归属.csv').open(encoding='utf-8-sig',newline='')as f:
        table={int(i):'ABCDE'[int(k)-1]for i,a,b,c,k in list(csv.reader(f))[1:] if k}
    assert set(table)==set(w.RUN) and table[100]=='D' and table[200]=='B'
    low,high=F(645,1000),F(655,1000)
    scale=F(64400,35),F(64600,35)
    U=dict(zip('ABCDE',((184,186),(202,206),(220,224),(239,242),(255,261))))
    for color,i in (('B',200),('D',100)):
        h=gap(i)
        U[color]=h[0]*scale[0],h[1]*scale[1]
    def bounds(pair):
        a,b=pair
        if a==b:
            return U[a]
        def intervals(k):
            return gap(100 if k=='D'else 200) if k in 'BD'else U[k]
        vals=[]
        for alpha,x,y,s in product((low,high),intervals(a),intervals(b),scale):
            if a in 'BD':
                x*=s
            if b in 'BD':
                y*=s
            vals.append((y-(1-alpha)*x)/alpha)
        return min(vals),max(vals)
    # 输入差 = 旧预测差 + (新预测差 - 旧预测差)/alpha。
    # 固定其余量，它对系数、刻度和各档值逐个单调，所以端点列举给出外界。
    patterns=[table[t]+table[t+1]for t in range(73,276)]
    count=Counter(patterns)
    groups=[(pair,len(list(q)))for pair,q in groupby(patterns)]
    assert len(groups)==24 and len(count)==14
    intervals={pair:bounds(pair)for pair in count}
    print('各档行差外界',U)
    rows=[]
    for name,(a,b)in sorted(intervals.items(),key=lambda x:x[1][0]):
        rows.append([name,count[name],a,b,float(a),float(b)])
        print(name,count[name],float(a),float(b))
    overlap={frozenset([k,v])for k,v in combinations(count,2)
             if max(intervals[k][0],intervals[v][0])<=min(intervals[k][1],intervals[v][1])}
    assert overlap=={frozenset(g.split())for g in ('DC AB','ED BC','EE BD')}
    assert all(frozenset((x[0],y[0]))not in overlap for x,y in zip(groups,groups[1:]))
    # 若三对都合并，则 (2a-1)(D-B)=a(1-a)(D-A)，两侧界相反。
    assert U['D'][0]-U['A'][1]>53
    assert U['D'][1]-U['B'][0]<38
    assert (2*high-1)*38 < high*(1-high)*53
    assert intervals['DB'][1] < 184
    print('DB 上界',intervals['DB'][1])
    print('203 个相邻对，14 种转换，反推输入至少 12 种间距，连续等值段恰好 24 个')
    w.save(out,'五档反推.csv','相邻两档 对数 下界分数 上界分数 下界 上界',rows)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path,nargs='?',default=Path(__file__).with_name('读数'))
    args=p.parse_args()
    report(args.source,args.out)
