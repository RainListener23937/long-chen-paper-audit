"""图 6-4 首项限制叠加在图 6-3 红线的两个相邻增量上。"""
from fractions import Fraction as F
from pathlib import Path
from csv import DictReader
import sys
from prefix import save,bound,curves
from math import ceil,floor

def evaluate(path,root,out):
    out.mkdir(parents=True,exist_ok=True)
    lines=curves(path)
    def val(filename,strategy,n,bound):
        with (root/(filename+'-直接读数.csv')).open(encoding='utf-8-sig')as f:
            row,=[r for r in DictReader(f) if r['颜色']==strategy and int(r['请求数'])==n]
        return F(row[bound])
    blue=val('blue','蓝',7,'最高')
    black=val('train','黑',30,'最低')
    limits=[('只用黑线首段',6,None,None),
            ('线身外界',5,F(132,10),F(72)),
            ('标记外放一分',4, F(ceil(blue*100),100)+1,F(floor(black*100),100)-1),
            ('整数各放宽半分',4,F(23,2),F(147,2))]
    assert blue<F(1081,100) and black>F(7414,100)
    diff=2*floor(lines['T1',130][0])-ceil(lines['T1',100][1])-ceil(lines['T1',160][1])
    u=ceil(lines['T0',130][1])
    assert (diff,u)==(59,885)
    result=[]
    for name,top,lo,hi in limits:
        if hi:assert floor(30*lo/hi)==top
        for lag in (0,F(1,10),F(1,2),1):
            d=diff-30*lag
            c=u+129*lag
            smallest=min((a[-2],a[0],a[1]) for m in range(2,top+1) for a in bound(m,30,d,c))
            h,m,z=smallest
            result.append([name,lo,hi,top,lag,d,c,m,z,h,f'{float(h):.8f}'])
    save(out,'首档限制与时长极差','资源限制 蓝七上界 黑三十下界 机器上限 到达跨度 修正增量下界 修正时长上界 最宽时m 最宽时z 极差精确界 同界约',result)
if __name__=='__main__':
    evaluate(*map(Path,sys.argv[1:]))
