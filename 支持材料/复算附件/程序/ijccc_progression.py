"""[5] 图 8 读写五档的增量结构和两图互算。标准库 Python 3.9+。
python3 -B ijccc_progression.py paired22.csv 输出目录
输入沿用 review_grid.py 已从原 PDF 提取的整数格号，仅取前四列。
"""
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations,product
from math import floor,ceil
import csv,sys

def save(path,labels,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(labels.split())
        for row in rows:
            assert len(row)==len(labels.split())
            w.writerow(row)

def interval(grid,axis,radius=F(1,2)):
    return ((grid-radius)*axis/1615,(grid+radius)*axis/1615)

def round_grid(x,axis):
    # 正中间的半格朝下。本文展示的 12 个格号没有边界点。
    return ceil(F(1615*x,axis)-F(1,2))

def slopes(bounds,j):
    # 五个值四次增量。去掉第 j 次增量后，左右各为一段等差数列，斜率相同，
    # 截距可以不同。每一段的截距区间非空当且仅当各下界均不超过各上界。
    pairs=[(u,v) for u,v in combinations(range(5),2) if not u<j<=v]
    low=max((bounds[v][0]-bounds[u][1])/(v-u) for u,v in pairs)
    high=min((bounds[v][1]-bounds[u][0])/(v-u) for u,v in pairs)
    return low,high

def multiples(bound,step):
    lo,hi=bound
    return range(ceil(lo/step)*step,floor(hi/step)*step+1,step)

def solutions(bounds,step):
    # 允许四个增量中的任意三个相等，第四个不限大小和方向。
    found=[]
    for t in product(*(multiples(pair,step) for pair in bounds)):
        d=[y-x for x,y in zip(t,t[1:])]
        if max(map(d.count,d))>=3:
            found.append(t)
    return found

def cross(a,b):
    return [(max(x[0],y[0]),min(x[1],y[1])) for x,y in zip(a,b)]

def run(source,destination):
    with Path(source).open(encoding='utf-8-sig') as f:
        rows=list(csv.reader(f))[1:]
    out=Path(destination)
    out.mkdir(exist_ok=True,parents=True)
    assert len(rows)==22
    scan=[]
    for group in ('Xen','TCCVSS'):
        data=[row for row in rows if row[0]==group]
        assert len(data)==11 and [r[1] for r in data[-6:]]==['512KB','1MB','2MB','4MB','8MB','16MB']
        for label,c,axis in [('写',2,14000),('读',3,12000)]:
            for i in range(7):
                bounds=[interval(int(r[c]),axis) for r in data[i:i+5]]
                for j in range(1,5):
                    low,high=slopes(bounds,j)
                    scan.append([group,label,data[i][1],data[i+4][1],j,int(low<=high),
                                 round(float(low),6),round(float(high),6)])
    save(out/'图8连续五档检查.csv','组别 面板 起点 末点 例外增量序号 实数解存在 斜率下界 斜率上界',scan)
    for row in scan:
        if row[5]:
            print(*row)
    data=[r for r in rows if r[0]=='TCCVSS'][-6:]
    # 每一面板单独求解。其余五档与 512KB 分开，后者不参与等差条件。
    summary=[]
    for radius in [F(1,2),F(51,100),F(55,100)]:
        w=[interval(int(r[2]),14000,radius) for r in data]
        r=[interval(int(row[3]),12000,radius) for row in data]
        for step in [1,2,3,4,5,6,10]:
            for label,bounds in [('写',w),('读',r),('同时',cross(w,r))]:
                found=solutions(bounds[1:],step)
                first=list(multiples(bounds[0],step))
                summary.append([float(radius),step,label,len(first),len(found),
                                '/'.join(map(str,first)),' / '.join(' '.join(map(str,t)) for t in found)])
                if step==5 and radius==F(1,2):
                    print(label,first,found)
                    if label=='写':
                        assert len(first)==len(found)==1
                        prediction=first+list(found[0])
    save(out/'图8增量假设敏感性.csv','允许格差 倍数 面板 首档候选数 其余五档解数 首档候选 其余五档候选',summary)
    check=[]
    for row,x in zip(data,prediction):
        for label,c,axis in [('写',2,14000),('读',3,12000)]:
            v=F(x*1615,axis)
            z=round_grid(x,axis)
            g=int(row[c])
            check.append([label,row[1],x,round(float(v),7),z,g,int(z==g),round(float(abs(g-v)),7)])
    print('命中',sum(row[6] for row in check),'/',len(check))
    save(out/'图8两面板格号预测.csv','面板 请求大小 演示数值 投影 取整格号 刊图格号 相同 距刊图格数',check)

if __name__=='__main__':
    if len(sys.argv) not in (2,3):
        raise SystemExit('用法 python3 -B ijccc_progression.py paired22.csv 输出目录')
    src=Path(sys.argv[1])
    # 主入口依次调用 review_grid.py 和本程序，在输出目录中接收前一步格号。
    if src.is_dir():
        src=Path.cwd()/'paired22.csv'
    run(src,sys.argv[2] if len(sys.argv)==3 else Path.cwd())
