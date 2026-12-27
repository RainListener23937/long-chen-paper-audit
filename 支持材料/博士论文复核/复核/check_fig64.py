"""图 6-4 的整数纵值检验。与 first64.py 放在同一目录。
用法  python3 -B check_fig64.py 论文目录或文献1的PDF [输出目录]
只检验折线是否与纸面墨迹相容，连续值反例在同一次运行中给出。
"""
import csv
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from first64 import read, axes, markers

def get_columns(n,cal):
    sx,bx,sy,by,gx=cal
    X=bx+n*sx
    x=np.arange(int(np.ceil(X[0])),int(np.ceil(X[-1])))
    # 先只用线段内部，排掉折点附近及竖向网格。
    fit=(np.min(abs(x[:,None]-X),axis=1)>=8)&(np.min(abs(x[:,None]-gx),axis=1)>3)
    return X,x,fit

def paths(d,cal,X,x,t):
    """逐段枚举所有 0..350 的严格递增整数，再按相同的端点纵值拼接。"""
    _,_,sy,by,_=cal
    result=None
    for left,right in zip(X,X[1:]):
        u,v=np.triu_indices(351,1)
        for col in x[(x>=left)&(x<right)]:
            f=(col-left)/(right-left)
            y=np.rint(by+sy*((1-f)*u+f*v)).astype(int)
            ok=d[y,col]>=t
            u,v=u[ok],v[ok]
            if not len(u):
                return []
        if result is None:
            result=list(zip(u.tolist(),v.tolist()))
        else:
            follow=defaultdict(list)
            for a,b in zip(u.tolist(),v.tolist()):
                follow[a].append(b)
            result=[p+(q,) for p in result for q in follow[p[-1]]]
    return result

def coverage(d,cal,X,x,v):
    _,_,sy,by,_=cal
    y=np.rint(by+sy*np.interp(x,X,v)).astype(int)
    return d[y,x]

def table(out,name,header,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
        
def run(path,out):
    out.mkdir(parents=True,exist_ok=True)
    gray,d,c=read(path)
    cal=axes(gray)
    n,center=markers(d,cal)
    X,x,fit=get_columns(n,cal)
    print('深色标记横坐标',center,'请求数',n)
    print('取列范围',x[0],x[-1],'初筛',fit.sum(),'留出',(~fit).sum())
    for t in (100,120,140,160,180,200):
        print('横轴标记提取阈值',t,'请求数',markers(d,cal,t)[0])
    # 用较低阈值保留更多候选，再逐条检查所有列，给出随阈值变化的完整计数。
    candidates=paths(d,cal,X,x[fit],30)
    scans=np.array([coverage(d,cal,X,x,v) for v in candidates])
    core=scans[:,fit].min(1)
    test=scans[:,~fit].min(1)
    levels=[]
    for t in (30,35,40,45,48,49,50,51,52,53,55,60,65,66):
        levels.append([t,int(np.sum(core>=t)),int(np.sum(np.minimum(core,test)>=t))])
    table(out,'图6-4判据变化.csv',['亮度差下限','初筛解数','通过全部列的解数'],levels)
    print('阈值、初筛解数、完整解数',levels)
    winner=set()
    rows=[]
    # 用未纳入扫描的末端标记中心识别颜色。
    for i in np.flatnonzero(core>=50):
        v=candidates[i]
        xs=int(round(X[-1]))
        ys=int(round(cal[3]+cal[2]*v[-1]))
        marker=int(c[ys,xs])
        name='QoSbased' if abs(marker)<=10 else 'FCFS' if marker>0 else 'LCFS'
        row=[name,*v,core[i],test[i],marker]
        print(*row)
        rows.append(row)
        if test[i]>=50:
            winner.add(v)
    table(out,'图6-4全线候选.csv',['策略',*map(int,n),'初筛最小亮度差','留出最小亮度差','末点红减蓝'],rows)
    for omit in range(17):
        a=axes(gray,omit)
        X1,x1,fit1=get_columns(n,a)
        got=set(paths(d,a,X1,x1,50))
        print('删去刻度号',omit,'新增',sorted(got-winner),'丢失',sorted(winner-got))
    # 实数反例。将最高一条在 30..110 的四点替换成一条直线。
    v=np.array(max(winner,key=lambda x:x[-1]),float)
    use=(n>=30)&(n<=110)
    v[use]=2*n[use]+14.5
    print('实数对照',v,'全线最小亮度差',min(coverage(d,cal,X,x,v)))
    
if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else Path('.'))
