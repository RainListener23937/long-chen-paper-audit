"""逐点读取文献 3 所嵌原始位图。直接运行 python extra.py <核心论文包或文献3的PDF路径>。"""
from pathlib import Path
import math
import sys
import csv
import numpy as np
from pypdf import PdfReader

def spans(mask):
    idx=np.flatnonzero(mask)
    if not len(idx):return []
    return [(int(chunk[0]),int(chunk[-1])) for chunk in np.split(idx,np.flatnonzero(np.diff(idx)>1)+1)]

def load_figs(path):
    d=PdfReader(next(path.glob('文献3*pdf')) if path.is_dir() else path)
    figs={}
    for page,figs_on_page in [(14,[(1,1,5),(2,6,11)]),(15,[(3,12,16),(4,17,22)]),(16,[(5,23,28)])]:
        tiles={int(im.name.split('.')[0][2:]):np.asarray(im.image.convert('RGB')) for im in d.pages[page].images}
        for f,first,last in figs_on_page:
            a=np.concatenate([tiles[i] for i in range(first,last+1)])
            black=a.max(axis=2)<50
            red=(a[:,:,0]>200)&(a[:,:,1]<30)&(a[:,:,2]<30)
            blue=(a[:,:,2]>200)&(a[:,:,1]<30)&(a[:,:,0]<30)
            figs[f]=(black,red,blue)
    return figs

META={
 1:(236,1794,0,160,'ms'), 2:(235,1379,.4,.9,'efficiency'),3:(261,1379,0,2.5,'nat'),
 4:(323,1862,0,1200,'ms'),5:(275,1830,0,100,'efficiency'),
}
heights={}
rows=[]
def scale(f,y):
    _,y0,low,high,_=META[f]
    return low+(high-low)*(y0-y)/heights[f]

def record(f,k,series,x,y):
    value=scale(f,y)
    rows.append([{1:5691,2:5691,3:5692,4:5692,5:5693}[f],f,k,series,x,y,round(value,5),META[f][-1]])
    return value

def extract(figs):
    for f,(black,red,blue) in figs.items():
        x0,y0,low,high,_=META[f]
        # 纵轴线为 7 px，顶端黑线的起始行加 3 取线端中心，底部取横轴中心。
        ytop=spans(black[:,x0])[0][0]+3
        heights[f]=y0-ytop
        assert (y0-3,y0+3) in spans(black[:,x0+28])
        print(f'图{f}，图像宽高 {black.shape[1]}×{black.shape[0]}，轴 x={x0}，纵轴范围 {low}–{high}，对应像素 y={y0}–{ytop}')
    times={}
    eff={}
    for f,ks,xs in [
       (1,[1,2,4,6,8,10,12,14,16,18,20],[236,461,686,911,1136,1361,1586,1811,2036,2262,2487]),
       (2,[2,4,6,8,10,12,14,16,18,20],[235,575,916,1257,1598,1939,2280,2621,2962,3304])]:
        black,red,_=figs[f]
        print(f'图{f}  节点数、横坐标、黑方块与红圆心纵坐标、MEMBLB 与 TTVBLB 读数')
        for k,x in zip(ks,xs):
            yr=spans(red[:,x])[-1]
            assert 39<=yr[1]-yr[0]<=44,(f,k,x,yr)
            rc=sum(yr)/2
            # 红色圆会遮挡低层黑方块。黑方块纵向 38 像素，若可见下边，中心距下边 18.5 像素。
            # 首个或前两个点几乎重合，用距圆心 18 像素处的黑方块边缘保留被遮挡的上、下端。
            if (f==1 and k in [1,2]) or (f==2 and k==2):
                edge=x+18
                assert black[int(rc)-18,edge] or black[int(rc)-17,edge]
                assert black[int(rc)+18,edge] or black[int(rc)+17,edge]
                bc=rc
            else:
                y0=META[f][1]
                sx=x if k!=20 else x-6
                visible=spans(black[:y0-8,sx])[-1]
                bc=visible[1]-18.5
                if f==2:assert visible[1]-visible[0]==37
            vals=(record(f,k,'MEMBLB',x,bc),record(f,k,'TTVBLB',x,rc))
            (times if f==1 else eff)[k]=vals
            print(k,x,bc,rc,*[round(v,4) for v in vals])
    black=figs[3][0]
    trajectory={}
    print('图3  时间标签 min、横坐标、方块中心纵坐标、熵读数、按熵值需要的最少正负载节点数')
    for k,x in zip([0,.03,.04,.14,.15,2,4,6,8,9.6,9.8,10,10.1,10.2,10.3,10.4],[261,438,615,793,970,1147,1324,1502,1679,1856,2034,2211,2388,2566,2743,2920]):
        sx=x+(9 if k==0 else (-9 if k==10.4 else 0))
        y=spans(black[:1380,sx])[-1][0]
        if y==1376:y=spans(black[:1376,sx])[-1][0]
        yc=1379 if y==1360 else y+18.5
        v=record(3,k,'single curve',x,yc);trajectory[k]=v
        print(k,x,yc,round(v,4),math.ceil(math.exp(v)) if v>0 else '单个正负载节点，或总负载为0另作约定')
    bars={4:{},5:{}}
    for f in [4,5]:
        black,red,blue=figs[f]
        print('图',f,'任务数、柱顶外缘、依次为 TTVBLB、GABLB、MEMBLB 柱顶描边中线读数')
        y0=META[f][1]
        for j,k in enumerate([20,40,60,80,100,200]):
            xs=[x+388*j for x in ([414,516,619] if f==4 else [365,466,569])]
            ys=[spans(black[:y0-7,x])[-1][0] for x in xs]
            # 柱顶描边同宽 5 px，取中线，避免外缘导致全部读数偏大。
            assert red[ys[1]+5,xs[1]] and blue[ys[2]+5,xs[2]]
            vals=[record(f,k,label,x,y+2) for label,x,y in zip(['TTVBLB','GABLB','MEMBLB'],xs,ys)]
            bars[f][k]=vals
            print(k,ys,*[round(v,3) for v in vals])
    return times,eff,trajectory,bars

def checks(t,e,tr,bars):
    print('图1最短耗时、图2最高效率对应节点号，顺序 MEMBLB、TTVBLB')
    for j in [0,1]:print(min(t,key=lambda k:t[k][j]),max(e,key=lambda k:e[k][j]))
    print('图1与图2，节点总数 p，同一算法和节点的 p T E 与 (p-1) T E。若为标准并行效率，则其中一组应始终等于 T1 约 128 ms')
    for k in e:
        print(k,*[round(p*t[k][j]*e[k][j],2) for p in (k,k-1) for j in (0,1)])
    print('p=10 时，按总节点和计算节点两种定义反算并行效率，两算法依次为 MEMBLB、TTVBLB')
    for p in (10,9):print(p,*[round(t[1][j]/p/t[10][j],4) for j in (0,1)])
    print('若是标准并行效率，12→16 节点的效率倍数理论值与图示值。每行按总节点数、仅计算节点、图示的顺序')
    for j in (0,1):
        print(*[round((12-s)*t[12][j]/((16-s)*t[16][j]),4) for s in (0,1)],round(e[16][j]/e[12][j],4))
    assert max(k for k,v in tr.items() if v>0)==10.2 and min(k for k,v in tr.items() if v>0)==.04
    assert tr[.15]>math.log(8) and tr[9.8]>math.log(8)
    print('图3 正熵首末点相距毫秒',(10.2-.04)*60000,'与图1两个10节点时长之比')
    print(*[round((10.2-.04)*60000/d) for d in t[10]])
    print('图3 估读值均高于ln8的两个平台采样点（.15 和 9.8 min），时间间距毫秒和与图1两个10节点时长之比')
    print((9.8-.15)*60000,*[round((9.8-.15)*60000/d) for d in t[10]])
    print('正熵两端标签按末位四舍五入估计，图1给两个算法都放宽到35毫秒，仍超过此倍率')
    print((10.2-.05-.04-.005)*60000/35)
    print('图4/5，任务数，耗时×效率（若图5按百分数读）依次 TTVBLB、GABLB、MEMBLB，再列 TTVBLB 对另外两者的时间差')
    for n,ts in bars[4].items():
        print(n,*[round(a*b/100,3) for a,b in zip(ts,bars[5][n])],round(ts[0]-ts[1],2),round(ts[0]-ts[2],2))
    print('效率提升：按正文 0.83 对 0.74，及各自上下浮动0.005所给相对提升上界，百分数')
    print((.83/.74-1)*100,(.835/.735-1)*100)

if __name__=='__main__':
    figs=load_figs(Path(sys.argv[1]))
    t,e,tr,bars=extract(figs)
    checks(t,e,tr,bars)
    with Path('extra.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.writer(out);writer.writerow(['刊页','图号','横轴标签','系列','像素x','像素y','估读值 非原始观测','纵轴单位或名称']);writer.writerows(rows)
    assert len(rows)==94
