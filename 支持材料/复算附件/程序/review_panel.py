"""复核文献[4]图6、7可见形状，并不恢复原始观测。python review_panel.py [核心论文包目录] [输出目录]"""
from pathlib import Path
from itertools import combinations
import sys
import csv
import numpy as np
from pypdf import PdfReader

SOURCE=Path(sys.argv[1]) if len(sys.argv)>1 else Path('核心论文包')
OUT=Path(sys.argv[2]) if len(sys.argv)>2 else Path.cwd()
OUT.mkdir(parents=True,exist_ok=True)
PDF=PdfReader(next(SOURCE.glob('文献4_*.pdf')))
LABELS=['none','Whirlpool','SHA-1','basic128','basic256']
SERIES=[k+'_'+name for k in 'abcd' for name in LABELS]
SCATTER=[np.asarray(im.image.convert('RGB'),float) for im in PDF.pages[7].images]
panels=[np.asarray(im.image.convert('RGB'),float) for p in [8,9] for im in PDF.pages[p].images]
assert [im.shape[:2] for im in panels]==[(599,763),(593,751),(596,757),(597,755)]

def write(name,header,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(header.split())
        for row in rows:
            assert len(row)==len(header.split())
            w.writerow([round(v,9) if isinstance(v,(float,np.floating)) else v for v in row])

def fit(u,v):
    k,c=np.polyfit(u,v,1)
    err=v-(k*u+c)
    return np.corrcoef(u,v)[0,1],k,c,np.sqrt(np.mean(err**2)),np.max(abs(err))

colors=np.array([[1,0,0],[0,0,1],[0,1,0],[0,1,1],[1,0,1]],bool)
origins=[(57.2,551.2),(54.2,550.2),(55.2,550.2),(54.2,550.2)]
limits=[(.5,5,4),(1,6,3.5),(1,10,3),(0,14,3)]
def curve(p,k,threshold,mode):
    a=panels[p]
    col=colors[k]
    width,height=682.9,537.4
    x0,y0=origins[p]
    xmin,xmax,ymax=limits[p]
    Y,X=np.mgrid[:a.shape[0],:a.shape[1]]
    xt=xmin+(X[0]-x0)*(xmax-xmin)/width
    high=a[:,:,col].min(axis=2)
    low=a[:,:,~col].max(axis=2)
    alpha=high-low
    mask=(alpha>threshold)&(high>245)&~((X>565)&(Y<120))
    if k==1:mask &= X<[270,300,320,350][p]
    if k==4:mask &= X>360
    if k==3:mask &= X>260
    xp=np.where(mask.sum(axis=0)>0)[0]
    yy=[]
    for j in xp:
        centers=Y[mask[:,j],j]
        v=np.average(centers,weights=alpha[mask[:,j],j]) if mode=='weighted' else np.median(centers)
        yy.append(max(0,(y0-v)*ymax/height))
    # 对折线作梯形积分，细化网格只为求分位数，不能提高图的有效精度。
    x=np.linspace(xmin,xmax,50001)
    y=np.interp(x,xt[xp],yy,left=0,right=0)
    cs=np.r_[0,np.cumsum((y[:-1]+y[1:])*.5*np.diff(x))]
    return np.interp(np.arange(1,100)/100,cs/cs[-1],x)

def densities():
    records=[]
    for th in [5,10,30,60,120]:
        for mode in ['weighted','median']:
            Q=np.array([curve(p,j,th,mode) for p in range(4) for j in range(5)])
            for lo,step in [(5,5),(1,1),(10,10)]:
                levels=np.arange(lo,101-lo,step)
                q=Q[:,levels-1]
                # 标准化分位数向量之间的均方根距离等于 sqrt(2-2r)
                norm=(q-q.mean(axis=1,keepdims=True))/q.std(axis=1,keepdims=True)
                rows=[]
                for i,j in combinations(range(20),2):
                    dist=np.sqrt(np.mean((norm[i]-norm[j])**2))
                    rows.append([dist,SERIES[i],SERIES[j],*fit(q[i],q[j])])
                rows.sort()
                n=next(m for m,row in enumerate(rows) if row[1:3]==['a_none','d_SHA-1'])
                best=rows[n]
                records.append([th,mode,lo,step,len(levels),n+1,*best,rows[1 if n==0 else 0][0]])
                if (th,mode,lo,step)==(30,'weighted',5,5):
                    print('分位数对照，前三',rows[:3])
                    print('全部 190 个相关系数中位数',np.median([r[3] for r in rows]))
                    write('shape190.csv','标准化距离 第一组 第二组 相关 斜率 截距_ms 残差均方根_ms 最大残差_ms',rows)
                    write('shape19.csv','分位点百分数 '+' '.join(SERIES),np.column_stack([levels,q.T]))
                    scale,offset=best[4:6]
    write('shape_sensitivity.csv','颜色阈值 中心方法 最低百分位 步长 百分位数 名次 标准化距离 第一组 第二组 相关 斜率 截距_ms 残差均方根_ms 最大残差_ms 最佳其他距离',records)
    print('名次',np.unique([r[5] for r in records],return_counts=True),'斜率范围',np.min([r[10] for r in records]),np.max([r[10] for r in records]))
    return scale,offset

def axis(im,off):
    def center(profile,approx):
        n=np.arange(approx-2,approx+3)
        return np.average(n,weights=255.-profile[n])
    xx=np.mean(im[330:340,:,0],axis=0)
    yy=im[:,445,0]
    return center(xx,off),center(xx,off+683),center(yy,17),center(yy,554)

def upper(a,d,slope,intercept):
    # 投影聚类，另作合并窄缝、舍弃单像素、越过图例水平范围等检查。
    trials=[]
    for threshold in (50,10,120,200):
        for gap in (1,2,3):
            cols=np.flatnonzero((a[370:440]>threshold).any(axis=0))
            spans=np.split(cols,np.flatnonzero(np.diff(cols)>gap)+1)
            for restrict in ['all','multiple','right']:
                rows=[]
                for s in spans:
                    y,x=np.where(a[370:440,s]>threshold)
                    if restrict=='multiple' and len(y)<2:continue
                    if restrict=='right' and s[0]<180:continue
                    q=370+int(y.min())
                    pos=.5*(s[0]+s[-1])
                    zcols=np.where(abs(np.arange(d.shape[1])-pos)<=1)[0]
                    v=330+int(np.where(d[330:391,zcols]>threshold)[0].min())
                    rows.append([pos,s[0],s[-1],len(y),q,v,slope*q+intercept,v-(slope*q+intercept)])
                u,v=np.array(rows)[:,4:6].T
                trials.append([threshold,gap,restrict,len(rows),*fit(u,v)])
                if (threshold,gap,restrict)==(50,1,'all'):
                    peaks=np.array(rows)[:,0]
                    write('visible24.csv','相对横坐标 起列 末列 红色像素数 A上沿 D上沿 图7映射D行 差值',rows)
                    print('24簇，单像素簇',sum(row[3]==1 for row in rows),'原拟合',fit(u,v))
                    print('按图7预测，偏差均值、最大绝对偏差',np.mean(np.array(rows)[:,-1]),np.max(abs(np.array(rows)[:,-1])))
    write('visible_sensitivity.csv','颜色阈值 间距上限 取样条件 簇数 相关 斜率 截距_px 残差均方根_px 最大残差_px',trials)
    # 不先合并横向像素列。改按八邻域连接，以质心横坐标最接近的单列读另一图。
    tests=[]
    for threshold in (50,127,200):
        yy,xx=np.where(a[370:440]>threshold)
        pixels=set(zip(yy+370,xx))
        rows=[]
        while pixels:
            pts=[pixels.pop()]
            for y,x in pts:
                for dy in [-1,0,1]:
                    for dx in [-1,0,1]:
                        k=y+dy,x+dx
                        if k in pixels:
                            pixels.remove(k)
                            pts.append(k)
            y,x=np.asarray(pts).T
            cx,cy=[np.average(coord,weights=a[y,x]) for coord in (x,y)]
            dtop=330+np.flatnonzero(d[330:391,round(cx)]>50)[0]
            rows.append([cx,cy,len(pts),dtop])
        rows.sort()
        tests.append([threshold,len(rows),*fit(np.array(rows)[:,1],np.array(rows)[:,3])])
        if threshold==127:write('visible_centers.csv','横质心 纵质心 像素数 D同列上沿',rows)
    print('连通域质心法',tests)
    write('centroid_sensitivity.csv','颜色阈值 连通域数 相关 斜率 截距_px 残差均方根_px 最大残差_px',tests)

    return peaks

def lower(a,d,slope,intercept,peaks):
    # 下沿用全部可见色强。按列对更低所有行求最大色差，再累加计入边缘像素的覆盖比例。
    def boundary(im,lo,hi):
        w=np.maximum(im[lo:hi,8:-8]/255,0)
        assert np.all(w.max(axis=0)>0)
        return lo-.5+np.maximum.accumulate(w[::-1],axis=0).sum(axis=0)
    u,v=boundary(a,486,512),boundary(d,370,390)
    pred=u*slope+intercept
    excludes=[]
    for width in [2,3,4,5]:
        keep=np.all(abs(np.arange(len(u))[:,None]+8-peaks[None,:])>width,axis=1)
        excludes.append([width,int(keep.sum()),np.corrcoef(u[keep],v[keep])[0,1]])
    write('edge_excluded.csv','排除半径_px 剩余列数 下沿相关',excludes)
    print('排除上沿峰附近各列',excludes)
    write('edge667.csv','相对横坐标 A下沿 D下沿 图7映射D行 差值',zip(np.arange(len(u))+8,u,v,pred,v-pred))
    print('下沿拟合',fit(u,v),'按图7预测，均差、标准差、最大绝对偏差',np.mean(v-pred),np.std(v-pred),np.max(abs(v-pred)))
    rows=[]
    for start,stop in [(8,675),(182,675)]:
        x=u[start-8:stop-8]
        y=v[start-8:stop-8]
        rs=[]
        for shift in range(-(len(x)//2),(len(x)+1)//2):
            y1=np.roll(y,shift)
            r=np.corrcoef(x,y1)[0,1]
            rd=np.corrcoef(np.diff(x),np.diff(y1))[0,1]
            rows.append([start,stop-1,shift,r,rd])
            if abs(shift)>5:rs.append([r,rd])
        print('下沿',start,stop-1,'相关、差分相关',np.corrcoef(x,y)[0,1],np.corrcoef(np.diff(x),np.diff(y))[0,1],'平移超过5列后最大',np.max(rs,axis=0))
    print('八段下沿相关',np.round([np.corrcoef(x,y)[0,1] for x,y in zip(np.array_split(u,8),np.array_split(v,8))],4))
    write('edge_shifts.csv','起列 末列 循环平移列数 相关 一阶差分相关',rows)

def main():
    scale,offset=densities()
    print('图7推算表1',scale*1.052+offset,'表1',4.753)
    A,D=SCATTER[0],SCATTER[3]
    x0,x1,top,bottom=axis(A,55)
    xx0,xx1,tt,bb=axis(D,49)
    print('A,D坐标轴',x0,x1,top,bottom,xx0,xx1,tt,bb)
    assert np.allclose([x0-x1,top,bottom],[xx0-xx1,tt,bb])
    slope=scale*4/14
    intercept=(1-slope)*bottom-(bottom-top)*(offset+scale*.5)/14
    print('图7分位数拟合换为图6像素示值',slope,intercept)
    R,G,B=A.transpose(2,0,1)[:,:,55:738]
    r,g,b=D.transpose(2,0,1)[:,:,49:732]
    a=R-np.maximum(G,B)
    d=g-np.maximum(r,b)
    peaks=upper(a,d,slope,intercept)
    lower(a,d,slope,intercept,peaks)
if __name__=='__main__':
    main()
