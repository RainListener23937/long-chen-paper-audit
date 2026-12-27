"""可选线身小数对照。只取前六档的左窗，沿用线身加权中心与末段分色两束的读法。"""
import sys,json,itertools
import numpy as np
from pathlib import Path
from masks import image
from readsplit import save
from minimax import kernel,matrices
from fractions import Fraction as F

def groups(rows):
    return np.split(rows,np.flatnonzero(np.diff(rows)>1)+1)

def collect(n,xs,gx,grid,d,c,level,margin,hue):
    # 坐标换回原页行列编号。前五档的蓝色、红色线身单独估计。
    sample=[]
    top,bottom=round(grid[-1]-51),round(grid[0])
    for x in range(int(xs[0])+1,int(xs[4])+1):
        if np.min(abs(x-xs))<margin or np.min(abs(x-gx))<3:continue
        j=np.searchsorted(xs,x)-1
        col=x-464
        rr=np.flatnonzero(d[top-608:bottom-608,col]>=level)+top
        for r in groups(rr):
            if not 1<=len(r)<=6 or (x<660 and r[0]<grid[-1]+10):continue
            w=d[r-608,col]-5
            if max(w)<35 or sum(w)<65:continue
            y=w@r/sum(w)
            if np.min(abs(y-grid))<4:continue
            h=w@c[r-608,col]/sum(w)
            if abs(h)>=hue:sample.append((1 if h>0 else 2,j,x,y))
    points=[]
    raw=np.array(sample)
    for color,j in itertools.product((1,2),range(4)):
        z=raw[(raw[:,0]==color)&(raw[:,1]==j)]
        if len(z)<6:continue
        x,y=z[:,2:].T
        dx=x[:,None]-x;dy=y[:,None]-y
        ok=dx>3
        if not ok.any():continue
        a=np.median(dy[ok]/dx[ok])
        b=np.median(y-a*x)
        keep=abs(y-a*x-b)<.4
        if keep.sum()>=6:points.extend(z[keep])
    return np.array(points)

def last(d,c,level,hue):
    rows=[]
    for x in range(800,818):
        h=x-464
        rr=797+np.flatnonzero(d[797-608:829-608,h]>=level)
        centers=[]
        for r in groups(rr):
            if not len(r):continue
            w=d[r-608,h]-5
            if sum(w)>=65 and max(w)>=35:
                centers.append((w@r/sum(w),w@c[r-608,h]/sum(w)))
        if len(centers)==2 and centers[0][1]<-hue and centers[1][1]>hue:
            rows.append([x,centers[1][0],centers[0][0]])
    assert len(rows)>=2
    return np.array(rows)

def centers(pts,xs,lobes):
    rows=[]
    for k in (1,2):
        _,j,x,y=pts[pts[:,0]==k].T
        j=j.astype(int)
        H=np.zeros((len(x),len(xs)))
        a=np.arange(len(x))
        H[a,j+1]=(x-xs[j])/(xs[j+1]-xs[j])
        H[a,j]=1-H[a,j+1]
        keep=np.ones(len(x),bool)
        for _ in range(5):
            z=np.linalg.lstsq(H[keep],y[keep],rcond=None)[0]
            keep=abs(H@z-y)<.4
        z[H[keep].sum(0)==0]=np.nan
        rows.append(z)
    mat=np.array(rows)
    frac=(lobes[:,0]-xs[4])/(xs[5]-xs[4])
    v=mat[:,4]
    mat[:,5]=np.median(v+(lobes[:,1:]-v)/frac[:,None],axis=0)
    assert np.isfinite(mat[0,2:]).all()and np.isfinite(mat[1]).all()
    return mat

def run(pdf,selected,axis,out):
    s=json.loads(selected.read_text())
    n=s['n']+json.loads(axis.read_text())['n']
    # 限于左部 464 至 831 列。实际取样最右列 817。
    rgb=np.asarray(image(pdf).crop((464,608,832,992)),dtype=int)
    r,g,b=rgb.transpose(2,0,1)
    d=(255000-299*r-587*g-114*b)/1000;c=r-b
    xs=s['bx']+s['sx']*np.asarray(n[:6]);gx=s['bx']+s['sx']*np.arange(7)*20
    scale,zero=s['cal'][0]
    grid=zero+scale*np.arange(7)*50
    M0=matrices(n[:6],2)
    w=np.asarray(kernel(M0))
    M=np.asarray(matrices(n,2))
    coefs={k:np.array([float(F(t))for t in a])for k,a in s['abc'].items()}
    rows=[]
    for level,margin,hue in itertools.product((12,15,20),(7,8,9),(3,5)):
        pts=collect(n,xs,gx,grid,d,c,level,margin,hue)
        lobes=last(d,c,level,hue)
        observed=centers(pts,xs,lobes)
        for j,(sy,by)in enumerate(s['cal'],-1):
            red,blue=(observed-by)/sy
            assert list(map(round,red[2:]))==s['V']['F'][2:] and list(map(round,blue))==s['V']['L']
            S=red[2:]+2*blue[:4]
            rhs=S-np.sign(w)*(w@S)/abs(w).sum()
            refit=np.linalg.solve(M[:3],rhs[:3])
            assert abs(M[3]@refit-rhs[3])<1e-9
            for name,coef in [*coefs.items(),('固定配法小数重拟合',refit)]:
                pred=M@coef-2*blue
                rows.append([name,level,margin,hue,j,*red[2:],*blue,*pred])
    save(out/'线身小数.csv','公式 亮度门限 标记间距 颜色门限 删网格 红50 红70 红110 红130 蓝7 蓝30 蓝50 蓝70 蓝110 蓝130 预报50 预报70 预报110 预报130 预报160 预报190',rows)
    for name in [*coefs,'固定配法小数重拟合']:
        A=np.array([row[5:] for row in rows if row[0]==name])
        assert len(A)==144
        ref=np.rint(M@next(iter(coefs.values()))-2*np.asarray(s['V']['L']))
        F6=A[:,-6:]
        hit=np.rint(F6)==ref
        print(name,'总数',len(A),'逐处不变',hit.sum(0),'后两处同时不变',hit[:,-2:].all(1).sum(),'六处同时不变',hit.all(1).sum())
        print('最小预测',F6.min(0),'最大预测',F6.max(0))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
