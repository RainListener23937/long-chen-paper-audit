"""从两图独立读线段中心。无纵坐标初猜，不把纵值限制为整数。
用法  python3 -B centers.py 论文目录或文献1的PDF [输出目录]
脚本与 first64.py、check_fig64.py 放在一起。
"""
from pathlib import Path
import itertools
import sys
import numpy as np
from first64 import read,axes,markers
from check_fig64 import table

NAMES=('QoSbased','FCFS','LCFS')

def prepare(path,page):
    gray,d,c=read(path,page)
    cal=axes(gray,page=page)
    if page==90:
        n=markers(d,cal)[0]
    else:
        n=np.array([7,30,70,100,130,160,190])
    return n,gray,d,c,cal

def collect(page,n,d,c,cal,threshold=15,margin=8,hue=3):
    sx,bx,sy,by,gx=cal
    X=bx+sx*n
    grid=by+sy*(np.arange(7)*50 if page==90 else np.arange(8)*500)
    top,bottom=round(grid[-1]-51),round(grid[0])
    records=[]
    for x in range(int(X[0])+1,int(X[-1])+1):
        if min(abs(x-X))<margin or min(abs(x-gx))<3:
            continue
        j=np.searchsorted(X,x)-1
        y=np.flatnonzero(d[top:bottom,x]>=threshold)+top
        for r in np.split(y,np.flatnonzero(np.diff(y)>1)+1):
            if not 1<=len(r)<=6 or (x<660 and r[0]<grid[-1]+10):
                continue
            w=d[r,x]-5
            if max(w)<35 or sum(w)<65:
                continue
            y0=w@r/sum(w)
            if min(abs(y0-grid))<4:
                continue
            color=w@c[r,x]/sum(w)
            k=0 if abs(color)<hue else 1 if color>0 else 2
            records.append((k,j,x,y0))
    # 先按每种颜色的每一段单独估计斜率。色块交叠时剔除偏离本段中线的点。
    points=[]
    raw=np.array(records)
    for k,j in itertools.product(range(3),range(len(X)-1)):
        z=raw[(raw[:,0]==k)&(raw[:,1]==j)]
        if len(z)<6:
            continue
        x,y=z[:,2:].T
        dx=x[:,None]-x
        dy=y[:,None]-y
        sel=dx>3
        if not sel.any():
            continue
        a=np.median(dy[sel]/dx[sel])
        b=np.median(y-a*x)
        valid=abs(y-a*x-b)<.4
        if valid.sum()>=6:
            points.extend(z[valid])
    return np.array(points)

def fit(points,n,cal):
    sx,bx,sy,by=cal[:4]
    X=bx+sx*n
    values=[]
    for k in range(3):
        _,j,x,y=points[points[:,0]==k].T
        j=j.astype(int)
        A=np.zeros((len(x),len(X)))
        ind=np.arange(len(x))
        A[ind,j+1]=(x-X[j])/(X[j+1]-X[j])
        A[ind,j]=1-A[ind,j+1]
        keep=np.ones(len(x),bool)
        for _ in range(5):
            z=np.linalg.lstsq(A[keep],y[keep],rcond=None)[0]
            keep=abs(A@z-y)<.4
        z[A[keep].sum(0)==0]=np.nan
        values.append((z-by)/sy)
    return np.array(values)

def distance(v):
    ab=np.abs(v-np.rint(v))
    return np.sqrt(np.mean(ab**2)),np.max(ab)

def ruler(v,height):
    t=np.arange(175,701)
    val=t[:,None]*(v.ravel()/height)
    err=np.sqrt(np.mean((val-np.rint(val))**2,axis=1))
    order=np.argsort(err)
    return int(t[order[0]]),float(err[order[0]]),int(t[order[1]]),float(err[order[1]])

def run(path,out):
    out.mkdir(parents=True,exist_ok=True)
    data=[]
    for page in (90,89):
        n,gray,d,c,cal=prepare(path,page)
        pts=collect(page,n,d,c,cal)
        v=fit(pts,n,cal)
        # 第一个折点重叠明显。图 6-3 仅取既有复核选定的分离四档作对照。
        start=1 if page==90 else 3
        H=350 if page==90 else 4000
        Z=v[:,start:]
        print('物理页',page,'各段采样数')
        print([[int(np.sum((pts[:,0]==k)&(pts[:,1]==j))) for j in range(len(n)-1)] for k in range(3)])
        print(Z.round(5))
        print('量程等分为 350 格，格内均方根距离与最大距离',distance(Z*350/H))
        print('原 JPEG 整像素行对照',distance(cal[3]+cal[2]*Z))
        print('最优与次优等分数以及各自距离',ruler(Z,H))
        for k,name in enumerate(NAMES):
            t,err,t2,err2=ruler(np.delete(Z,k,axis=0),H)
            print('留出',name,'用另两条线的最优等分数',t,'留出误差',distance(Z[k]*t/H))
            for nn,z in zip(n[start:],Z[k]):
                data.append([page,name,nn,f'{z:.6f}',f'{z*350/H-np.rint(z*350/H):.6f}'])
        if page==90:
            scores=[]
            for level,off,hue in itertools.product((12,15,20),(7,8,9),(3,5)):
                pool=collect(page,n,d,c,cal,level,off,hue)
                for omit in range(-1,17):
                    z=fit(pool,n,axes(gray,omit,page))[:,1:]
                    assert np.all(np.isfinite(z))
                    scores.append([level,off,hue,omit,int(np.sum(np.rint(z)!=np.rint(Z))),*distance(z),ruler(z,H)[0]])
            s=np.array(scores)
            print('灵敏度共',len(s),'组，取整后最大差异项数',int(max(s[:,4])))
            print('均方根距离、最大偏差、最佳等分数的最小最大',s[:,5:].min(0),s[:,5:].max(0))
    table(out,'两图直线中心.csv',['PDF物理页','策略','请求数','实数中心估读','折成350格后距整格的有符号偏差'],data)

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else Path('.'))
