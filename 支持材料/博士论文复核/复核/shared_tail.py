"""图 6-3 的整百间距与线条中心。与 centers.py 等脚本同目录。
用法  python3 -B shared_tail.py 论文目录或文献1的PDF [输出目录]
系数排布沿用既有复核。新检验针对离开这组粗读数的偏差。
"""
from pathlib import Path
import sys
import itertools
import numpy as np
from centers import collect,fit,prepare
from first64 import axes
from check_fig64 import table

K=np.array([[1.,10.,18.,32.],[0.,8.,16.,29.]])

def adjustment(v):
    # 先按两条线各自前 3 个点取平均截距，再计算第四个点。
    # 另允许共同步长待定，用前六个数和两条线各自的截距做最小二乘。
    centered=K[:,:3]-K[:,:3].mean(1)[:,None]
    h=(centered*v[:,:3]).sum()/(centered**2).sum()
    def calc(step):
        a=v-K*step
        return a[:,3]-a[:,:3].mean(1)
    return np.r_[calc(100),h,calc(h)]

def marker(cal,c,t):
    sx,bx=cal[:2]
    centers=[]
    for sign in [1,-1]:
        xy=[]
        for n in (100,130,160,190):
            x=round(bx+sx*n)
            region=sign*c[1310:1660,x-7:x+8]
            a,b=np.where(region>=t)
            w=region[a,b]-t+1
            xy.append((x-7+np.average(b,weights=w),1310+np.average(a,weights=w)))
        centers.append(xy)
    xx,yy=np.array(centers).transpose(2,0,1)
    return (yy-cal[3])/cal[2],xx

def run(path,out):
    out.mkdir(exist_ok=True,parents=True)
    n,gray,d,c,cal=prepare(path,89)
    v=fit(collect(89,n,d,c,cal),n,cal)[1:,3:]
    print('不约束纵值的线身拟合',v)
    print('减去各自倍数',v-100*K)
    print('固定步长的末档偏差、前六点拟合的共同步长、拟合步长的末档偏差',adjustment(v))
    for chosen,q in zip((1,0),(0,1)):
        z=v[q]-100*K[q]
        y0=z[:3].mean()+100*K[q,-1]
        y1=y0+adjustment(v)[chosen]
        print('用另一线的末档偏差修正',('FCFS','LCFS')[q],y0,y1,v[q,-1])
    # 两条曲线的提取方法完全相同。列入全部组合，不按末档是否吻合筛选。
    groups=[]
    for level,off,hue in itertools.product((12,15,20),(7,8,9),(3,5)):
        pts=collect(89,n,d,c,cal,level,off,hue)
        for i in range(-1,18):
            z=fit(pts,n,axes(gray,i,89))[1:,3:]
            groups.append(adjustment(z))
    pts=[]
    for t in (70,90,100,110,120,140,160):
        z,x=marker(cal,c,t)
        pts.append(adjustment(z))
        print('只看标记，色差下限',t,'末档偏差',adjustment(z)[:2],'末段横像素跨度',x[:,3]-x[:,2])
    rows=[]
    for label,z in [('线身',groups),('标记',pts)]:
        a=np.array(z)
        b=np.column_stack((a,abs(a[:,0]-a[:,1]),abs(a[:,3]-a[:,4])))
        for name,r in [('最小',b.min(0)),('最大',b.max(0))]:
            print(label,len(z),name,r)
            rows.append([label,len(z),name,*[f'{u:.6f}' for u in r]])
    table(out,'图6-3末档偏离整百.csv',['方法','设置数','统计','步长100红线偏差','步长100蓝线偏差',
          '用前三档估计的步长','估计步长红线偏差','估计步长蓝线偏差','固定时偏差绝对差','拟合时偏差绝对差'],rows)

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else Path('.'))
