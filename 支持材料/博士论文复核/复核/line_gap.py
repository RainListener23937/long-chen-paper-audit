"""图 6-3 末四档红蓝两线间距。python3 -B line_gap.py 论文目录 输出目录。
间距形状由原图观察提出。仅用第一段估计间距大小，逐列检查目标颜色与亮度。
"""
from itertools import product
from pathlib import Path
import sys
import numpy as np
from pypdf import PdfReader
from curve_columns import read, write
from check_fig63 import axes

def trace(d,c,cols,direction,radius=2,base=8):
    area=np.arange(1310,1660)
    peak=area[np.argmax(direction*c[area][:,cols]*d[area][:,cols],axis=0)]
    rows=peak+np.arange(-radius,radius+1)[:,None]
    weights=np.maximum(0,d[rows,cols]-base)
    if not (weights.sum(axis=0)>0).all():raise ValueError('未找到线身')
    return np.sum(rows*weights,axis=0)/weights.sum(axis=0)

def allowed(d,c,X,red,blue,cut=40):
    """每列双向都通过的垂直移量区间，半像素边界都纳入。"""
    y=np.arange(1310,1660)
    for x,a,b in zip(X,red,blue):
        hit=d[y,x]>=cut
        R=y[hit&(c[y,x]>0)]; L=y[hit&(c[y,x]<0)]
        iv=[]
        for r,l in product(R,L):
            lo=max(0,b-r-.5,l-a-.5)
            hi=min(b-r+.5,l-a+.5)
            if lo<=hi:iv.append((lo,hi))
        if not iv:raise ValueError(f'第 {x} 列未通过')
        upper=sorted(iv)[0][1]
        for l,h in sorted(iv):
            if l>upper+1e-10:raise ValueError(f'第 {x} 列有多个可行区间')
            upper=max(h,upper)
        yield int(x),min(i[0] for i in iv),upper

def linear_bound(intervals):
    """向上平移直线，直到碰到某个上端点，原来的命中仍保留。
    固定该点，其他区间成为斜率区间。为免舍入漏解，计算时外扩 1e-8。
    """
    X,l,h=intervals.T
    def overlap(low,high):
        a=np.sort(low-1e-8); b=np.sort(high+1e-8)
        return int(np.max(np.arange(1,len(a)+1)-np.searchsorted(b,a,side='left')))
    best=0
    for i in range(len(X)):
        mask=X!=X[i]
        dx=X[mask]-X[i]
        u,v=(l[mask]-h[i])/dx,(h[mask]-h[i])/dx
        best=max(best,1+overlap(np.minimum(u,v),np.maximum(u,v)))
    return overlap(l,h),best

def scores(d,c,x,red,blue,shift,cut=40):
    a=np.rint(blue-shift).astype(int)
    b=np.rint(red+shift).astype(int)
    if min(a.min(),b.min())<0 or max(a.max(),b.max())>=len(d):
        raise ValueError('目标行超出图像')
    return (d[a,x]>=cut)&(c[a,x]>0),(d[b,x]>=cut)&(c[b,x]<0)


def main(src,out):
    out.mkdir(exist_ok=True,parents=True)
    pdf,=src.glob('文献1_*.pdf')
    dark,c,g=read(PdfReader(pdf),89)
    d=dark/1000
    k,sy,_=axes(g)
    x=np.arange(int(np.ceil(k[0])),int(np.ceil(k[-1])))
    sx,bx=np.polyfit([100,130,160,190],k,1)
    t=(x-k[0])/(k[1]-k[0]); segment=np.floor(t).astype(int)
    clean=((np.min(abs(x[:,None]-k),axis=1)>7)&
           (np.min(abs(x[:,None]-bx-sx*np.arange(0,201,20)),axis=1)>3))
    fit=clean&(segment==0); test=clean&(segment>0)
    assert [int(sum(clean&(segment==s))) for s in range(3)]==[60]*3
    red=trace(d,c,x,1);blue=trace(d,c,x,-1)
    h=float(np.median((blue-red)[fit]/(1+t[fit])))
    shift=h*np.interp(x,k,[1,2,2,3])
    br,rb=scores(d,c,x,red,blue,shift)
    assert (br&rb)[clean].all()
    data=[]
    for j,col in enumerate(x):
        data.append([col,segment[j]+1,int(clean[j]),f'{red[j]:.7f}',f'{blue[j]:.7f}',
                     f'{blue[j]-red[j]:.7f}',f'{shift[j]:.7f}',int(br[j]),int(rb[j])])
    write(out,'两条执行时间曲线的间距.csv',
          ['列','段','保留','红线中心行','蓝线中心行','实测行差','按首段估计的行差','蓝查红','红查蓝'],data)
    print('首段间距单位',h,'折合纵轴',-h/sy,'后两段不排除标记',br[segment>0].sum(),rb[segment>0].sum())
    full=np.array(list(allowed(d,c,x[clean],red[clean],blue[clean])))
    pairs=full[segment[clean]>0]
    bounds=[linear_bound(v) for v in [full,pairs]]
    print('常量、直线的双向命中上界，全部及后两段',bounds)
    assert bounds==[(70,133),(67,92)]
    # 若要超过60列，后两段各须命中至少一列。段末整数系数 k 对位移
    # 的贡献为 k*h*段内进度，其余贡献非负，据此可界定枚举范围。
    limits=[]
    for s in (1,2):
        sub=segment[test]==s
        limits.append(int(np.floor(np.max(pairs[sub,2]/(h*(t[test][sub]-s)))+1e-8)))
    tests=[]
    for u,v in product(range(limits[0]+1),range(limits[1]+1)):
        br,rb=scores(d,c,x,red,blue,h*np.interp(x,k,[1,2,u,v]))
        tests.append([u,v,int(br[test].sum()),int(rb[test].sum()),int((br&rb)[test].sum())])
    tests.sort(key=lambda z:-z[-1])
    print('后两系数上限、最优与次优',limits,tests[:2])
    assert tests[0]==[2,3,120,120,120] and tests[1][-1]==74
    write(out,'红蓝间距整数倍数比较.csv',['160项倍数','190项倍数','蓝查红','红查蓝','双向通过列数'],tests)

    changes=[]
    for radius,base,cut in product([1,2,3],[0,8,15],[30,40,45,50]):
        a=trace(d,c,x,1,radius,base);b=trace(d,c,x,-1,radius,base)
        unit=np.median((b-a)[fit]/(1+t[fit]))
        br,rb=scores(d,c,x,a,b,unit*np.interp(x,k,[1,2,2,3]),cut)
        changes.append([radius,base,cut,f'{unit:.8f}',int(br[test].sum()),int(rb[test].sum()),
                        int((br&rb)[test].sum()),int(br[segment>0].sum()),int(rb[segment>0].sum())])
    write(out,'红蓝间距敏感性.csv',['峰值上下各取行数','亮度差扣除量','亮度差门限','单位间距像素',
          '保留列蓝查红','保留列红查蓝','保留列双向','所有列蓝查红','所有列红查蓝'],changes)

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))

