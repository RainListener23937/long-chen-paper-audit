"""图 6-4 的少量像素证据及图 6-3 首档对照。坐标从左上角零基计。
用法  python3 -B first64.py 论文目录或文献1的PDF [输出目录]
依赖 NumPy、Pillow、pypdf。图形相容性检验，不把构造值当作原始记录。
"""
import csv
from pathlib import Path
import sys
import numpy as np
import pypdf
from io import BytesIO
from PIL import Image

def read(path,page=90):
    if path.is_dir():
        files=list(path.glob('文献1_*.pdf'))
        if len(files)!=1:
            raise ValueError('请选择唯一的文献1原件')
        path=files[0]
    pg=pypdf.PdfReader(path).pages[page-1]
    obj=next(iter(pg['/Resources']['/XObject'].get_object().values())).get_object()
    im=Image.open(BytesIO(obj.get_data())).convert('RGB')
    if im.size!=(1440,2036):
        raise ValueError('原图尺寸不符')
    rgb=np.asarray(im,dtype=np.int32)
    r,g,b=rgb.transpose(2,0,1)
    return 255-rgb.mean(axis=2),(255000-299*r-587*g-114*b)/1000,r-b

def axes(gray,omit=-1,page=90):
    # 与既有 check190.py 同法，omit 为删去的刻度号，横向 0..9、纵向由 10 起。
    def line(sig,ticks,seed,start):
        z=[]
        for v in seed:
            u=np.flatnonzero(abs(np.arange(len(sig))-v)<=2)
            z.append(np.average(u,weights=(sig[u]-10).clip(0)))
        use=np.arange(len(z))+start!=omit
        return (*np.polyfit(ticks[use],np.array(z)[use],1),np.array(z))
    if page==90:
        top,bottom,x0,y0,step,unit,num=710,976,477.3,985.3,51.12,50,7
    else:
        top,bottom,x0,y0,step,unit,num=1410,1692,477.8,1697.8,44.9,500,8
    u,v=np.arange(10)*20,np.arange(num)*unit
    sx,bx,gx=line(np.median(gray[top:bottom],axis=0),u,x0+2.668*u,0)
    sy,by,_=line(np.median(gray[:,665:1004],axis=1),v,y0-step*v/unit,10)
    return sx,bx,sy,by,gx

def markers(d,ax,threshold=150):
    # 排除图例、坐标轴，在图内按列找连续四行深色像素。
    dark=d[626:981,485:1005]>=threshold
    dark[:60,:180]=False
    ok=dark[:-3]&dark[1:-2]&dark[2:-1]&dark[3:]
    x=485+np.flatnonzero(ok.any(axis=0))
    blocks=np.split(x,np.flatnonzero(np.diff(x)>1)+1)
    center=np.array([(p[0]+p[-1])/2 for p in blocks if len(p)>=4])
    sx,bx=ax[:2]
    return np.rint((center-bx)/sx).astype(int),center

def rows(d,c,t,x,ylo,yhi,hue=0):
    y=np.arange(ylo,yhi+1)
    ok=d[y,x]>=t
    if hue:
        ok &= hue*c[y,x]>0
    return y[ok].tolist()

def inputs(d,c,t):
    # 第一段近首项处红蓝叠在一起，取整个下方笔画。第548列蓝线已与红线分开。
    u=507 if t>=50 else 510
    v,w=(565,602) if t==40 else (567,605)
    pairs=[(u,rows(d,c,t,u,965,980)),(548,rows(d,c,t,548,945,965,-1)),
           (v,rows(d,c,t,v,890,925)),(w,rows(d,c,t,w,860,880))]
    return pairs

def extrap(k,a,b,maxrow):
    # 两个样点均位于目标点右侧。欲令左端行号最大，近点取最大行，远点取最小行。
    x,y=a
    u,v=b
    assert k<x<u
    r,s=(max(y)+.5,min(v)-.5) if maxrow else (min(y)-.5,max(v)+.5)
    return r+(x-k)*(r-s)/(u-x)

def bound(ax,pairs,perturb=0):
    sx,bx,sy,by,_=ax
    # 极端扰动分别取 x7 偏大、x30 偏小、纵轴零点行号偏大。比值中纵轴斜率相消。
    l=extrap(bx+7*sx+perturb,*pairs[:2],False)
    q=extrap(bx+30*sx-perturb,*pairs[2:],True)
    y0=by+perturb
    return (l-y0)/sy,(q-y0)/sy,30*(y0-l)/(y0-q)

def main(path,out):
    gray,d,c=read(path)
    grid=[axes(gray,i) for i in range(-1,17)]
    sx,bx,sy,by,_=grid[0]
    n,center=markers(d,grid[0])
    print('横轴标记中点及请求数',center,n)
    print('x7、x30、纵轴零点与斜率',bx+7*sx,bx+30*sx,by,sy)
    data=[]
    for t in (40,45,50):
        pairs=inputs(d,c,t)
        l,q,m=bound(grid[0],pairs)
        worst=max(bound(g,pairs)[2] for g in grid[1:])
        vals=[l,q,m,worst,bound(grid[0],pairs,.1)[2],bound(grid[0],pairs,.2)[2]]
        row=[t,*[f'{x}列 '+','.join(map(str,y)) for x,y in pairs],*[f'{a:.8f}' for a in vals]]
        data.append(row)
        print(*row)
    # 首档能否读成同一点。黑线用 505 与 548 两列，蓝线用 510 与 548 两列。
    for t in (35,40,45,50):
        black=[(505,rows(d,c,t,505,950,965)),(548,rows(d,c,t,548,910,930))]
        blue=[(510,rows(d,c,t,510,965,980)),(548,rows(d,c,t,548,945,965,-1))]
        yq=extrap(bx+7*sx,*black,True)
        yl=extrap(bx+7*sx,*blue,False)
        print('首档',t,black,blue,'黑线上界行号、蓝线下界行号',round(yq,6),round(yl,6))
    # 检查同一首值的示例。仅检验每段直线能否落在现有墨迹上，不校验绘图顺序。
    report(90,d,grid[0],n,[[12.3,74.7,115,154,235,264,305,330],
                            [12.3,28,58,110,140,167,184,205],[12.3,31.7,65,98,136,173,198,220]])
    gray,dark,_=read(path,89)
    report(89,dark,axes(gray,page=89),np.array([7,30]),[[27,122],[27,110],[27,115]])
    out.mkdir(parents=True,exist_ok=True)
    with (out/'图6-4首档及资源数上界.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['亮度差下限','下方笔画','蓝线','黑线近列','黑线远列','蓝线7项上界','黑线30项下界',
                    '资源数比值上界','逐一删刻度最坏值','独立扰动0.1像素最坏值','独立扰动0.2像素最坏值'])
        w.writerows(data)

def report(page,d,cal,n,V):
    sx,bx,sy,by,_=cal
    X=bx+n*sx
    x=np.arange(int(np.ceil(X[0])),int(np.ceil(X[-1])))
    for v in V:
        y=np.rint(by+sy*np.interp(x,X,v)).astype(int)
        print('同首值相容例',page,v,'覆盖列号',x[0],x[-1],'最小亮度差',d[y,x].min())

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else Path('.'))
