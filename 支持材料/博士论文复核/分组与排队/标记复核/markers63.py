"""图 6-3 末四档。核对同类标记的垂直位移，及通过原有线身门限的构造。
python3 -B markers63.py 论文目录或文献1原件 输出目录
依赖 NumPy、Pillow、pypdf。直接解码 PDF 嵌入的原始 JPEG。
"""
from io import BytesIO
from itertools import product
from pathlib import Path
import csv
import sys

import numpy as np
from PIL import Image
from pypdf import PdfReader

N = np.array([100,130,160,190])
K = np.array([[-1,2.25,7,13.25],[1,10,18,32],[0,8,16,29.]])
C = np.array([0,0,1,1,2])
SIDE = np.array([-1,1,-1,1,1])
NAMES = ('黑方上沿','黑方下沿','红圆上沿','红圆下沿','蓝三角底边')
# 取近似边所在行前后各几行。0 表示有明显覆盖，跳过。
ROW = np.array([[1644,1615,1572,1516],[1653,1623,1580,1523],[1626,1545,1473,1348],
                [0,1554,1481,1357],[1642,1570,1498,1383]])
# 背景取同列露出的网格。130、190 处没有竖网格。
BACK = np.array([[1623,0,1569,0],[1657,0,1583,0],[1623,0,1470,0],
                 [0,0,1484,0],[1623,0,1502,0]])

def write(out,name,head,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)

def read(path):
    if path.is_dir():
        path, = path.glob('文献1_*.pdf')
    page = PdfReader(path).pages[88]
    obj, = page['/Resources']['/XObject'].get_object().values()
    jpg = obj.get_object().get_data()
    im = Image.open(BytesIO(jpg))
    assert im.size==(1440,2036) and im.format=='JPEG'
    rgb = np.asarray(im,dtype=np.int32)
    native = Image.open(BytesIO(jpg))
    native.draft('YCbCr',native.size)
    assert native.mode=='YCbCr'
    Y = 255-np.asarray(native,dtype=np.int32)[:,:,0]
    r,g,b = rgb.transpose(2,0,1)
    return 255-rgb.mean(axis=2),Y,(255000-299*r-587*g-114*b)/1000,r-b

def axes(gray,omit=-1):
    def fit(sig,t,prior,i):
        centers = []
        for a in prior:
            j = np.flatnonzero(abs(np.arange(len(sig))-a)<=2)
            centers.append(np.average(j,weights=(sig[j]-10).clip(0)))
        keep = np.arange(len(t))+i!=omit
        return np.polyfit(t[keep],np.array(centers)[keep],1)
    nx,ny = np.arange(10)*20,np.arange(8)*500
    sx,bx = fit(np.median(gray[1410:1692],0),nx,477.8+2.668*nx,0)
    sy,by = fit(np.median(gray[:,665:1004],1),ny,1697.8-.0898*ny,10)
    return bx+sx*N,by,-sy

def measure(Y,x,grid,h=1,dx=0,frac=.5,vert=True,hor=True,detail=False):
    z = np.full((5,4),np.nan)
    lines = []
    for k,i in zip(*np.nonzero(ROW)):
        ink = (255,179,226)[C[k]]
        s = SIDE[k]
        col = round(x[i])+dx
        p = Y[:,col-h:col+h+1].mean(1)
        u = ROW[k,i]
        rr = u+np.arange(-2,4)
        b = p[BACK[k,i]] if vert and BACK[k,i] else 0.
        bg = np.full(6,b,dtype=float)
        if hor:
            # 当边恰逢横网格时，另以同一行的网格深度估计。关键四个下沿不需要这一步。
            bg += (grid[rr]>8)*grid[rr]*(1-b/255)
        q = (p[rr]-bg)/(ink-bg)
        ok = np.flatnonzero((s*(q[:-1]-frac)>=0)&(s*(q[1:]-frac)<0))
        assert len(ok)
        j = ok[np.argmin(abs(ok-2))]
        a = rr[j]
        z[k,i] = a + (frac-q[j])/(q[j+1]-q[j])
        if detail:
            lines.append([NAMES[k],N[i],col,a,
                          *Y[a,col-1:col+2],*Y[a+1,col-1:col+2],
                          ink,round(bg[j],5),round(bg[j+1],5),round(float(z[k,i]),8)])
    return z,lines

def contrasts(z,pitch):
    d1 = z[1,1]-z[1,3]  # 黑 130、190
    d2 = z[3,1]-z[3,3]  # 红 130、190
    d3 = z[3,2]-z[3,3]  # 红 160、190
    return [d1,d2,d3,(2*d1-d2)/6,(14*d1-11*d3)/50,(14*pitch*100-d3)/2]

def trace(table,ax,D,hue,threshold=45):
    x,y0,pitch = ax
    xx = np.arange(int(np.ceil(x[0])),int(np.ceil(x[-1])))
    yy = np.rint(y0-pitch*np.array([np.interp(xx,x,s) for s in table])).astype(int)
    d = D[yy,xx]
    c = hue[yy,xx]
    ok = (d>=threshold)&np.array([(abs(c[0])<=5)&(1500<=yy[0])&(yy[0]<=1664),c[1]>0,c[2]<0])
    return ok.sum(1),d.min(1)

def legend(Y):
    result = []
    for k in range(5):
        ink = (255,179,226)[C[k]]
        y = (1333,1357,1380)[C[k]]
        s = SIDE[k]
        rr = y+np.arange(-3,4)
        cols = np.r_[498:509,527:539]
        w = (Y[np.ix_(rr,cols)].mean(1)-4).clip(0)
        center = np.average(rr,weights=w)
        p = Y[:,517:520].mean(1)
        rows = y+s*(4 if k<4 else 3)+np.arange(-2,3)
        q = p[rows]-ink/2
        a, = np.flatnonzero((s*q[:-1]>=0)&(s*q[1:]<0))
        z = rows[a]+q[a]/(q[a]-q[a+1])
        result.append(s*(z-center))
    return np.array(result)

def candidates(z,ax,D,hue,leg,out):
    # 只给存在性见证，不从 D 反推个位。选用同一组黑、红、蓝偏移。
    radius = np.array([3.95,4.4,3.25])
    print('标记固定偏移',radius,'图例所测',leg.round(6),'最大差',round(max(abs(leg-radius[C])),6))
    assert np.max(abs(leg-radius[C]))<.35
    rows = []
    for h,L in [(99,[657,1457,2259,3547]),(100,[657,1457,2257,3547]),(101,[656,1455,2255,3542])]:
        tab = np.array([[550,878,1359,1986],L+h*np.array([1,2,2,3]),L])
        y = ax[1]-ax[2]*tab
        diff = z-y[C]-(SIDE*radius[C])[:,None]
        err = np.nanmax(abs(diff),axis=1)
        ok,lo = trace(tab,ax,D,hue)
        assert min(ok)==240 and max(err)<.35
        print('间距单位',h,'各线通过',ok,'最小 D',lo,'五组标记最大误差',err.round(6))
        for c,name in enumerate(['黑','红','蓝']):
            rows.append([h,name,*tab[c],ok[c],lo[c],radius[c],round(max(err[C==c]),8)])
    write(out,'图6-3间距反例.csv',['间距单位','线','100','130','160','190','D至少45通过','最低D','固定偏移','边缘最大误差'],rows)
    hits,low = trace(654+100*K,ax,D,hue,40)
    print('对照，原有三线共同刻度构造 D 至少 40',hits,'最低 D',low)
    assert min(hits)==240

def run(path,out):
    out.mkdir(parents=True,exist_ok=True)
    gray,Y,D,hue = read(path)
    ax = axes(gray)
    x,y0,pitch = ax
    print('中心列、零点、每单位像素数',x,y0,pitch)
    grid = np.median(Y[:,665:1004],1)
    z,rows = measure(Y,x,grid,detail=True)
    write(out,'图6-3标记原行.csv',['标记','请求数','中心列','首行','首行左','首行中','首行右',
             '次行左','次行中','次行右','内部','首行背景','次行背景','半高位置'],rows)
    print('五种边缘行号',z.round(8))
    print('黑130至190、红130至190、红160至190，下界一、二、三',np.round(contrasts(z,pitch),8))
    assert np.all(np.floor([z[1,1],z[1,3],z[3,1],z[3,2],z[3,3]])==[1623,1523,1553,1481,1357])
    cols = ['黑130到190','红130到190','红160到190','同比例下界','异跨度下界','红整百下界']
    records = []
    for vert in [True,False]:
        vals = []
        for h,dx,frac in product(range(3),[-1,0,1],[.4,.5,.6]):
            v = measure(Y,x,grid,h,dx,frac,vert)[0]
            s = contrasts(v,pitch)
            assert np.allclose(contrasts(measure(Y,x,grid,h,dx,frac,vert,False)[0],pitch),s)
            vals.append(s)
            records.append([int(vert),2*h+1,dx,frac,*s])
        print('扣竖网格',vert,'最低',np.min(vals,0).round(7),'最高',np.max(vals,0).round(7))
    write(out,'图6-3标记灵敏度.csv',['扣竖网格','宽度','横移','明暗阈值比例',*cols],records)
    pitches = [axes(gray,i)[2] for i in range(-1,18)]
    print('删去任一根网格的刻度范围',min(pitches),max(pitches))
    candidates(z,ax,D,hue,legend(Y),out)

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
