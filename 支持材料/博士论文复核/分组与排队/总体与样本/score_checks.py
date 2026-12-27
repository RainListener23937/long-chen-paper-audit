"""复核图6-4的早期界、红蓝相对位置及短时到齐条件。无随机数。
在此文件所在目录运行 python3 -B score_checks.py 论文目录 [新读数目录]。
"""
from fractions import Fraction as Q
from pathlib import Path
from io import BytesIO
import csv
import sys
import numpy as np
from PIL import Image
import pypdf

def load(path):
    if path.is_dir():
        path,=path.glob('文献1_*.pdf')
    page=pypdf.PdfReader(path).pages[89]
    obj,=page['/Resources']['/XObject'].get_object().values()
    stream=obj.get_object()
    assert str(stream['/Filter'])=='/DCTDecode'
    im=Image.open(BytesIO(stream.get_data())).convert('RGB')
    assert im.size==(1440,2036)
    arr=np.asarray(im,dtype=int)
    r,g,b=arr.transpose(2,0,1)
    return 1530-2*(r+g+b),255000-299*r-587*g-114*b,r-b

def fit(seq,ticks,seeds,omit):
    pts=[]
    for j,(x,z) in enumerate(zip(ticks,seeds)):
        if j==omit:continue
        pairs=[(k,max(0,int(seq[k])-60))for k in range(1440) if abs(k-z)<=2]
        y=Q(sum(i*w for i,w in pairs),sum(w for _,w in pairs))
        pts.append((x,y))
    n=len(pts)
    sx=sum(x for x,_ in pts)
    sy=sum(y for _,y in pts)
    m=Q(n*sum(x*y for x,y in pts)-sx*sy,n*sum(x*x for x,y in pts)-sx*sx)
    return m,(sy-m*sx)/n

def axes(g):
    hsig=np.median(g[710:976],axis=0)
    vsig=np.median(g[:,665:1004],axis=1)
    xt=range(0,200,20)
    yt=range(0,350,50)
    xx=[477.3+2.668*x for x in xt]
    yy=[985.3-51.12*y/50 for y in yt]
    grid=[]
    for j in range(-1,17):
        ax,bx=fit(hsig,xt,xx,j)
        ay,by=fit(vsig,yt,yy,j-10)
        assert ax>0>ay
        grid.append((ax,bx,ay,by))
    return grid

def bound(axis,n,line1,line2,lower,pad):
    sx,bx,sy,by=axis
    x,y=line1
    u,v=line2
    sign=-1 if lower else 1
    q=bx+n*sx+pad*sign
    assert q<x<u
    # 左延。求分数下界须取较下方的预测行，即近点行号大，远点行号小。
    a,b=(max(y)+Q(1,2),min(v)-Q(1,2)) if lower else (min(y)-Q(1,2),max(v)+Q(1,2))
    assert a>b
    row=a+(x-q)*(a-b)/(u-x)
    return (by+sign*pad-row)/(-sy)

def prove(fig,out):
    g,d,h=load(fig)
    grid=axes(g)
    lines=[['亮度差下限','列','检索首行','检索末行','颜色条件','全部行号']]
    results=[['亮度差下限','线与请求数','常规定标','零点和目标各动0.2像素','逐一删刻度最不利','外取值']]
    for level in (40,15):
        def col(x,lo,hi,hue):
            y=np.arange(lo,hi+1)
            ok=d[y,x]>=level*1000
            if hue:ok&=h[y,x]*hue>0
            z=list(map(int,y[ok]))
            assert z
            lines.append([level,x,lo,hi,{1:'红',-1:'蓝',0:'不限色'}[hue],' '.join(map(str,z))])
            return x,z
        x0,x1=(510,548) if level==40 else (505,546)
        x2=675 if level==40 else 676
        fr=col(x2,857,887,1)
        bl=col(x2,857,887,-1)
        latefr=col(972,754,799,1)
        latebl=col(972,754,799,-1)
        anchors=[
            ('蓝',7,col(x0,965,980,0),col(x1,945,965,-1),False,Q('12.5' if level==40 else '13.2')),
            ('红',30,col(565,945,958,1),col(602 if level==40 else 596,913,940,1),False,Q(30 if level==40 else 31)),
            ('黑',30,col(564,895,915,0),col(604,870,879,0),True,Q(72)),
            ('红',70,fr,col(761 if level==40 else 753,830,867,1),True,Q(108)),
        ]
        for who,k,a,b,lower,cut in anchors:
            values=[bound(ax,k,a,b,lower,0) for ax in grid]
            loose=bound(grid[0],k,a,b,lower,Q(1,5))
            worst=(min if lower else max)(values)
            assert (min(worst,loose)>=cut if lower else max(worst,loose)<=cut)
            r=[level,who+str(k),*[f'{float(z):.7f}' for z in [values[0],loose,worst,cut]]]
            print(*r)
            results.append(r)
        early=min(bl[1])-max(fr[1])-1
        late=min(latefr[1])-max(latebl[1])-1
        assert (early,late)==((10,14)if level==40 else (9,12))
        for sx,bx,sy,by in grid:
            assert 70<(x2-bx)/sx<75
            assert 160<(972-bx)/sx<190
            assert 0<-sy<Q('1.023')
        print('列',x2,'红线较高至少',early,'行。列 972 蓝线较高至少',late,'行。')
        # 共同刻度、平均分数曲线。若 Y_L(7)<=A，Y_Q(30)>=B，则 m<=floor(30A/B)
        A,F,B,H=[z[-1] for z in anchors]
        assert 30*A//B==5
        for m in range(1,6):
            jump=Q(early)/Q('1.023')*m/((75-m)*A)
            print('机器数',m,'平均跳跃幅度的下界',f'{float(jump):.8f}')
            if level==40:assert jump>Q('0.0105')
        delay=6 if level==40 else 5
        extra(delay,A,F,H)
    extra(8,Q('11.5'),Q('28.5'),Q('109.5'))
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('分数笔画',lines),('分数界',results)]:
        with open(out/(name+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
            csv.writer(f).writerows(rows)

def extra(k,A,F,H):
    b=Q(63-7*k,23)
    a=k+1-b
    assert a>=0 and b>=0 and 7*a+30*b==70
    for m in range(1,6):
        assert m<=7<30<=70-k*m
    limit=a*A+b*F
    print('若到齐跨度不超过',k,'个最短耗时，红70至多',limit,float(limit),'实际下界',float(H))
    assert limit<H

if __name__=='__main__':
    prove(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).resolve().parent/'读数')
