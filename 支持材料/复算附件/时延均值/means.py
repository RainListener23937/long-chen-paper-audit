"""用原时延图和附录 M 的连续参数外界复核三组配对的均值约束。
python3 -B means.py 项目根目录 新读数目录
"""
from fractions import Fraction as F
from pathlib import Path
import csv, sys, re
import numpy as np
from scipy.ndimage import binary_erosion, binary_dilation

ROOT = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
SRC = ROOT / "论文与专利"
D = ROOT / "支持材料" / "复算附件"
sys.path.insert(0, str(D / "程序" / "时延同源"))
from grid import XS, POS, DIAM, SX, SY, BX, BY, counts, source, images, both, CERT
from verify_cm import cm
from verify_be import be

N = 12000
M = int(1e6)
tol = F(1,2000)
rows = []

def save(name,head,records):
    with (OUT / (name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(head.split());w.writerows(records)

def record(key,v):
    print(key, v, float(v))
    rows.append([key,str(v),format(float(v),'.10f')])

def boxes(tag):
    a=np.loadtxt(D/'时延范围'/'读数'/(tag+'_矩形.csv'),skiprows=1,dtype=np.int64,delimiter=',')
    lo,hi=a.min(0),a.max(0)
    vals=tuple(int(w) for w in [lo[0],hi[1],lo[2],hi[3],lo[4],hi[5]])
    assert vals=={'BE':(1263106,1267811,742136,756429,1344,1352),
                 'CM':(1480384,1484900,642542,659711,366,386),
                 'AD':(1050580,1055680,822160,839807,13,24)}[tag]
    return tuple(F(w,M) for w in vals[:4])+vals[4:]

def coords(z,m):
    return sorted((int(XS[j]),int(z.h[i])) for i,j in zip(*np.where(m)))

def unique(z,cut):
    # 允许一切非白色遮挡。高度不额外截断。只使用远离解码区上、下边缘的目标格。
    code=z.code if hasattr(z,'code') else z.colors
    ok=binary_erosion(code!=7,DIAM,border_value=1)&(XS>=0)&(XS<=931)
    sole=z.ink & (counts(ok)==1)
    assert np.min(np.nonzero(z.ink)[0])>=4 and np.max(np.nonzero(z.ink)[0])<len(z.h)-4
    needed=ok & (counts(sole)>0)
    keep=needed&cut
    rr=[]
    for i,j in zip(*np.where(keep)):
        v,w=np.where(sole[i-2:i+3,j-2:j+3]&DIAM)
        rr.append([int(XS[j]),int(z.h[i]),int(XS[j+w[0]-2]),int(z.h[i+v[0]-2])])
    return keep,sorted(rr)

def blue():
    ml,mh,ll,lh,k0,k1=boxes('BE')
    b,e=be(SRC)
    assert POS[-k0-1]==826
    assert min(coords(b,b.ink),key=lambda p:p[1])[1]==12
    # 最低一笔高 12，因此有一条 B 的中心至多为 14 格。
    ink=coords(b,b.ink&(XS>=829))
    save('B末段红格','列 高度',ink)
    n=sum(h>=46 for x,h in ink)
    w=sum(max(h-17,0)for x,h in ink)
    assert (len(ink),n,w)==(6246,3119,184248)
    simp=F(((n+12)//13)*29*5,733)
    full=F(5*w,13*733)
    allow=N*(tb+tol-ml+lh*tol)
    record('BE_表值允许的总差额上限',allow)
    record('BE_仅数高度46以上的B红格_总差额下界',simp)
    record('BE_逐格加权的B红格_总差额下界',full)
    assert simp>allow and full>simp
    record('BE_仅数高度46以上所得B均值下界',ml-lh*tol+simp/N)
    record('BE_逐格加权所得B均值下界',ml-lh*tol+full/N)
    # 不用 B 尾段，仅数 E 强制的低点。任何 B 项的高度格至少为 14。
    _,u=unique(e,e.h[:,None]<=437)
    s=sum(row[1] for row in u)
    assert (len(u),s)==(411,177905)
    save('E低点','中心列 中心高度 独占色格列 独占色格高度',u)
    low=1+F(5*13,733)
    assert mh+ll*(F(14*437,733)-te)<low
    extra=len(u)*(low-mh+ll*te)-ll*F(14*s,733)
    assert extra>allow
    record('BE_仅数E低点_总差额下界',extra)
    record('BE_仅数E低点所得B均值下界',ml-lh*tol+extra/N)
    # 可以同时使用两边的差额，因低格下端不高于最低必有格上端。
    record('BE_两端合并所得B均值下界',ml-lh*tol+(full+extra)/N)

def magenta():
    ml,mh,ll,lh,k0,k1=boxes('CM')
    c,_=cm(SRC)
    assert POS[-k1-1]==901 and POS[-k1]==901 and POS[-1]==931
    f,u=unique(c,XS>=902)
    t=c.ink & (XS>=904) & ~binary_dilation(f,DIAM)
    z=coords(c,t)
    nf=len(u);nt=(len(z)+12)//13
    assert (nf,sum(r[1]for r in u),max(r[1]for r in u))==(50,2571,74)
    assert (len(z),nt,max(r[1]for r in z))==(718,56,62)
    save('C末段必有中心','中心列 中心高度 独占色格列 独占色格高度',u)
    save('C末段未覆盖红格','列 高度',z)
    # 原图 6(c) 第 16--49 行、第 715--736 列逐像素均为白底。
    img=images(SRC)[2]
    assert img[16:50,715:737].min()==255
    for x in range(901,930):
        px=54+round(BX+SX*x)
        assert 715<=px<=736
    for h in range(686,734):
        py=552+round(BY-SY*min(h,731))
        assert 16<=py<=49 and h-min(h,731)<=2
    edge=int(sum(POS>=930))
    assert edge==13
    # 全部末 386 个槽中，即使低点全在非边缘处，也只会将上界放大。
    hsum=(nf+nt)*74 + edge*733 + (k1-nf-nt-edge)*685
    tight=sum(r[1]for r in u)+nt*64+edge*733+(k1-nf-nt-edge)*685
    yfloor=ml+lh*(F(14*624,733)-tm)
    record('CM_每条M折算后的下界',yfloor)
    assert yfloor<1+F(21*9,733)
    for style,hs in [('106项统一用74格',hsum),('50项实际高度和其余56项取64格',tight)]:
        tail=k1+F(hs*9,733)
        limit=mh+lh*tol+(tail-k1*yfloor)/N
        assert limit<tc-tol
        record('CM_'+style+'_末386项总和上界',tail)
        record('CM_'+style+'_C均值上界',limit)
    record('CM_表列C舍入下界',tc-tol)

def green():
    ml,mh,ll,lh,k0,k1=boxes('AD')
    a,d=both(SRC)
    assert POS[-k0-1]==929 and int(sum(POS>=930))==13
    assert min(coords(a,a.ink),key=lambda p:p[1])[1]==72
    f,u=unique(a,XS>=930)
    save('A末段必有中心','中心列 中心高度 独占色格列 独占色格高度',u)
    v=sum(max(0,z[1]-75) for z in u)
    assert len(u)==7 and v==155
    low=F(4*v,733)
    record('AD_总差额下界',low)
    record('AD_若两均值都能舍入到表值则截距至多',ta+tol+lh*tol-low/N)
    seq=np.loadtxt(CERT,dtype=np.int64,skiprows=1,encoding='utf-8-sig')
    aa=seq*5;dd=seq*6+34906
    ia=np.flatnonzero(aa>=9000)[:N];id=np.flatnonzero(dd>=45700)[:N]
    means=[F(int(v.sum()),10000*N) for v in (aa[ia],dd[id])]
    assert all(abs(v-w)<tol for v,w in zip(means,[ta,td]))
    assert np.intersect1d(ia,id).size==N-13
    assert (5*(dd-47530)==6*(aa-10520)).all()
    for band,values,base,span in [(a,aa[ia],5000,40000),(d,dd[id],0,140000)]:
        h=((values-base)*733+span-1)//span
        assert band.redraw(h)[-1]<1
    diff=N*(means[0]-ta-F(5,6)*(means[1]-td))
    assert diff>=low
    record('AD_原人工构造A均值',means[0]);record('AD_原人工构造D均值',means[1])
    record('AD_原人工构造总差额',diff)

if __name__=='__main__':
    assert __debug__, '请勿关闭 assert'
    t=[F(x) for x in re.findall(r'(?<![\d.])(\d+\.\d{3})\s*ms\b',source(SRC).pages[8].extract_text())[:20]]
    ta,tb,tc,td,te,tm=(t[i] for i in [0,1,2,11,15,19])
    assert (ta,tb,tc,td,te,tm)==tuple(map(F,['1.052','1.265','1.684','4.753','8.647','12.304']))
    blue();magenta();green()
    save('均值界','项目 精确值_毫秒 十进制_毫秒',rows)
