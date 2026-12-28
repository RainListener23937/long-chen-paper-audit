"""文献 1 至 3、5 至 7 的补充数值核查。直接运行，不写入原件或既有复算值。"""
from pathlib import Path
from pypdf import PdfReader
import numpy as np
import csv
checks=Path(__file__).resolve().parents[1]
files=checks.parents[1]/'论文与专利'

def load(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.reader(f))[1:]

def figures(n,page):
    return PdfReader(next(files.glob(f'文献{n}_*.pdf'))).pages[page-1].images

def risti():
    A=255-np.asarray(figures(6,11)[0].image.convert('RGB'),int)[:,:,1]
    assert A.shape==(717,921)
    print('文献 6，图 5，像素从 0 数，闭区间')
    def x(i): return 81.7+818.9*i/288
    def H(y): return 1-(y-14.5)*.35/645
    def bounds(dx,dy,cut,top0,top1,gap1,gap2,f):
        rect=[(619,643,26,top0),(645,649,26,top1),(619,647,gap1,gap2)]
        depths=[int(A[c:d+1,a:b+1].max()) for a,b,c,d in rect]
        assert max(depths)<cut
        assert x(190)-dx>618 and x(197)+dx<644 and x(199)-dx>644 and x(199)+dx<650
        assert x(198+f)+dx<648
        # 若折线在 198+f 时段已越过空白带，连续性迫使它此前进入空白带。
        L,U=gap1-1+dy,gap2+1-dy
        y0,y1=top0+1-dy,top1+1-dy
        assert L<U and y0>=U and f<1/1.35
        r=.35
        w=r/(1-f)
        def ceiling(shift):
            z=w*H(U-shift)+(1-w*f)*H(y1-shift)
            return .95*((1-r)*z+(r**2-r**10)*H(y0-shift)+r**10)
        print(dx,dy,cut,'矩形最大色深',depths,'空白带',L,U,'行界',y0,y1,'最右列',x(198+f)+dx,'上界',ceiling(0),'上移四行',ceiling(4))
        assert ceiling(0)<.82115
    bounds(1.85,3,60,285,259,269,274,.5)
    bounds(1.5,3,60,285,259,269,274,.63)
    bounds(2,2,20,279,256,270,273,.45)
    print('按印刷数还原门限差',np.array([.8997-.7935,.8031-.6796,.8212-.7167])/.95)
    rows=[297,294,299,303,296,294,294,291,287,283,264]
    for i,(a,b) in enumerate(zip(rows,rows[1:]),190):
        for f in np.linspace(0,1,1001):
            x0=x(i+f); y0=a+f*(b-a)
            assert A[int(np.ceil(y0-1)):int(y0+1)+1,int(np.ceil(x0-1)):int(x0+1)+1].max()>=80
    print('相容折线逐段抽查通过，行号为构造值，并非实测数据')

def entropy():
    print('文献 3，图 1、2 对照')
    rows=load(checks/'外部比对/复核值/早期图表/同节点.csv')
    R={(int(r[0]),r[1]):r for r in rows}
    comparisons=[]
    for ti,dt in [(2,2),(3,.5)]:
        scores=[]
        for n in range(2,21,2):
            for group in ('new','base'):
                t=float(R[n,group][ti]); t1=float(R[1,group][ti]); e=float(R[n,group][6])
                lo=n*(e-.01)*(t-dt)/(t1+dt)
                hi=n*(e+.01)*(t+dt)/(t1-dt)
                scores.append([abs(n*e*t/t1-1),max(0,lo-1,1-hi),max(1-lo,hi-1)])
                if n in (10,20):print(n,group,n*e*t/t1,lo,hi)
        print('20 项绝对相对偏差中心及两界，列',ti,np.mean(scores,axis=0))
        comparisons.append(np.asarray(scores)[:,0])
    print('早期偏差较小的个数',sum(comparisons[0]<comparisons[1]))
    print('文献 3，图 4、5，运行时间比最大值，效率比最小值')
    data=load(checks/'复算值/paper3_fig4_5.csv')
    for n in (20,40,60,80,100,200):
        t,e=[np.array([float(r[-1]) for r in data if int(r[0])==k and int(r[2])==n]) for k in (4,5)]
        a=(t.max()+10)/(t.min()-10)
        b=(e.max()-2)/(e.min()+2)
        assert a<b
        print(n,a,b)

def energy():
    ims=figures(7,5)
    print('文献 7，第 223 页图 3、4、5')
    for ind,xs,top,bottom,height in [(3,[90,162,242,318],33,254,2.5),(1,[77,106,151,184,228,258,300,335],32,255,250)]:
        im=np.asarray(ims[ind].image.convert('L'))
        # 图 3 右上角第 47 行含图例边框。
        rows=[]
        for x in xs:
            first=60 if ind==3 and x>260 else 43
            rows.append(np.where((im[first:bottom,x-6:x+7]<135).sum(1)>=9)[0][0]+first)
        rows=np.array(rows)
        print(ims[ind].name,'顶边',rows,'读数',(bottom-rows)*height/(bottom-top))
        if ind==1:
            c=bottom-rows[::2]
            e=bottom-rows[1::2]
            print('总节能率',1-e.sum()/c.sum(),'总效率增幅',c.sum()/e.sum()-1)
            print('各柱高放宽两像素，效率增幅上界',(c+2).sum()/(e-2).sum()-1)
    im=np.asarray(ims[2].image.convert('L'))
    ys=[]
    for x in np.rint(np.linspace(76,308,15)).astype(int):
        first=60 if x<200 else 42  # 跳过图例
        y=np.where((im[first:237,x-4:x+5]<100).sum(axis=1)>=4)[0]+first
        ys.append((int(y.min())+int(y.max()))/2)
    rates=(185-np.array(ys))*10/151
    print('方块行号',ys,'节能率',rates,'均值',rates.mean())

def checks125():
    from math import log,ceil,floor
    from fractions import Fraction
    from itertools import product
    print('文献 1，按权重和平方差计算最近正、负样本分数')
    train=np.array([(1,.1,0),(1,.1,.8),(0,.6,0),(0,0,.9),(0,1,1)])
    diff=(train[None,:,:]-np.array([(0,.1,0),(0,0,1)])[:,None,:])**2
    assert (diff[1,3]<diff[1,:2]).all()
    x,g=np.array([.25,.375,.375]),np.array([.05,.475,.475])
    for w,expected in zip([x,g,x+1.5*(g-x)],[0,1,2]):
        scores=diff@w
        pos=scores[:,:2].min(axis=1)
        neg=scores[:,2:].min(axis=1)
        assert (pos<neg).sum()==expected and np.isclose(w.sum(),1)
        print(w,pos,neg,expected)
    def H(a,b):return sum(v/(a+b)*log((a+b)/v) for v in (a,b))
    for a in (40,80):
        before,left,right=H(a,50),H(a+6,50),H(a,56)
        print(a,50,'调度前、投 A、投 B',before,left,right)
        assert min(left,right)<before<max(left,right) and before>.65
    print('文献 2、3，50 项等量任务，允许每格有半个单位误差')
    for col in ((11,11,16,15,10),(10,13,12,15,13),(13,11,13,13,13),(12,13,12,13,13)):
        candidates=[range(ceil((v-.5)/1.31),1+floor((v+.5)/1.21)) for v in col]
        ok=[k for k in product(*candidates) if sum(k)==50 and
            max(Fraction(2*v-1,2*u) for u,v in zip(k,col))<=min(Fraction(2*v+1,2*u) for u,v in zip(k,col))]
        uniform=[k for k in ok if len(set(zip(k,col)))==len(set(k))]
        assert not uniform
        print(col,'统一舍入的相容分组',len(uniform),'允许同数异舍时',ok)
        for k in ok:
            print('单位区间',max(Fraction(2*v-1,2*u) for u,v in zip(k,col)),
                min(Fraction(2*v+1,2*u) for u,v in zip(k,col)),
                '舍入前熵',sum(u/50*log(50/u) for u in k))
    print('文献 5，1, 2, 4, 8 MB 的三次相邻增量')
    rows=load(checks/'复算值/paired22.csv')
    for group in ('Xen','TCCVSS'):
        for j,axis in ((2,14000),(3,12000)):
            ticks=[int(r[j]) for r in rows if r[0]==group and r[1] in ('1MB','2MB','4MB','8MB')]
            v=np.diff(ticks)*axis/1615
            margin=v[1]-axis/1615-3*(max(v[0],v[2])+axis/1615)
            print(group,j,v,'不利方向放宽后的余量',margin)
            assert (margin>0)==(group=='TCCVSS')

if __name__=='__main__':
    checks125()
    risti()
    entropy()
    energy()
