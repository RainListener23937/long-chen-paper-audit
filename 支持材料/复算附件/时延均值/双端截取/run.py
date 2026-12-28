"""在两个截点可分别变化时复核均值。运行 python3 -B run.py 项目根目录 新读数目录。"""
from fractions import Fraction as F
from pathlib import Path
from tempfile import TemporaryDirectory
import csv, re, sys, subprocess
import numpy as np
from scipy.ndimage import binary_erosion

HERE=Path(__file__).resolve().parent
ROOT=Path(sys.argv[1]).resolve()
OUT=Path(sys.argv[2])
OUT.mkdir(parents=True,exist_ok=True)
SRC=ROOT/'论文与专利'
D=ROOT/'支持材料'/'复算附件'
sys.path.insert(0,str(D/'时延范围'))
from majority import make_input
from grid import XS,POS,DIAM,DIAMOND,images,source,both,CERT,SX,SY,BX,BY,counts
from verify_cm import cm
from verify_be import be

Q=1000000
N=12000
E=13
K=10000
tol=F(1,2000)
summary=[]

def save(path,head,rows):
    with (OUT/(path+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f)
        w.writerow(head.split()); w.writerows(rows)

def report(key,v):
    summary.append([key,str(v),format(float(v),'.10f')])
    print(key,v,float(v),flush=True)

def limits(tag,imgs,exe):
    data,low=make_input(tag,SRC,imgs)
    assert low=={'BE':45,'CM':52}[tag]
    tab=[]
    for rev in (1,0):
        for mode in (1,2):
            raw=subprocess.check_output([str(exe),str(mode),str(E),str(rev),str(low),str(K),'800'],
                                        input=data,text=True)
            if rev:
                assert not raw.strip(), '反方向仍有未排除的小矩形'
                continue
            vals=[list(map(int,line.split(',')))for line in raw.splitlines()]
            assert all(0<=b-a<=800 and 0<=r-l<=800 and km>0 and kx<N-K
                       for a,b,l,r,km,kx in vals)
            # 最后两列界定右列扫描结束时左侧尚未使用的槽数，未包括先前的上端独有项。
            tab.extend([[mode,a,b,l,r,km,kx-(E if mode==2 else 0)]for a,b,l,r,km,kx in vals])
    save(tag+'正向外界','嵌套1交叉2 截距下界 截距上界 斜率下界 斜率上界 余槽下界 余槽上界',tab)
    result=[min(r[1] for r in tab),max(r[2]for r in tab),min(r[3]for r in tab),
            max(r[4]for r in tab),min(r[5]for r in tab),max(r[6]for r in tab)]
    print(tag,'合并外界',result,flush=True)
    return tuple(F(x,Q)for x in result[:4])+tuple(result[4:])

def BE(params):
    ml,mh,ll,lh,lo,hi=params
    b,e=be(SRC)
    assert POS[-lo-1]<=826 and min(b.h[b.ink.any(1)])==12
    r=b.h[np.where(b.ink&(XS>=829))[0]]
    s=sum(max(0,int(h)-17) for h in r)
    assert len(r)==6246 and s==184248
    # 任何一对 x,y 先按 (x-U)_+ 记账。y 若越上限，最多补扣 max f(Y) - min X。
    maxloss=mh+lh*(F(500*14,733)-te)-(1+F(13*5,733))
    assert maxloss>0
    corr=F(s*5,13*733)-E*maxloss
    lower=ml-lh*tol+corr/N
    assert lower>tb+tol
    report('BE_最多13项的总扣减上界',E*maxloss)
    report('BE_B均值下界',lower)

def disjoint(c):
    # 用原图未被涂白的 13 格定义所有可覆盖中心。允许其他色遮挡，不预设是否真有该中心。
    ok=binary_erosion(c.code!=7,DIAM,border_value=1)&(XS>=0)&(XS<=931)
    active={(int(XS[j]),int(c.h[i]))for i,j in zip(*np.where(ok))}
    vis={(int(XS[j]),int(c.h[i]))for i,j in zip(*np.where(c.ink&(XS>=900)))}
    sets={}
    for x,h in vis:
        cells={(x+a,h+b)for a,b in DIAMOND}&active
        assert cells
        if min(v[0]for v in cells)>=902:sets[x,h]=cells
    pals={}
    for p,cells in sets.items():
        for v in cells:pals.setdefault(v,set()).add(p)
    adj={p:set.union(*(pals[v]for v in cells))for p,cells in sets.items()}
    left=set(sets);taken=set();kept=[]
    while left:
        p=min(left,key=lambda a:(len(adj[a]&left),len(sets[a]),-a[0],a[1]))
        cells=sets[p]
        assert not taken&cells
        taken|=cells
        kept.append([*p,max(z[1]for z in cells),' '.join(f'{i}/{h}'for i,h in sorted(cells))])
        left-=adj[p]
    save('C互斥格','红格列 红格高度 可能中心最高格 全部可能中心_列和高',kept)
    return len(kept),sum(r[2]for r in kept)

def CM(params,raw):
    ml,mh,ll,lh,lo,k=params
    c,m=cm(SRC)
    assert k==386 and POS[-k-1]==901 and POS[-k]==901
    t,h=disjoint(c)
    assert (t,h)==(114,5249)
    print('C 不同中心数下界与这批中心的最高格总和上界',t,h,flush=True)
    # 原图两个白色矩形。取同列高度 min(h,731)，与中心最多相距两格。
    for x0,x1,h0,s,t1,r1 in [(901,921,675,715,730,57),(922,929,686,731,736,49)]:
        assert raw[16:r1+1,s:t1+1].min()==255
        for x in range(x0,x1+1):
            assert s<=54+round(BX+SX*x)<=t1
        for height in range(h0,734):
            assert 16<=552+round(BY-SY*min(height,731))<=r1
    suffix=POS[-k:]
    totals=[int(np.sum(suffix<=921)),int(np.sum((suffix>=922)&(suffix<=929))),int(np.sum(suffix>=930))]
    assert totals==[269,104,13]
    hsum=h+(269-t)*674+104*685+13*733
    cutoff=ml+lh*(F(624*14,733)-tm)
    assert cutoff<1+F(21*9,733)
    tail=k+F(hsum*9,733)
    high=mh+lh*tol+(tail-k*cutoff+E*(10-cutoff))/N
    assert high<tc-tol
    report('CM_每条M的折算下界',cutoff)
    report('CM_末386项总和上界',tail)
    report('CM_C均值上界',high)

def AD():
    patch=np.loadtxt(HERE/'AD的末81项_人工构造.csv',delimiter=',',dtype=np.int64,skiprows=1)
    assert np.array_equal(patch[:,0],np.arange(11936,12017))
    v=np.r_[np.loadtxt(CERT,encoding='utf-8-sig',skiprows=1,dtype=np.int64)[:11935],patch[:,1]]
    a,d=both(SRC)
    ia=np.flatnonzero((v>=1800)&(v<=3300))[:N]
    idx=np.flatnonzero((v>=1799)&(v<=3174))[:N]
    assert ia.size==idx.size==N and len(np.intersect1d(ia,idx))==11984
    assert sum(v[idx]<1800)==16 and int(sum(ia>idx[-1]))==15
    high=np.flatnonzero(v[ia]>3174)
    assert high.size==1 and ia[high[0]]<idx[-1] and ia[high[0]]+1==11977
    ta,td=5*v[ia],6*v[idx]+34906
    ha=((ta-5000)*733+39999)//40000
    hd=(td*733+139999)//140000
    assert (int(POS[high[0]]),int(ha[high[0]]))==(927,202)
    assert all(a.colors[202+j-a.h[0],927+i+5]in (2,4)for i,j in DIAMOND)
    for z,t,h,ref,label in [(a,ta,ha,F('1.052'),'A'),(d,td,hd,F('4.753'),'D')]:
        ctr,ink,npix,err=z.redraw(h)
        print(label,ctr,ink,npix,err,flush=True)
        mean=F(int(t.sum()),N*10000)
        assert abs(mean-ref)<tol
        report('AD_人工构造'+label+'均值',mean)

if __name__=='__main__':
    if not __debug__:raise ValueError('请开启断言')
    values=[F(x)for x in re.findall(r'(?<![\d.])(\d+\.\d{3})\s*ms\b',source(SRC).pages[8].extract_text())[:20]]
    tb,te,tc,tm=[values[i]for i in (1,15,2,19)]
    assert [tb,te,tc,tm]==list(map(F,['1.265','8.647','1.684','12.304']))
    raw=images(SRC)
    AD()
    with TemporaryDirectory(dir=OUT)as tmp:
        exe=Path(tmp).resolve()/'ends'
        subprocess.run(['c++','-std=c++17','-O3',str(HERE/'two_ends.cpp'),'-o',str(exe)],check=True)
        BE(limits('BE',raw,exe))
        CM(limits('CM',raw,exe),raw[2])
    save('双端均值界','项目 精确值_毫秒 十进制_毫秒',summary)
