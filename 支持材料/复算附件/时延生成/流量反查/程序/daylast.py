"""文献 [6] 图 5 最后一小时。
python3 -B daylast.py 项目根目录
依赖 NumPy、SciPy、Pillow、pypdf。只读原件与已存示例，结果打印到终端。
源号、时延号按 1 起算打印。代码内部使用从 0 起算的数组下标。
"""
from bisect import bisect_right
from math import ceil, floor
import numpy as np
from scipy.optimize import linear_sum_assignment
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from daymatch import H, G, src, T, d, ink, root

def data():
    tab=np.loadtxt(root/'支持材料/复算附件/时段与门限/五档/相容示例.csv',delimiter=',',skiprows=1)
    t=np.arange(277,283)
    q=tab[np.searchsorted(tab[:,0],t)]
    assert np.array_equal(t,q[:,0])
    r,b=(1-(q[:,-2:]/10000-14.2)/1844).T
    return b,r[-1]-.10

B,extra=data()
X=81+91*np.arange(277,289)/32
D=d.copy()
D[:,900:]=0
for row in (106,199,291,383):
    D[row-2:row+3,888:]=0

def groups(w,eps):
    """任选首项，随后从同一个任意实数区间顺取 11 项，须能覆盖前六期蓝线读数。
    任一未用的区间端点总可收缩到所选值的最小、最大值，不会遗漏解。
    """
    order=np.argsort(B)
    lo=B[order]-eps/1844
    hi=B[order]+eps/1844
    assert np.all(lo[1:]>hi[:-1])
    tags=np.zeros(len(w),np.int32)
    pools=[]
    for k,(a,b) in enumerate(zip(lo,hi)):
        g=np.flatnonzero((w>=a)&(w<=b))
        tags[g]=1<<k
        pools.append(g)
    labels=tags.tolist()
    out=set()
    for k in range(-1,6):
        # k=-1 表示首项不能覆盖六个读数中的任何一个。
        # 即使首项后来舍去，后面仍必须覆盖首项不能覆盖的所有读数。
        f=np.flatnonzero(tags==0) if k==-1 else pools[k]
        need=[i for i in range(6) if i!=k]
        mask=sum(1<<i for i in need)
        l=hi[need[0]]
        u=lo[need[-1]]
        # 任何合格的区间必含 (l,u)，其中第 12 项出现时必已取满 11 项。
        mid=np.flatnonzero((w>l)&(w<u))
        n=mid.searchsorted(f+1)+11
        stop=np.r_[mid,len(w)][np.minimum(n,len(mid))]
        for jj in need:
            g=pools[jj]
            ok=g.searchsorted(f+1)<g.searchsorted(stop)
            f,stop=f[ok],stop[ok]
        for j,z in zip(f.tolist(),stop.tolist()):
            seen=[]
            for h in range(j+1,z):
                p=bisect_right(seen,(w[h],h))
                seen.insert(p,(w[h],h))
                # 若 h 是第 11 个落入区间的数，所选 11 个数必须按值相邻且包含 h。
                for t in range(max(0,p-10),min(p+1,len(seen)-10)):
                    if seen[t][0]>l:
                        break
                    if seen[t+10][0]<u:
                        continue
                    if t and seen[t-1][0]==seen[t][0]:
                        continue
                    if t+11<len(seen) and seen[t+10][0]==seen[t+11][0]:
                        continue
                    grp=seen[t:t+11]
                    hit=0
                    for _,a in grp:
                        hit|=labels[a]
                    if hit&mask==mask:
                        out.add(tuple([j]+sorted(a for _,a in grp)))
    return np.array(sorted(out),int).reshape(-1,12)

def centers(values,red,eps):
    """按原图中心条件建图。第 288 期中心在右边框，本轮筛选完全不用。"""
    ans=np.ones((len(values),12),bool)
    y=14.2+1844*(1-values-.10*red)
    for t,x in enumerate(X[:-1]):
        row=D[:,ceil(x-1):floor(x+1)+1].max(1)
        rows=np.vstack([np.ceil(y-1),np.floor(y),np.floor(y+1)]).astype(int)
        ok=(rows>=0)&(rows<len(row))
        ans[:,t]=(ok&(row[np.clip(rows,0,len(row)-1)]>=100)).any(0)
        if not red and t<6:
            ans[:,t]&=abs(values-B[t])<=eps/1844
    return ans

def full(a):
    i,j=linear_sum_assignment(~a)
    return a[i,j].all()

def identify(w,eps):
    g=groups(w,eps)
    vals,seq=np.unique(g.ravel(),return_inverse=True)
    seq=seq.reshape(-1,12)
    bb,rr=[centers(w[vals],s,eps)for s in (False,True)]
    counts=np.zeros((2,2),int)
    passed={}
    for ids,pos in zip(g,seq):
        blue=bb[pos];red=rr[pos]
        # 283 至 286 期四个蓝点中，若容许空一处，仍至少须有三个不同的数可用。
        if blue[:,6:10].any(1).sum()<3:
            continue
        if full(blue):
            counts[0,0]+=1
            counts[0,1]+=int(full(red))
        b=blue.copy();r=red.copy()
        possible=False
        for j in range(12):
            # 去掉第 j 行表示放弃该源项。用自由位置占位。六个既有蓝读数都须保留。
            b[j,:6]=False;b[j,6:]=True
            r[j,:]=True
            if full(b):
                possible=True
                if full(r):
                    passed.setdefault(tuple(ids),[]).append(j)
            b[j]=blue[j];r[j]=red[j]
        counts[1,0]+=int(possible)
    counts[1,1]=len(passed)
    print('源长度、像素容差、只查六个读数的组数、12 项全用的蓝与双色组数、可缺一项的蓝与双色组数',
          len(w),eps,len(g),*counts.ravel())
    (ids,drops),=passed.items()
    ids=np.array(ids)
    print('唯一源组',ids+1,'可缺项',ids[drops]+1)
    return ids,drops
def verify(w,ids,drops):
    """把一组可行排列放回图 5。以下排列仅为例示，未参与源组搜索。"""
    pool=np.flatnonzero((w>=.81)&(w<.85))
    assert np.array_equal(ids[1:],pool[pool>ids[0]][:11])
    for toss in drops:
        # 蓝 287 取红 282 已有示例读数减 0.10，不把它算作源数列的证据。
        keep=next(i+1 for i in drops if i!=toss)
        rank=np.array([8,1,3,11,6,keep,7,10,2,12,0,9])
        assert set(rank)==set(range(13))-{toss+1}
        blue=np.r_[extra,w[ids]][rank]
        red=blue[np.array([2,5,4,3,1,11,12,10,7,9,8,6])-1]+.10
        print('舍项、补值、蓝线、红线',ids[toss]+1,extra,blue,red)
        I,J=np.mgrid[92:419,ceil(X[0])+6:899]
        mask=ink[I,J]>=50
        for tick in (106,199,291,383):
            mask&=~((J>=888)&(abs(I-tick)<=2))
        covered=np.zeros(I.shape,bool)
        centers0=[];arms=[];lines=[]
        for values in (blue,red):
            Y=14.2+1844*(1-values)
            for i,(u,v) in enumerate(zip(X,Y)):
                def hit(l,r,a,b):
                    return int(D[ceil(v+a):floor(v+b)+1,ceil(u+l):floor(u+r)+1].max())
                centers0.append(hit(-1,1,-1,1))
                for l,r in [(-7,-1),(1,7)]:
                    if i==11 and l>0:
                        continue
                    arms.extend(hit(l,r,a,b) for a,b in [(-6,-2),(2,6)])
                covered|=(abs(I-v)<=5.5)&(abs(J-u)<=5.5)
                if i==11:
                    continue
                p,q=np.maximum(u,J-2),np.minimum(X[i+1],J+2)
                slope=(Y[i+1]-v)/(X[i+1]-u)
                r,s=v+(p-u)*slope,v+(q-u)*slope
                covered|=(p<=q)&(np.minimum(r,s)-2<=I)&(I<=np.maximum(r,s)+2)
                score=255
                for j in range(floor(u),min(ceil(X[i+1]),899)):
                    a,b=sorted(v+(w0-u)*slope for w0 in [max(j,u),min(j+1,X[i+1])])
                    for y0 in range(floor(a),ceil(b)):
                        score=min(score,int(D[y0:y0+2,j:j+2].max()))
                lines.append(score)
        print('两色中心数、弱于 100 的中心、叉臂数、弱于 50 的叉臂、连线数、最低连线色深、反查色格、漏格',
              len(centers0),[(i//12,i%12+277,q) for i,q in enumerate(centers0) if q<100],
              len(arms),[(i//46,i%46//4+277,q) for i,q in enumerate(arms) if q<50],
              len(lines),min(lines),mask.sum(),(mask&~covered).sum())

if __name__=='__main__':
    print('六个用于筛选的蓝线读数',B)
    ih,dh=identify(H,1.)
    it,dt=identify(G,1.)
    for w0,ids,ds in ((H,ih,dh),(G,it,dt)):
        i0,d0=identify(w0,1.25)
        assert np.array_equal(i0,ids) and d0==ds
    assert np.array_equal(ih,src[it]) and dh==dt
    print('时延',T[it])
    verify(H,ih,dh)
    verify(G,it,dt)
