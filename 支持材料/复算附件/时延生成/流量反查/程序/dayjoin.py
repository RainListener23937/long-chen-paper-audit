"""文献 [6] 图 5 的两段能否独立选回同一个源序号。
python3 -B dayjoin.py 项目根目录
只读 [6] PDF、两种已有的图 5 示例读数。NumPy、Pillow、pypdf。输出从 1 起算。
"""
from bisect import insort
from math import ceil, floor
import numpy as np
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from daymatch import root, H, d, ink, G, src, T

S=np.arange(269,282)
def read(name):
    q=np.loadtxt(root/'支持材料/复算附件/时段与门限/五档'/name,delimiter=',',skiprows=1)
    rows=q[np.searchsorted(q[:,0],S)]
    assert np.array_equal(rows[:,0],S)
    r,b=(1-(rows[:,-2:]/10000-14.2)/1844).T
    return b,r-.10

def walk(w,x,eps):
    """左段。第一个区间内尝试所有起点，随后每个区间只取紧接的首个合格值。"""
    bins=np.floor(x*100).astype(int)
    pos={k:np.flatnonzero((w>=k/100)&(w<(k+1)/100)) for k in np.unique(bins)}
    j=pos[bins[0]]
    z=j[abs(w[j]-x[0])<=eps/1844,None]
    for i,k in enumerate(bins[1:],1):
        pool=pos[k]
        p=pool.searchsorted(z[:,-1],side='right')
        keep=p<len(pool)
        z=np.column_stack((z[keep],pool[p[keep]]))
        z=z[abs(w[z[:,-1]]-x[i])<=eps/1844]
    return z

def right(w,x,eps,red=None):
    """右段。任意首项，首项后任意一个区间里的前四项，五个值允许任意重排。
    输出所有五元组，按值从小到大排列。不计仅因区间端点不同而产生的重复。
    """
    lo=np.sort(x)-eps/1844
    hi=np.sort(x)+eps/1844
    if red is not None:
        lo=np.maximum(lo,np.sort(red)-eps/1844)
        hi=np.minimum(hi,np.sort(red)+eps/1844)
    assert np.all(lo[1:]>hi[:-1]) and np.all(lo<=hi)
    out=set()
    for k in range(5):
        # 首项对应由低至高的第 k+1 位。其余四个允许范围记作 [a_i,b_i]。
        a,b=np.delete(lo,k),np.delete(hi,k)
        pool=np.flatnonzero((w>=a[0])&(w<=b[3]))
        for j in np.flatnonzero((w>=lo[k])&(w<=hi[k])):
            seen=[]
            inner=0
            for h in pool[pool.searchsorted(j+1):]:
                # 所有合法区间都含 (b_0,a_3)，其中只容得下两项。
                if b[0]<w[h]<a[3]:
                    inner+=1
                    if inner>2:
                        break
                insort(seen,(w[h],h))
                # 若 h 是第四项，则所选四项在当前前缀按数值排序后必须连在一起。
                # 反过来，截取这四项的闭包就行。两端不能有遗漏的同值项。
                for t in range(len(seen)-3):
                    group=seen[t:t+4]
                    if t and seen[t-1][0]==group[0][0]:
                        continue
                    if t+4<len(seen) and seen[t+4][0]==group[-1][0]:
                        continue
                    if not all(a[i]<=u<=b[i] for i,(u,_) in enumerate(group)):
                        continue
                    ids=[int(v) for _,v in group]
                    if h in ids:
                        ids.insert(k,int(j))
                        out.add(tuple(ids))
    return np.array(sorted(out),int).reshape((-1,5))

def detail(w,x,r,eps):
    q=walk(w,x[:8],eps)
    k=right(w,x[8:],eps)
    v=right(w,r[8:],eps)
    both=right(w,x[8:],eps,r[8:])
    join=[(a,b)for a in q for b in k if a[-1]==b.min()]
    print('容差、左段、右蓝、右红、右双色、左末与右蓝首号相同',
          eps,len(q),len(k),len(v),len(both),len(join))
    return join
def picture(h,r,detail=True):
    """两条线同时反查，防止错把另一条线当作未覆盖的笔画。"""
    x=81+91*S/32
    I,J=np.mgrid[93:591,ceil(x[0])+6:floor(x[-1])-5]
    cover=np.zeros(I.shape,bool)
    centers=[];arms=[];lines=[]
    def hit(u,v,l,r,a,b):
        return int(d[ceil(v+a):floor(v+b)+1,ceil(u+l):floor(u+r)+1].max())
    for color,y in [('蓝',14.2+1844*(1-h)),('红',14.2+1844*(1-r))]:
        for i,(u,v) in enumerate(zip(x,y)):
            centers.append(hit(u,v,-1,1,-1,1))
            scores=[hit(u,v,l,r,a,b) for l,r in [(-7,-1),(1,7)]
                    for a,b in [(-6,-2),(2,6)]]
            arms.extend(scores)
            if detail and (centers[-1]<100 or min(scores)<50):
                print('未过处',color,S[i],centers[-1],scores)
            near=(J>=u-5.5)&(J<=u+5.5)
            cover|=near&(abs(I-v)<=5.5)
            if i+1==len(x):
                break
            p,q=np.maximum(u,J-2),np.minimum(x[i+1],J+2)
            r=v+(p-u)*(y[i+1]-v)/(x[i+1]-u)
            s=v+(q-u)*(y[i+1]-v)/(x[i+1]-u)
            cover|=(p<=q)&(np.minimum(r,s)-2<=I)&(np.maximum(r,s)+2>=I)
            mn=255
            for j in range(floor(u),ceil(x[i+1])):
                ss=(np.array([max(j,u),min(j+1,x[i+1])])-u)/(x[i+1]-u)
                lo,hi=sorted(v+ss*(y[i+1]-v))
                for row in range(floor(lo),ceil(hi)):
                    mn=min(mn,int(d[row:row+2,j:j+2].max()))
            lines.append(mn)
    grid=ink[I,J]
    print('中心、臂、连线的数量和最低色深，中心未过、臂未过、深色格、漏格、漏盖最高',
          len(centers),min(centers),len(arms),min(arms),len(lines),min(lines),
          (np.array(centers)<100).sum(),(np.array(arms)<50).sum(),
          (grid>=50).sum(),((grid>=50)&~cover).sum(),grid[~cover].max())

def check(w,x,r):
    print('左七期的单独解',walk(w,x[:7],1)+1)
    for eps in (.75,1.,1.25,1.5,2.):
        join=detail(w,x,r,eps)
        assert len(join)==1
        if eps==1:
            s,q=join[0]
    pool=np.flatnonzero((w>=.81)&(w<.83))
    j=np.r_[q.min(),pool[pool>q.min()][:4]]
    assert np.array_equal(j,np.sort(q))
    B=np.r_[s,q[np.argsort(np.argsort(x[8:]))]]
    R=np.r_[s,q[np.argsort(np.argsort(r[8:]))]]
    print('蓝序号',B+1,'红序号',R+1)
    print('后五期蓝、红最大像素差',1844*abs(w[B[8:]]-x[8:]).max(),1844*abs(w[R[8:]]-r[8:]).max())
    print('按源顺序的后五项',j+1,w[j])
    picture(w[B],w[R]+.10)
    return B,R

if __name__=='__main__':
    x,r=read('相容示例.csv')
    assert all(np.array_equal(i,j) for i,j in zip((x,r),read('半列示例.csv')))
    print('图 [6] 的两份读数，所用 13 期一致。蓝线和红线减 0.10 依次为',x,r)
    print('正态数长度',len(H))
    b,v=check(H,x,r)
    print('时延长度',len(G))
    b1,v1=check(G,x,r)
    assert np.array_equal(src[b1],b) and np.array_equal(src[v1],v)
    print('时延顺序及值',np.sort(b1[8:])+1,T[np.sort(b1[8:])])
