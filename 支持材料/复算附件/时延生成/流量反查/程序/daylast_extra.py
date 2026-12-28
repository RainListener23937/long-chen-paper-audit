"""对 daylast.py 另作检验。python3 -B daylast_extra.py 项目根目录。"""
from math import ceil,floor
import numpy as np
from daylast import B as first6, X,D,groups,H,G,full
from itertools import product
def independent(w,eps):
    a=np.sort(first6)-eps/1844
    b=np.sort(first6)+eps/1844
    n=len(w)
    # 任取最早项至多覆盖六个读数之一，所以区间至少要含从次低读数上界至次高读数下界的开带。
    mid=np.flatnonzero((w>b[1])&(w<a[-2]))
    p=np.r_[mid,np.full(12,n)]
    starts=np.arange(n-11)
    ends=p[np.searchsorted(mid,starts+1)+11]
    count=np.zeros(len(starts),int)
    windows=[np.flatnonzero((w>=x)&(w<=y)) for x,y in zip(a,b)]
    for g in windows: count+=np.searchsorted(g,ends)>np.searchsorted(g,starts)
    results=set();total=0
    for j in starts[count==6]:
        k=ends[j]
        rows=[pool[np.searchsorted(pool,j):np.searchsorted(pool,k)]for pool in windows]
        for loc in product(*rows):
            low=min(w[i] for i in loc if i!=j)
            high=max(w[i] for i in loc if i!=j)
            last=max(loc)
            if ((w[j+1:last+1]>=low)&(w[j+1:last+1]<=high)).sum()>11:continue
            total+=1
            # 需要的所有端点都在这些候选点里，没有比第 11 个内带数更晚的机会。
            q=w[j+1:k]
            middle=np.flatnonzero((q>=low)&(q<=high))
            if len(middle)>11:q=q[:middle[10]+1]
            base=np.sort(q[:last-j])
            below=base[base<=high]
            above=base[base>=low]
            lmin=below[-12] if len(below)>11 else -np.inf
            rmax=above[11] if len(above)>11 else np.inf
            left=np.unique(q[(q<=low)&(q>lmin)])
            right=np.unique(q[(q>=high)&(q<rmax)])
            for l,r in product(left,right):
                pos=np.flatnonzero((q>=l)&(q<=r))[:11]+j+1
                if len(pos)<11 or pos[-1]<last:continue
                if all(i==j or i in pos for i in loc):
                    results.add((int(j),)+tuple(pos.tolist()))
    expected=set(map(tuple,groups(w,eps)))
    print(len(w),eps,len(starts[count==6]),total,len(results),len(expected),len(results^expected),flush=True)
    assert results==expected

def centers(values,red,eps,dx,dy,depth):
    ans=np.ones((len(values),12),bool)
    y=14.2+1844*(1-values-.10*red)
    for t,x in enumerate(X[:-1]):
        row=D[:,ceil(x-dx):floor(x+dx)+1].max(1)
        rows=np.ceil(y-dy).astype(int)[None,:]+np.arange(floor(2*dy)+1)[:,None]
        ok=(rows>=0)&(rows<len(row))&(rows<=y+dy)
        ans[:,t]=(ok&(row[np.clip(rows,0,len(row)-1)]>=depth)).any(0)
        if not red and t<6:
            ans[:,t]&=abs(values-first6[t])<=eps/1844
    return ans

def evaluate(w,q,dx=1,dy=1,depth=100):
    vals,seq=np.unique(q.ravel(),return_inverse=True);seq=seq.reshape(-1,12)
    b,r=[centers(w[vals],red,1.,dx,dy,depth) for red in (0,1)]
    ans=[];used=0
    for g,p in zip(q,seq):
        b0=b[p];r0=r[p]
        used+=int(full(b0) and full(r0))
        hits=[]
        # 独立改用矩形指派，不补自由行。前六个蓝点必须命中。
        for j in range(12):
            left=np.delete(b0,j,0);right=np.delete(r0,j,0)
            if not full(right):continue
            if any(full(np.delete(left,s,1)) for s in range(6,12)):
                hits.append(int(g[j])+1)
        if hits:ans.append((int(g[0])+1,hits))
    print('长度、中心横纵容差、色深、全用组数、可缺一项组数、首个可缺组及其缺号',
        len(w),dx,dy,depth,used,len(ans),ans[:1],flush=True)
if __name__=='__main__':
    for w in [G,H]:
        # 从六个蓝线示例值的所有相容组合出发，枚举数值端点。
        independent(w,1.)
        q=groups(w,1.)
        for cfg in [(1,1,100),(1,1,90),(1,1,110),(1.5,1.5,100),(2,2,100),(2,3,100)]:
            evaluate(w,q,*cfg)
