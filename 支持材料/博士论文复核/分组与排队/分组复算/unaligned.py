"""补查 70 种等分的同列关系。由两个端点夹住全部内点。"""
import numpy as np
import itertools
from pathlib import Path
import sys
from learn import rules
def candidates(F,L,Q):
    T=F+L
    grid=[]
    for t,q in zip(T,Q):
        lo=max(0,int(t)-int(q)+1,(int(t)-14)//2)
        grid.append(np.arange(lo,t+1-lo,dtype=int))
    solutions={}
    for c in rules(2):
        x,y,lag,p,q=c
        if lag: continue
        W=p+abs(q)
        pots=[np.array([k,t-k,np.full(len(k),u)])for t,u,k in zip(T,Q,grid)]
        zlist=[v[x]*p+v[y]*q for v in pots]
        # 同时涵盖阈值较宽的实值直线和整系数直线。
        # 某条直线在所有位置的误差至多 19W/36 时，端点之间的弦误差至多两倍。
        live=[]
        for a,b in itertools.product(zlist[0],zlist[-1]):
            seq=[]
            for i,u in enumerate(zlist[1:-1],1):
                idx=np.where(36*abs(7*u-(7-i)*a-i*b)<=2*7*19*W)[0]
                if not len(idx):break
                seq.append(idx)
            if len(seq)==6:live.append((a,b,seq))
        if not live:continue
        # 上述端点筛选后至多 4576 种内点，每一列可唯一还原红线。
        assert all(len(np.unique(a))==len(a) for a in zlist)
        fs=[];zs=[]
        for a,b,indices in live:
            f0=np.where(zlist[0]==a)[0][0]
            f7=np.where(zlist[-1]==b)[0][0]
            for mid in itertools.product(*indices):
                vals=(f0,*mid,f7)
                fs.append(tuple(int(grid[i][j])for i,j in enumerate(vals)))
                zs.append([int(zlist[i][j]) for i,j in enumerate(vals)])
        Z=np.array(zs,dtype=np.int64)
        flags=np.zeros(len(Z),np.int32)
        for order in itertools.combinations(range(8),4):
            sel=np.asarray(order);other=np.delete(np.arange(8),sel)
            # 同档 4+4 训练。最大误差门限下，整数直线首末点只需各查 3 个值。
            i,j=sel[0],sel[-1];den=j-i
            for r in [-1,0,1]:
                for s in [-1,0,1]:
                    b=Z[:,j]-Z[:,i]+s-r
                    E=Z-(Z[:,i]+r)[:,None]-(b//den)[:,None]*(np.arange(8)-i)
                    h=(b%den==0)&(27*(E[:,sel]**2).sum(1)<=4*W*W)&(3*abs(E[:,other]).max(1)<=W)
                    flags[h]|=1
            # 实值直线用正规方程，通分比较。
            v=sel.sum(); g=sel@sel; det=4*g-v*v
            u=Z[:,sel].sum(1); h=Z[:,sel]@sel
            E=det*Z-(g*u-v*h)[:,None]-(4*h-v*u)[:,None]*np.arange(8)
            b=(162*(E[:,sel]**2).sum(1)<=4*W*W*det*det)&(36*abs(E[:,other]).max(1)<=19*W*det)
            flags[b]|=2
        for j in np.flatnonzero(flags):
            solutions[fs[j]]=solutions.get(fs[j],0)|int(flags[j])
    return solutions
if __name__=='__main__':
    s=candidates(*np.loadtxt(sys.argv[1],dtype=int))
    print(len(s),[sum(bool(v&i)for v in s.values()) for i in [1,2]])
