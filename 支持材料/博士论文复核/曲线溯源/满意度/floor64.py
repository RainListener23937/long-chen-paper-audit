"""图 6-4 的整数关系。枚举任意整系数、正分母不超过 15 的一次式。
丢弃小数部分取下整。输入和输出均取刊图允许的整数读数，仅使用 NumPy。
运行 python3 -B floor64.py 读数 新目录。与 compare64.py 放在同一目录。
"""
from compare64 import inputs, samples, export, windows, NAMES
from functools import lru_cache
import itertools as it
import numpy as np
import sys
from pathlib import Path

@lru_cache(None)
def triples(m):
    i,j,k=np.array(list(it.combinations(range(m),3))).T
    return i,j,k

def second(a):
    i,j,k=triples(a.shape[1])
    return a[:,i]*(k-j)-a[:,j]*(k-i)+a[:,k]*(j-i)

def oriented(x,y):
    return abs(x),np.where(x<0,-y,y)

def rules(u,v,limit=15,first_only=False):
    """完整的整系数界。用三点消去 A 和 B，再由两点夹住 B，最后各行给 A 的区间。"""
    x,y=oriented(second(u[None,:])[0],second(v[None,:])[0])
    i,j,k=triples(len(u))
    hh=k-i
    nz=x>0
    if np.any(abs(y[~nz])>=hh[~nz]):return
    l,r=np.triu_indices(len(u),1)
    for d in range(1,limit+1):
        if np.any(d*abs(y[~nz])>hh[~nz]*(d-1)):continue
        if nz.any():
            lC=int(np.max(-((hh[nz]*(d-1)-d*y[nz])//x[nz])))
            rC=int(np.min((hh[nz]*(d-1)+d*y[nz])//x[nz]))
        else:lC=rC=0
        for C in range(lC,rC+1):
            z=d*v-C*u;dz=z[r]-z[l]
            lB=int(np.max((dz-d)//(r-l)+1))
            rB=int(np.min((dz+d-1)//(r-l)))
            for B in range(lB,rB+1):
                a=z-B*np.arange(len(u))
                for A in range(int(a.max()),int(a.min()+d)):
                    assert np.array_equal((A+B*np.arange(len(u))+C*u)//d,v)
                    yield d,A,B,C
                    if first_only:return

def screen(u,v,limit=15):
    # d<=limit 必有 |y−x*C/d| <= (k−i)(1−1/limit)。仅作必要条件，外扩后再查整数。
    x,y=oriented(second(u),second(v))
    i,j,k=triples(u.shape[1])
    hh=(k-i)*(limit-1)
    ok=np.all((x>0)|(abs(y)*limit<=hh),axis=1)
    base=np.flatnonzero(ok);x=x[ok];y=y[ok]
    denom=limit*np.maximum(1,x)
    low=np.where(x==0,-np.inf,(limit*y-hh)/denom).max(1)
    high=np.where(x==0,np.inf,(limit*y+hh)/denom).min(1)
    # 只有向外扩宽的预筛使用浮点，最终均按整数界求解。
    return base[low<=high+1e-9]

def all_search(n,rows,first,lo,anywin):
    out=np.full(len(rows),16,int)
    total=0
    for (p,q,i,j,m),_ in windows(n,first,lo,anywin,False):
        u=rows[:,p,i:i+m];v=rows[:,q,j:j+m]
        for a,b in [(u,v),(v,u)]:
            total+=1
            js=screen(a,b)
            for idx in js:
                if out[idx]==1:continue
                f=next(rules(a[idx],b[idx],out[idx]-1,True),None)
                if f:out[idx]=f[0]
    return out,total

def main(src,out):
    out.mkdir(exist_ok=True,parents=True)
    n,P=inputs(src)
    f,l=P[0,2:],P[1,:6]
    assert list(rules(f,l))==[(15,571,692,-7),(15,572,692,-7)]
    assert list(rules(l,f))==[]
    assert list(rules(f[:4],l[:4],4))==[(4,162,189,-2)]
    short=[['已用配对数','分母','常数项','序号系数','红线系数','预测1','预测2','预测3','预测4','预测5','预测6']]
    for h in range(3,7):
        possibilities=list(rules(f[:h],l[:h]))
        for d,a,b,c in possibilities:
            if d==possibilities[0][0]:
                y=(a+b*np.arange(6)+c*f)//d
                short.append([h,d,a,b,c,*y])
    export(out,'图6-4取整外推',short)
    L=[['甲','甲起点','乙','乙起点','长度','分母','常数','序号系数','甲系数']]
    for (p,q,i,j,m),_ in windows(n,0,6,True,False):
        for a,b,k,r in ((p,q,i,j),(q,p,j,i)):
            for rule in rules(P[a,k:k+m],P[b,r:r+m]):
                L.append([NAMES[a],n[k],NAMES[b],n[r],m,*rule])
    print('原图所有取整解',L)
    export(out,'图6-4整系数公式',L)
    cases=list(samples(P))
    data=[['搜索','对照','排列数','有向配对数','分母≤4','分母≤8','分母≤14','分母≤15','原图最小分母']]
    for spec in [('两端最大重叠',0,6,False),('任取连续六至八档',0,6,True),('去首档并取连续五至七档',1,5,True)]:
        for label,B in cases:
            if '且均低于' in label:continue
            z,total=all_search(n,B,*spec[1:])
            opt=z[(B==P).all((1,2))][0]
            row=[spec[0],label,len(B),total,*[int((z<=k).sum()) for k in [4,8,14,15]],int(opt)]
            print(*row,flush=True);data.append(row)
    export(out,'图6-4取整对照',data)

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
