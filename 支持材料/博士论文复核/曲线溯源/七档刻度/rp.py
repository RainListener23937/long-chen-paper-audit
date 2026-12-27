"""[1] 图 6-3 的七档实数共同刻度。运行 python3 -B rp.py 项目根目录。
使用完整定标，不使用纵值先验。等于半行的交界纳入两侧，只报告上下确界。
各系数组合另取可行域内一点放回逐列核对。"""
from raw import *
from fractions import Fraction as F
from math import ceil,floor
import itertools
im,rgb,d,c,cal=raw()
sx,bx,sy,by,gx=cal
N=np.array([7,30,70,100,130,160,190])
X=bx+sx*N
K=100000
origin = -2*K*F(float(by));scale=-2*K*F(float(sy))
def narrow(T,k,minimum_delta=18):
    x0=[F(float(i)) for i in X]
    lo,hi=[floor(origin)]*7,[ceil(origin+4000*scale)]*7
    data=[]
    for j in range(6):
        for x in range(ceil(x0[j]),ceil(x0[j+1])):
            t=(x-x0[j])/(x0[j+1]-x0[j])
            u,v=t.numerator,t.denominator
            ok=d[:,x]>=T
            if j>=3:
                h=c[:,x]
                ok&=(abs(h)<=5,h>0,h<0)[k]
                if k==0:ok[:1500]=False;ok[1665:]=False
            ys=np.flatnonzero(ok).tolist()
            data.append((j,x,v-u,u,ys))
    while True:
        before=lo+hi
        step=floor(minimum_delta*scale)
        for j in range(6):
            lo[j+1]=max(lo[j+1],lo[j]+step)
            hi[j]=min(hi[j],hi[j+1]-step)
        constraints=[]
        for j,x,m,n,ys in data:
            a=m+n
            lower,upper=m*lo[j]+n*lo[j+1],m*hi[j]+n*hi[j+1]
            rows=[r for r in ys if (-2*r-1)*K*a<=upper and (-2*r+1)*K*a>=lower]
            assert rows, (T,k,j,x)
            u,v=(-2*rows[-1]-1)*K,(-2*rows[0]+1)*K
            lo[j]=max(lo[j],(u*a-n*hi[j+1])//m)
            hi[j]=min(hi[j],-((n*lo[j+1]-v*a)//m))
            lo[j+1]=max(lo[j+1],(u*a-m*hi[j])//n)
            hi[j+1]=min(hi[j+1],-((m*lo[j]-v*a)//n))
            constraints.append((j,x,m,n,u,v,rows))
        if before==lo+hi:break
    return lo,hi,constraints
def split(poly,m,n,b):
    # clip onto m*A+n*H>=b. Coordinates A and H are in units of -2*K times raster row.
    if not poly:return []
    out=[]
    p=poly[-1]
    u=m*p[0]+n*p[1]-b
    for q in poly:
        v=m*q[0]+n*q[1]-b
        if u*v<0:
            out.append(((v*p[0]-u*q[0])/(v-u),(v*p[1]-u*q[1])/(v-u)))
        if v>=0:out.append(q)
        p,u=q,v
    return out
def trim(poly,m,n,lo,hi):
    return split(split(poly,m,n,lo),-m,-n,-hi)
def vertices(t,hmin,show=False):
    data=[narrow(t,k) for k in range(3)]
    assert all(r[-1]-r[0]+1==len(r) for a,b,g in data for *_,r in g)
    lo=sum((a for a,_,_ in data),[]);hi=sum((b for _,b,_ in data),[])
    from collections import defaultdict
    keep=defaultdict(list)
    for k,(_,_,g) in enumerate(data):
        for j,x,m,n,u,v,rows in g:keep[k*7+j].append((m,n,u,v))
    assert hmin>=18 and lo[10]>hi[17]
    base=17
    poly=[(F(a),F(b)) for a,b in [(lo[base],hmin*scale),(hi[base],hmin*scale),(hi[base],hi[10]-lo[base]),(lo[base],hi[10]-lo[base])]]
    order=[10,13,20,19,18,12,11,3,4,5,6,2,9,16,1,8,15,0,7,14]
    count=np.zeros(len(order)+1,int)
    def ext(p,z,i):
        count[i]+=1
        if i==len(order):
            yield p,np.array([z[u] for u in range(21)]).reshape(3,7)
            return
        j=order[i]
        l=ceil(min((lo[j]-a)/b for a,b in p))
        h=floor(max((hi[j]-a)/b for a,b in p))
        for val in range(l,h+1):
            if j%7 and (j-1 in z) and z[j-1]>=val:continue
            if j%7<6 and (j+1 in z) and z[j+1]<=val:continue
            r=trim(p,1,val,lo[j],hi[j])
            if not r:continue
            zr={**z,j:val}
            for w in (j-1,j):
                if w not in zr or w+1 not in zr or w%7==6:continue
                for m,n,u,v in keep[w]:
                    r=trim(r,m+n,m*zr[w]+n*zr[w+1],(m+n)*u,(m+n)*v)
                    if not r:break
            if r:yield from ext(r,zr,i+1)
    yield from ext(poly,{base:0},0)
    if show:print('count',count)
def verify(t,a,h,codes):
    x=np.arange(497,985)
    y=np.array([np.rint(by+sy*(a+h*np.interp(x,X,z))).astype(int) for z in codes])
    C=c[y,x];D=d[y,x]
    color=np.array([(abs(C[0])<=5)&(y[0]>=1500)&(y[0]<1665),C[1]>0,C[2]<0])
    color[:,x<745]=True
    return int(np.sum((D>=t)&color)),float(np.min(D))
def save_solutions(t,hmin):
    import csv
    records=[]
    for p,z in vertices(t,hmin,True):
        lo=float(min(b for a,b in p)/scale);hi=float(max(b for a,b in p)/scale)
        A,H=[sum(x)/len(x) for x in zip(*p)]
        a=float((A-origin)/scale);h=float(H/scale)
        v=verify(t,a,h,z)
        assert v[0]==1464,(v,a,h,z)
        records.append([t,lo,hi,a,h,*v,*[' '.join(map(str,k)) for k in z]])
    records.sort(key=lambda a:-a[2])
    with open('real'+str(t)+'.csv','w',newline='') as f:
        csv.writer(f).writerows([['floor','h_inf','h_sup','example_L100','h','hits','min_D','Q','F','L']]+records)
    print('len',len(records),'first',records[:3])

if __name__=='__main__':
    save_solutions(40,19)
    save_solutions(35,25)
