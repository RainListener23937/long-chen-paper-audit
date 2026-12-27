"""图6-4。固定合计、改变红蓝分配，再对每一种分配搜索两条曲线的错位抵消。
运行 python3 -B compare64.py 读数 新目录。仅需 NumPy。设定及限制见同目录说明。
"""
import itertools as it
from fractions import Fraction
from pathlib import Path
import numpy as np
import sys, csv
NAMES=('FCFS','LCFS','QoSbased')

def inputs(src):
    with (src/'图6-4全线候选.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.reader(f))
    v={s[0]:np.array(s[1:9],int) for s in rows[1:]}
    return np.array(rows[0][1:9],int),np.array([v[i] for i in NAMES])

def samples(P):
    F,L,Q=P
    signs=1-2*np.array(list(it.product([0,1],repeat=len(Q))))
    def rows(f,l):
        f,l=np.broadcast_arrays(f,l)
        return np.stack([f,l,np.broadcast_to(Q,f.shape)],1)
    def valid(r):
        return (np.diff(r,axis=-1)>0).all((1,2))&(r>=0).all((1,2))&(r[:,:2]<Q).all((1,2))
    f=np.where(signs>0,F,L)
    a=rows(f,F+L-f)
    assert valid(a).all()
    yield '逐列互换',a
    s,d=F+L,F-L
    parts=[]
    for t in sorted(set(it.permutations(abs(d)))):
        t=np.array(t)
        if np.any((s+t)%2):continue
        b=signs*t
        r=rows((s+b)//2,(s-b)//2)
        parts.append(r[valid(r)])
    z=np.concatenate(parts)
    assert np.sum((z==P).all((1,2)))==1
    yield '重排绝对差及方向',z
    yield '重排绝对差且保留方向',z[(np.sign(z[:,0]-z[:,1])==np.sign(d)).all(1)]
    for i,line in enumerate((F,L)):
        x=np.array(sorted(set(it.permutations(np.diff(line)))))
        y=np.pad(x.cumsum(1),((0,0),(1,0)))+line[0]
        b=rows(y,L) if i==0 else rows(F,y)
        yield '重排'+NAMES[i]+'的增量',b
        yield '重排'+NAMES[i]+'的增量且均低于黑线',b[valid(b)]

def trend_terms(x):
    m=len(x)
    s=x.sum(); t=x@x; d=m*t-s*s
    H=d*np.eye(m,dtype=np.int64)-t+s*(x[:,None]+x)-m*np.outer(x,x)
    assert np.all(H@H==d*H) and np.all(H@x==0)
    return H,int(m*d)

def compare(u,v,x):
    # 组合 w*u ± (1-w)*v。正负均可择，故交叉项以 -abs(c) 计。
    H,g=trend_terms(x)
    U=u@H;V=v@H
    a=(U*u).sum(1);b=(V*v).sum(1);c=(U*v).sum(1)
    w=b+abs(c); den=a+b+2*abs(c)
    if x[-1]>9:
        num=a.astype(float)*b-c.astype(float)*c
    else:
        assert max(a.max(),b.max())<2**31
        num=a*b-c*c
    err=num/(g*np.maximum(1,den))
    return err,(a,b,c,g,w,den)

def exact(T,j):
    a,b,c,g,_,_ = T
    A,B,C=int(a[j]),int(b[j]),int(c[j])
    return Fraction(A*B-C*C,g*max(1,A+B+2*abs(C)))

def windows(n,first,lo,allwin,actual):
    for p,q in it.combinations(range(3),2):
        for m in range(lo,len(n)-first+1):
            for i,j in it.product(range(first,len(n)-m+1),repeat=2):
                if not allwin and (min(i,j)!=first or max(i,j)+m!=len(n)):continue
                choices=[np.arange(m)]
                if actual:choices.extend([n[i:i+m],n[j:j+m]])
                for x in choices:yield (p,q,i,j,m),x

def metric(P,n,spec):
    desc,first,lo,allwin,actual=spec
    best=float('inf');arg=None; trials=[]
    for v,x in windows(n,first,lo,allwin,actual):
        p,q,i,j,m=v
        err,T=compare(P[None,p,i:i+m],P[None,q,j:j+m],x)
        rat=exact(T,0)
        trials.append((float(err[0]),v,x,T,rat))
        if rat<best:
            arg=(v,x,T)
            best=rat
    (p,q,i,j,m),x,T=arg
    a,b,c,g,w,den=T
    fw=Fraction(int(w[0]),int(max(den[0],1)))
    print(desc,len(trials),NAMES[p],i,NAMES[q],j,m,x,'权重',fw,(-1 if c[0]>0 else 1)*(1-fw),'均方',best,'均方根',float(best)**.5)
    return best,trials

def check(P,B,tests):
    optimum,trials=tests
    z=np.full(len(B),np.inf);exactly=np.zeros(len(B),bool)
    ref=float(optimum)
    for _,(p,q,i,j,m),x,_,_ in trials:
        err,T=compare(B[:,p,i:i+m],B[:,q,j:j+m],x)
        for k in np.flatnonzero(abs(err-ref)<1e-8):
            e=exact(T,k)
            if e==optimum:exactly[k]=True
            err[k]=ref+np.sign(float(e-optimum))*1e-10
        z=np.minimum(err,z)
    less=int(np.sum(z<ref))
    same=int(np.sum(exactly&(z>=ref)))
    n=int(np.sum(z<=ref))
    assert n==less+same and n>=1
    return [len(B),less,same,n,f'{np.sqrt(np.median(z)):.7f}']

def export(out,name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerows(rows)

def main(src,out):
    out.mkdir(exist_ok=True,parents=True)
    n,P=inputs(src)
    assert len(n)==8 and (P[0,2:]+2*P[1,:6]).tolist()==[80,174,270,363,456,551]
    cases=list(samples(P))
    rows=[['搜索','对照','对照排列总数','严格更低','并列','不高于原图','对照误差中位数']]
    curve=[['搜索','甲','甲起点','乙','乙起点','长度','线性坐标','甲权重','乙权重','最小均方根']]
    for spec in [('两端最大重叠',0,6,False,False),('任取连续六至八档',0,6,True,False),
                 ('再允许按任一边的请求数拟合',0,6,True,True),('去首档并取连续五至七档',1,5,True,False)]:
        opt=metric(P,n,spec)
        for r,(p,q,i,j,m),x,T,rat in opt[1]:
            _,_,c,_,w,den=T
            fw=Fraction(int(w[0]),int(max(den[0],1)))
            curve.append([spec[0],NAMES[p],n[i],NAMES[q],n[j],m,' '.join(map(str,x)),str(fw),str((-1 if c[0]>0 else 1)*(1-fw)),f'{float(rat)**.5:.9f}'])
        for label,B in cases:
            vals=check(P,B,opt)
            print(label,*vals); rows.append([spec[0],label,*vals])
    export(out,'图6-4重排对照',rows);export(out,'图6-4连续配对',curve)

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
