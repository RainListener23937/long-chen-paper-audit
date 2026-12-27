"""图 6-4 重排表的分段检验。每个区间以前面 m−2 对拟合，尾两对核对。
先用全部点可达的误差预筛，再用有理数比较，允许任意权重。"""
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import sys
from compare64 import inputs, samples, windows, export, compare
from simstats64 import train_screen


def errors(data):
    """返回训练直线在全部点上的残差乘以整数 h。"""
    m = data.shape[1]-2
    i = np.arange(m)
    s, t = i.sum(), i@i
    h = m*t-s*s
    y = data[:,:m]
    a = t*y.sum(1)-s*(y@i)
    b = m*(y@i)-s*y.sum(1)
    z = h*data-a[:,None]-b[:,None]*np.arange(m+2)
    assert (z[:,:m].sum(1)==0).all() and ((z[:,:m]@i)==0).all()
    return int(h),z


def feasible(u,v,h,sign):
    # 合成为 w*u+(1-w)*sign*v，绝对权重之和为 1。训练和外推都用同一个 w。
    y = [int(x)*sign for x in v]
    x = [int(r)-k for r,k in zip(u,y)]
    lo,hi = F(0),F(1)
    for a,b in zip(x[-2:],y[-2:]):
        if not a:
            if 3*abs(b)>2*h:
                return (False,)*3
        else:
            low,high=sorted((F(-2*h-3*b,3*a),F(2*h-3*b,3*a)))
            lo,hi=max(lo,low),min(hi,high)
    if lo>hi:
        return (False,)*3
    # 训练残差平方和为 (A*w²+2B*w+C)/h²。可行范围内的最小点取在顶点或边界。
    a=sum(r*r for r in x[:-2])
    b=sum(r*s for r,s in zip(x[:-2],y[:-2]))
    c=sum(s*s for s in y[:-2])
    best=min(hi,max(lo,F(-b,a) if a else lo))
    def accepts(w):
        p,q=w.numerator,w.denominator
        return 24*(a*p*p+2*b*p*q+c*q*q) <= (len(x)-2)*h*h*q*q
    if not accepts(best):
        return (False,)*3
    def nearest(weights):
        left=max((w for w in weights if w<=best),default=None)
        right=min((w for w in weights if w>=best),default=None)
        return any(w is not None and lo<=w<=hi and accepts(w) for w in (left,right))
    return nearest(small),nearest(wide),True


small=sorted({F(i,i+j) for i in range(1,5) for j in range(1,5) if min(i,j)==1})
wide=sorted({F(i,i+j) for i in range(1,9) for j in range(1,9)})


def search(n,Y):
    result=np.zeros((len(Y),3,3),bool)
    for (p,q,i,j,m),coord in windows(n,0,6,True,False):
        U,V=Y[:,p,i:i+m],Y[:,q,j:j+m]
        # 全部点重拟合一定不会比训练用的线差。若训练与末两项同时过关，
        # 全部点的最优均方误差至多 ((m-2)/24+8/9)/m。用整数交叉相乘预筛。
        _,(a,b,c,g,_,den)=compare(U,V,coord)
        assert 72*m*int(a.max())*int(b.max()) < 2**63
        ids=np.flatnonzero(72*m*(a*b-c*c) <= (3*(m-2)+64)*g*den)
        if not len(ids): continue
        full=min(i,j)==0 and max(i,j)+m==8
        for rev in (0,1):
            step=-1 if rev else 1
            h,x=errors(U[ids,::step])
            _,y=errors(V[ids,::step])
            checked=np.array([[feasible(u,v,h,s) for s in (1,-1)] for u,v in zip(x,y)]).any(axis=1)
            result[ids,2] |= checked
            if not rev:
                result[ids,1] |= checked
                if full: result[ids,0] |= checked
    assert (result[:,:-1]<=result[:,1:]).all() and (result[:,:,:-1]<=result[:,:,1:]).all()
    return result


def main(src,out):
    n,P=inputs(src)
    rows=[['对照','表数','前六档筛选','前六档第一且过末两对','全图210种任一',
           '最大重叠210种','最大重叠1290种','最大重叠实权重',
           '任取区间小整数','任取区间扩大整数','任取区间实权重',
           '也可留开头两对小整数','也可留开头两对扩大整数','也可留开头两对实权重']]
    keep=[['搜索','红线','蓝线']]
    for name,Y in samples(P):
        if '且均低于' in name: continue
        a,b,_,d,e=train_screen(Y)
        result=search(n,Y)
        assert np.array_equal(e,result[:,0,0])
        if name=='重排绝对差及方向':
            assert len(Y)==30720 and len(np.unique(Y.reshape(len(Y),-1),axis=0))==30720
            assert np.array_equal(Y[:,0]+Y[:,1],np.broadcast_to(P[0]+P[1],Y[:,0].shape))
            j=np.flatnonzero(e)
            assert len(j)==2
            assert all((Y[t]==P).all() or (Y[t]==P[[1,0,2]]).all() for t in j)
            for i0,label in [(0,'最大重叠'),(1,'任取区间'),(2,'允许从尾部拟合')]:
                for t in np.flatnonzero(result[:,i0,2]):
                    keep.append([label,*[' '.join(map(str,line)) for line in Y[t,:2]]])
        row=[name,len(Y),int(a.sum()),int((a&b).sum()),int(d.sum()),*map(int,result.sum(0).ravel())]
        print(*row,flush=True)
        rows.append(row)
    export(out,'图6-4分段重排',rows)
    export(out,'图6-4分段过关表',keep)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
