"""整表合并错位分段与分组对照，位标志见 C++ 代码。"""
from pathlib import Path
import numpy as np
from itertools import product
from learn import N,save
from unaligned import candidates as same
from check_groups import compare
from compare64 import samples
from simstats64 import train_screen

def masks(P,F):
    red,blue,black=P
    R=np.vstack([F,red]);L=red+blue-R;g=R-L
    ok=(g!=0).all(1);dr=(np.sign(g)==np.sign(g[-1])).all(1)
    changes=(np.diff(np.sign(g))!=0).sum(1)
    turns=ok&(changes==changes[-1])
    def smooth(x):
        scale=np.lcm.reduce(np.diff(x))//np.diff(x)
        h=np.diff(g)*scale
        a=(h**2).sum(1);b=(np.diff(h)**2).sum(1)
        def near(c):return (4*c>=3*c[-1])&(4*c<=5*c[-1])
        S=np.sign(np.c_[np.diff(np.diff(R)*scale),np.diff(np.diff(L)*scale)])
        eq=S==S[-1]
        return ((a<=a[-1])&(b<=b[-1]),near(a)&near(b),eq.all(1),(eq|(S[-1]==0)).all(1))
    o,no,es,ss=smooth(np.arange(8))
    m,nn,em,sm=smooth(np.array(N))
    dx=abs(R-red).max(1)
    filters=[ok|~ok,ok,turns,dr,o,m,o&turns,m&turns,o&dr,m&dr,no,nn,no&turns,nn&turns,
             es,ss,em,sm,dx<=1,dx<=2,dx<=3,es&dr,ss&dr,em&dr,sm&dr]
    orig=np.abs(red-blue)
    filters.extend([(np.sort(abs(g))==np.sort(orig)).all(1),(abs(g)==orig).all(1),
                    (R[:,:6]==red[:6]).all(1),(R[:,1::2]==red[1::2]).all(1)])
    names=['全部','无同分','无同分且交叉数相同','每档高低相同',
           '序号光滑','请求数光滑','序号光滑与交叉','请求数光滑与交叉','序号光滑与高低','请求数光滑与高低',
           '序号粗糙度上下25%','请求数粗糙度上下25%','序号粗糙度上下25%与交叉','请求数粗糙度上下25%与交叉',
           '序号转折符号','序号转折忽略原零','请求数转折符号','请求数转折忽略原零',
           '各格离原表1分内','各格离原表2分内','各格离原表3分内',
           '序号转折符号与高低','序号转折忽略原零与高低','请求数转折符号与高低','请求数转折忽略原零与高低',
           '保留原绝对差多重集','保留各档原绝对差','固定前六档','固定30、70、130、190']
    assert len(names)==len(filters) and all(t[-1] for t in filters)
    return {name:t[:-1]for name,t in zip(names,filters)}

def code(F):
    return F@np.array([194400000,12960000,810000,54000,3600,240,16,1],dtype=np.int64)

def shape_table(P,F,flags,den):
    V=masks(P,F)
    assert len(den)==len(V)
    return [[tag,int(n),*[int((t&z).sum())for z in flags.values()]]for (tag,t),n in zip(V.items(),den)]


def unpaired(P):
    """三点检验只对原图分组。固定训练档后不再重选。"""
    F,L,Q=P
    T=F+L
    rows=[]
    for keep,limit in product([False,True],[False,True]):
        sets=[]
        for i in range(0,8,2):
            r=range((F[i-1]+1 if i>0 else 0),min(F[i+1],Q[i]))
            def ok(f):
                l=T[i]-f if keep else L[i]
                return ((not keep) or (0<=l<min(Q[i],L[i+1])and (i==0 or L[i-1]<l)))and (not limit or abs(f-l)<=15)
            sets.append([int(f)for f in r if ok(f)])
        if not keep:sets[0]=[int(F[0])]
        Y=np.array(list(product(*sets)))
        Z=Y[:,1:]+2*((T[::2]-Y)[:,:3]if keep else L[:6:2])-81-94*np.arange(0,6,2)
        h=(abs(Z)<=1).all(1)
        rows.append(['固定红蓝合计'if keep else'固定蓝线',int(limit),' '.join(str(len(t))for t in sets),len(Y),int(h.sum())])
    return rows

def stats(P,folder,out):
    read=lambda s:np.loadtxt(folder/(s+'.csv'),np.int64,delimiter=',',skiprows=1)
    den=np.r_[np.loadtxt(folder/'denoms',np.int64),30720,256,240,14400]
    X=read('unlock'); Y=read('halves')
    U=X[:,:8]; V=Y[:,:8]
    for g in (U,V):
        assert (np.diff(code(g))>0).all()
        assert (np.abs(2*g-P[0]-P[1])<=15).all()
        assert (np.diff(g)>0).all() and (np.diff(P[0]+P[1]-g)>0).all()
    a=X[:,-1];b,c=Y[:,-2:].T
    # 按原始 30720 张逐表复核，不存在记录的表各位应全零。
    ref=list(samples(P))[1][1]
    lookup=lambda Z,j: {int(k):z for k,z in zip(code(Z[:,:8]),Z[:,j:]) if k in pool}
    vals=code(ref[:,0,:]);pool=set(vals)
    codes=lookup(Y,8)
    compare(ref,np.array([codes.get(k,[0,0])for k in vals]))
    codes=lookup(X,8)
    direct=np.array([codes.get(k,[0])[0] for k in vals])
    *_,all210,split=train_screen(ref)
    assert np.array_equal(all210,(direct&1)>0) and np.array_equal(split,(direct&2)>0)
    flags={'全段任一':a&1>0,'分段任一':a&2>0,'任一错两档分段':a&4>0,
           '固定配对分段':a&8>0,'固定配对全段':a&16>0,'全段与分段各有解':a&3==3}
    t=shape_table(P,U,flags,den)
    save(out,'八档分差扩展','限制 表数 '+' '.join(flags),t)
    flags={}
    for name,arr in [('整',b),('实',c),('任一',b|c)]:
        for label,mask in [('原方向',1),('反方向',8),('后四档拟合',64),('前四档拟合',512),('两向',9),('四向',585)]:
            for z,k in enumerate(('任一关系','含并列','唯一第一')):
                flags[name+label+k]=(arr&(mask<<z))>0


    # 其余 4:4 等分只可能用同档。补查 70 种分组，允许任一候选过关。
    other=same(*P)
    O=np.array(list(other),np.int64)
    codes=code(O)
    added=[]
    for mask,r in [(1,b),(2,c),(3,b|c)]:
        jx=(np.array(list(other.values()))&mask)>0
        ix=np.isin(codes,code(V[(r&585)>0]))
        added.append(shape_table(P,O,{'新增':jx&~ix},den))
    t=shape_table(P,V,flags,den)
    for j,row in enumerate(t):
        for val,tag in zip(added,['整','实','任一']):
            row.append(row[2+list(flags).index(tag+'四向任一关系')]+val[j][2])
    hdr='限制 表数 '+' '.join(flags)+' 整任意均分 实任意均分 两法任意均分'
    save(out,'四档整组重排',hdr,t)
    # 多个筛选的交集按整张表而非乘积算。
    uv,i,j=np.intersect1d(code(U),code(V),return_indices=True,assume_unique=True)
    assert (U[i]==V[j]).all()
    flags={'分段与整四向唯一':(a[i]&2>0)&(b[j]&2340>0),
           '分段与实四向唯一':(a[i]&2>0)&(c[j]&2340>0),
           '分段与任一四向唯一':(a[i]&2>0)&((b[j]|c[j])&2340>0),
           '全段及分段和整实同向唯一':(a[i]&3==3)&((b[j]&c[j])&2340>0)}
    t=shape_table(P,U[i],flags,den)
    save(out,'各检验重合','限制 表数 '+' '.join(flags),t)
    save(out,'三点范围','约束 分差上限15 各档可能数 表数 三处一分内',unpaired(P))
    print('扩大差值后，原表各检验交集',t[0])
    print('固定其余读数',unpaired(P))

if __name__=='__main__':
    import sys
    stats(np.loadtxt(sys.argv[1],np.int64),Path(sys.argv[2]),Path(sys.argv[3]))

