"""图 6-4 逐条消元。整数条件核验与全表筛选共用消元式。"""
from itertools import combinations, product
from functools import reduce
from fractions import Fraction as Q
from math import gcd,ceil,floor
from pathlib import Path
import csv
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
N=(7,30,50,70,110,130,160,190)
LAB=('F','L','Q')
ORIGINAL=(0,1,2,1,2)


def dot(x,y):
    return sum(a*b for a,b in zip(x,y))


def det(A):
    if not A:
        return 1
    return sum((-1)**j*A[0][j]*det([row[:j]+row[j+1:] for row in A[1:]]) for j in range(len(A)))


def design(d,extra=''):
    i=tuple(range(8-d))
    D=[(1,)*len(i),i]
    if d:
        D.append(tuple(N[j+d]-N[j] for j in i))
    if extra=='n':
        D.append(tuple(N[j] for j in i))
    if extra=='square':
        D.append(tuple(j*j for j in i))
    return D


def circuits(D):
    """对每组 r+1 列，取有符号余子式并约到互素。D 有 r 个线性无关的行。"""
    m=len(D[0])
    seen=set()
    for idx in combinations(range(m),len(D)+1):
        u=[0]*m
        for k,j in enumerate(idx):
            u[j]=(-1)**k*det([[row[t] for t in idx if t!=j] for row in D])
        g=reduce(gcd,u)
        if not g:
            continue
        if next(k for k in u if k)<0:
            g=-g
        w=tuple(v//g for v in u)
        assert all(dot(w,row)==0 for row in D)
        seen.add(w)
    assert seen
    return sorted(seen)


def encoded(P):
    out=[' '.join(map(str,row)) for row in P]
    for t in range(3):
        rows=circuits(design(t))
        out.append(str(len(rows)))
        for row in rows:
            out.append(' '.join(map(str,row+(0,)*t)))
    return ('\n'.join(out)+'\n').encode()


def components(P,x,y,t):
    m=len(P[0])-abs(t)
    X=P[x][max(t,0):][:m]
    Y=P[y][max(-t,0):][:m]
    return X,Y


def vals(P,rule):
    x,y,t,p,q=rule
    X,Y=components(P,x,y,t)
    return tuple(p*a+q*b for a,b in zip(X,Y))


def target(d,end,extra=''):
    return [row[:end-d] for row in design(d,extra)]


def distance(rows,z):
    return max(Q(abs(dot(r,z)),sum(map(abs,r))) for r in rows)


def rules():
    for x,y in combinations(range(3),2):
        for t,p,q in product(range(-2,3),range(1,9),range(-8,9)):
            if q and gcd(p,abs(q))==1:
                yield x,y,t,p,q


def standard(c):
    p,q=c[-2],abs(c[-1])
    return min(p,q)==1 and max(p,q)<=4


def scan(P):
    front=len(P[0])
    rows=[circuits(target(d,front)) for d in range(3)]
    broad=sorted((distance(rows[abs(c[2])],vals(P,c)),c) for c in rules())
    small=[r for r in broad if standard(r[1])]
    assert (len(small),len(broad))==(210,1290)
    return small,broad


def minimax4(z):
    # 取唯一满秩 4 列，第四行是达到下界时的同绝对值残差符号，可整体反号。
    M=target(2,6)+[(1,-1,-1,1)]
    assert circuits(M[:3])==[(20,-17,-26,23)] and len(z)==4
    return tuple(Q(det([z if i==j else r for i,r in enumerate(M)]),det(M)) for j in range(4))


def line(coef,i):
    a,b,c=coef[:3]
    return a+b*i+c*(N[i+2]-N[i])


def check_grid(P,c,tol):
    # 截距整数，档位斜率与请求数差系数均为十分之一的整倍数。
    d=abs(c[2])
    z=vals(P,c)
    gap=[N[j+d]-N[j] for j in range(len(z))]
    if d:
        y=10*(z[0]-2*z[1]+z[2])
        w=gap[0]-2*gap[1]+gap[2]
        assert w>0
        moves=range(ceil(Q(y-4*tol,w)),floor(Q(y+4*tol,w))+1)
    else:
        moves=[0]
    for h in moves:
        zz=[10*a-h*b for a,b in zip(z,gap)]
        for k in range(ceil(Q(zz[0]-tol,10)),floor(Q(zz[0]+tol,10))+1):
            lo=max(ceil(Q(v-10*k-tol,i)) for i,v in enumerate(zz) if i)
            hi=min(floor(Q(v-10*k+tol,i)) for i,v in enumerate(zz) if i)
            for b in range(lo,hi+1):
                yield c,k,Q(b,10),Q(h,10)


def cap(D,X,Y):
    # 消去 Y 和三项趋势。任何 pX+qY 若最大误差不超过半分，p 须满足此上界。
    ans=[(Q(sum(map(abs,r)),2*abs(dot(r,X))),r) for r in circuits(D+[Y]) if dot(r,X)]
    assert ans
    return min(ans)


def unique(P,extra='',dmax=2):
    report=[];solutions=[]
    for x,y in combinations(range(3),2):
        for t in range(-dmax,dmax+1):
            X,Y=components(P,x,y,t)
            D=target(abs(t),len(P[0]),extra)
            (a,r),(b,s)=cap(D,X,Y),cap(D,Y,X)
            checks=circuits(D)
            ok=[]
            for p,q in product(range(1,floor(a)+1),range(-floor(b),floor(b)+1)):
                if not q:
                    continue
                key=x,y,t,p,q
                v=distance(checks,vals(P,key))
                if v<=Q(1,2):
                    ok.append((p,q))
                    solutions.append(key)
            report.append([len(P[0]),extra or '基本',LAB[x],LAB[y],t,a,' '.join(map(str,r)),
                           b,' '.join(map(str,s)),str(ok)])
    assert solutions==[ORIGINAL]
    return report


def save(path,header,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as out:
        wr=csv.writer(out)
        wr.writerow(header.split())
        wr.writerows(rows)


def audit(P,out):
    K=[row[:6] for row in P]
    small,broad=scan(K)
    assert small[0]==(Q(29,86),ORIGINAL) and small[1][0]==Q(37,43)
    rule=small[0][1]
    coef=minimax4(vals(K,rule))
    short=[v for c in rules() if standard(c) for v in check_grid(K,c,5)]
    assert short==[(rule,76,Q(938,10),Q(1,10))]
    # 在只提供前六档分数的步骤确定两式；请求数位置由原图读取。
    pred=[[N[i+2],K[1][i],line(coef,i)-2*K[1][i],line(short[0][1:],i)-2*K[1][i]] for i in (4,5)]
    save(out/'仅用前六档.csv','请求数 蓝分 预测_最小最大误差 预测_一位小数系数',pred)
    assert [(round(a),round(b)) for _,_,a,b in pred]==[(184,184),(205,205)]
    assert max(abs(a-P[0][j+6])+abs(coef[2]) for j,(_,_,a,b) in enumerate(pred))<Q(1,2)
    ranking=[]
    for h in (6,7,8):
        for items in scan([row[:h] for row in P]):
            for rank,(e,key) in enumerate(items,1):
                x,y,t,p,q=key
                ranking.append([h,len(items),rank,LAB[x],LAB[y],t,p,q,e])
    save(out/'配法排序.csv','可见档数 配法数 名次 第一行 第二行 错位 系数1 系数2 最小最大绝对误差',ranking)
    traces=[]
    for _,key in broad[:3]+[small[1]]:
        k=minimax4(vals(K,key))
        z=vals(P,key)
        e=[o-line(k,i) for i,o in enumerate(z)]
        traces.append([str(key),*k[:3],*e])
        if key==ORIGINAL:
            assert [t*86 for t in e]==[-29,29,29,-29,13,27]
    save(out/'四对选线.csv','配法 截距 档号 请求数差 e0 e1 e2 e3 e4 e5',traces)
    bounds=unique([row[:7] for row in P])+unique(P,dmax=3)+unique(P,'n')+unique(P,'square')
    save(out/'无界整数消元.csv','档数 扩展 第一行 第二行 错位 p上界 消第二行向量 q绝对值上界 消第一行向量 可行权重',bounds)
    print('前六档',small[:2],'扩展后',broad[:3])
    print('最优实系数及第一项残差',coef,'简式',short)
    print('预测',pred,'权重上限逐一核验完成')


def compare(P,out):
    import numpy as np
    from tables import masks
    import io
    # 29 个子集的分母在上级 run.py 重算。全部 777600000 张的分母在 sweep.cpp 也独立核对。
    with (HERE.parent/'读数'/'八档分差扩展.csv').open(encoding='utf-8-sig') as f:
        denom={a[0]:int(a[1]) for a in list(csv.reader(f))[1:]}
    assert denom['全部']==777600000
    with TemporaryDirectory() as tmp:
        exe=Path(tmp)/'sweep'
        sp.run(['c++','-std=c++17','-O3',str(HERE/'sweep.cpp'),'-o',str(exe)],check=True)
        b=sp.check_output([str(exe)],input=encoded(P))
        data=np.loadtxt(io.BytesIO(b),delimiter=',',dtype=np.int64)
    sums={s:np.zeros(12,dtype=np.int64)for s in denom}
    split=[]
    for j in range(0,len(data),30000):
        X=data[j:j+30000,:8]
        flags=data[j:j+30000,8]
        bits=(flags[:,None]&(1<<np.arange(12))>0).astype(np.int64)
        choose=masks(np.array(P),X)
        for name,mask in choose.items():
            sums[name]+=bits[mask].sum(axis=0)
        for row,f in zip(X[choose['固定前六档']],flags[choose['固定前六档']]):
            split.append([*row,*map(int,(f&(1<<np.arange(12)))>0)])
    titles=' '.join(u+v for u in ['210种','1290种','固定红蓝']
                    for v in ['不超过半分','小于半分','不超过0.4','不超过29除86'])
    save(out/'全体对照.csv','条件 表数 '+titles,[[s,denom[s],*sums[s]] for s in denom])
    save(out/'前六档不变.csv','红7 红30 红50 红70 红110 红130 红160 红190 '+titles,split)
    print('对照',sums['全部'])
    assert list(sums['全部'][3::4])==[240644,287534,26496]
    assert (sums['固定前六档'][3::4]==1).all()
    assert len(split)==4
    # 逐表另验前六档不变的全部尾部，含未通过初筛者。
    F,L,Q0=P
    direct=[]
    for a,b in product(*(range(max(0,F[i]+L[i]-Q0[i]+1,ceil(Q(F[i]+L[i]-15,2))),
                                  min(Q0[i]-1,F[i]+L[i],floor(Q(F[i]+L[i]+15,2)))+1)
                        for i in [6,7])):
        R=F[:6]+[a,b]
        tab=[R,[i+j-k for i,j,k in zip(F,L,R)],Q0]
        best=min(distance(cached[abs(c[2])],vals(tab,c)) for c in choices)
        direct.append((a,b,best))
    assert len(direct)==240
    assert [(a,b) for a,b,e in direct if e<=Q(29,86)]==[(184,205)]
    save(out/'两档穷举.csv','红160 红190 任意1290配法最小最大误差',direct)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('需要开启断言')
    sys.path.insert(0,str(HERE.parent))
    base=HERE.parents[2]
    sys.path.append(str(base/'曲线溯源'/'满意度'))
    sys.path.append(str(base/'复核'))
    from compare64 import inputs
    n,P=inputs(base/'复核'/'读数')
    assert tuple(n)==N
    P=P.tolist()
    out=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'读数'
    out.mkdir(parents=True,exist_ok=True)
    audit(P,out)
    choices=list(rules())
    cached=[circuits(design(t)) for t in range(3)]
    compare(P,out)

