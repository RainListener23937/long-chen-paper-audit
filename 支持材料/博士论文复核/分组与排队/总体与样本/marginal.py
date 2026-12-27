"""图 6-3。核验两个时间增量的比值界。无参数可做有理数核验。--search 另需要 SciPy。"""
import csv
from fractions import Fraction as F
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE / "读数" / "多机增量证书.csv"
OUTER = HERE.parents[1] / "曲线溯源" / "七档刻度" / "读数" / "outer.csv"
TESTS = [(70,100,160,190), (71,99,159,191)]


def rows(n):
    # 线性不等式写成右侧减左侧非负。元组为 (操作, i, j, 非零项)。
    for t in range(n):
        if t:
            yield "不减", t-1, t, [(t,1),(t-1,-1)]
        for i in range(1,t//2+1):
            yield "分拆", i, t-i, [(i,1),(t-i,1),(t,-1)]


def search(x,y,u,v):
    # 单独保存非零权重和达到同一比值的抽象序列。判定部分不信赖求解器。
    import numpy as np
    from scipy.optimize import linprog
    rules = list(rows(v))
    A = np.zeros((len(rules),v))
    for row,(_,_,_,pairs) in enumerate(rules):
        for idx,value in pairs:
            A[row,idx] -= value
    ref = np.zeros(v)
    ref[x:y] = 1
    obj = np.zeros(v)
    obj[u:v] = -1
    s = linprog(obj, A_ub=A, b_ub=np.zeros(len(rules)), A_eq=[ref], b_eq=[1], method="highs")
    assert s.success

    def rational(z):
        return F(float(z)).limit_denominator(10**7)

    for (label,i,j,_), weight in zip(rules,-s.ineqlin.marginals):
        if rational(weight):
            yield [x,label,i,j,str(rational(weight))]
    for t,value in enumerate(s.x):
        if not t or rational(value)!=rational(s.x[t-1]):
            yield [x,"取值",t,t,str(rational(value))]


def proof(x,y,u,v,cert):
    changes, q = {}, [F(0)]*v
    defs = {(tag,i,j): terms for tag,i,j,terms in rows(v)}
    used = 0
    for key,label,i,j,z in cert:
        if int(key)!=x:
            continue
        i,j,z=int(i),int(j),F(z)
        if label=="取值":
            assert 0 <= i == j < v and i not in changes
            changes[i]=z
        else:
            assert z>0
            for idx,value in defs[label,i,j]:
                q[idx]+=z*value
            used+=1
    assert 0 in changes
    b=[]
    for t in range(v):
        if t in changes:
            current=changes[t]
        b.append(current)
    assert all(s>=0 for s in b)
    for terms in defs.values():
        assert sum(b[t]*a for t,a in terms)>=0
    assert sum(b[x:y])==1
    # 等式右侧的分母为 1。逐项核对子式每个系数。
    r=sum(b[u:v])
    for t,coef in enumerate(q):
        assert coef==r*int(x<=t<y)-int(u<=t<v), (t,coef)
    print((x,y,u,v),used,"条不等式，精确上界",r,"约",float(r))
    return r


def main():
    src = DATA
    if len(sys.argv)>1 and sys.argv[1]=="--search":
        src=Path(sys.argv[2]) if len(sys.argv)>2 else DATA
        with src.open("w",newline="",encoding="utf-8-sig") as f:
            o=csv.writer(f)
            o.writerow(["较早段起点","类型","i","j","权重或数值"])
            for args in TESTS:
                o.writerows(search(*args))
    elif len(sys.argv)>1:
        src=Path(sys.argv[1])
    with src.open(encoding="utf-8-sig") as f:
        cert=list(csv.reader(f))[1:]
    assert set(int(r[0]) for r in cert)=={70,71}
    with OUTER.open(encoding="utf-8-sig") as f:
        vv={(s,int(n)):(F(lo),F(hi)) for s,n,lo,hi in list(csv.reader(f))[1:]}
    for args in TESTS:
        r=proof(*args,cert)
        x,y,u,v=args
        # 较短纸笔证明。每个较后段下标 t，以和为 x+y-1 或 t 的两项配对。
        simple=sum(F(6,3*(y-x)-max(0,t-x-y+1)) for t in range(u,v))
        print("短证上界",float(simple))
        assert r<=simple
        for s in ("T1","T2"):
            early=vv[s,100][1]-vv[s,70][0]
            late=vv[s,190][0]-vv[s,160][1]
            e=(late-r*early)/(2+2*r)
            assert e>0
            print(s,"增量比下界、四点外界至少加宽",float(late/early),float(e))
            if x==71:
                # 两段最不利的横坐标组合包含所有独立 ±1 选择。
                assert all(u<=i and j<=v and k<=x and y<=l for i in (159,160,161)
                           for j in (189,190,191) for k in (69,70,71) for l in (99,100,101))


def mixture():
    # 4 台空机，全部同刻到达，服务时间以 1/80 概率为 1，否则为 0。
    # 第 j+1 个请求的等待恰为此前非零项数整除 4。
    from math import comb
    p = F(1,80)
    b = [p+sum((i//4)*comb(j,i)*p**i*(1-p)**(j-i) for i in range(4,j+1))
         for j in range(190)]
    p0,r0=sum(b[70:100]),sum(b[160:190])
    eps=F(1,10**6)
    # 将所有 0 时长改为 eps，前 j 项对每台设备最早空出时刻的改变量不超过 j*eps。
    lo=r0/(p0+sum(j+1 for j in range(70,100))*eps)
    print("二点分布校验", float(p0), float(r0), float(r0/p0), "正时长下界", float(lo))
    assert lo>5


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("请勿关闭断言")
    main()
    mixture()

