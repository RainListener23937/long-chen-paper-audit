"""四对给出三参数最小最大误差的精确解。只用左区六档整数值。"""
from fractions import Fraction as F
from math import gcd
from itertools import combinations
from exact import arrays,choices

def det(M):
    if len(M)==1:return M[0][0]
    return sum((-1)**j*a*det([row[:j]+row[j+1:]for row in M[1:]])for j,a in enumerate(M[0]))
def kernel(M):
    r=[(-1)**j*det(M[:j]+M[j+1:])for j in range(len(M))]
    g=gcd(*r)
    if not g:return []
    if next(v for v in r if v)<0:g=-g
    r=[j//g for j in r]
    assert all(sum(x*y for x,y in zip(col,r))==0 for col in zip(*M))
    return r

def matrices(n,lag):
    t=abs(lag)
    return [[1,i]+([n[i+t]-n[i]]if t else [])for i in range(len(n)-t)]
def calc(N,V,rule):
    assert len(N)==6 and abs(rule[2])==2
    z,d=arrays(N,V,rule)
    M=matrices(N,2)
    r=kernel(M)
    assert len(r)==4 and all(r)
    a=F(sum(x*y for x,y in zip(r,z)),sum(map(abs,r)))
    residual=[a if j>0 else -a for j in r]
    rhs=[v-e for v,e in zip(z,residual)]
    # 每个分量非零，等号时四个残差均被固定。任取三行唯一给出系数。
    B=M[:3]
    abc=tuple(F(det([row[:j]+[w]+row[j+1:]for row,w in zip(B,rhs)]),det(B))for j in range(3))
    assert [sum(a*b for a,b in zip(row,abc))for row in M]==rhs
    return abs(a),rule,*abc,tuple(residual)

def lower_bounds(n,V):
    # 为每个竞争配法给出足以淘汰它的一条必要条件，无需主张对方可达到该界。
    ws={}
    for lag in range(3):
        M=matrices(n,lag)
        ws[lag]=[]
        for pos in combinations(range(len(M)),len(M[0])+1):
            vec=kernel([M[i]for i in pos])
            if vec:
                w=[0]*len(M)
                for i,v in zip(pos,vec):w[i]=v
                ws[lag].append(w)
    rows=[]
    for rule in choices():
        z,_=arrays(n,V,rule)
        u,w=max((F(abs(sum(a*b for a,b in zip(w,z))),sum(map(abs,w))),w)for w in ws[abs(rule[2])])
        rows.append((u,rule,tuple(w),tuple(z),u/(rule[3]+abs(rule[4]))))
    return rows

def winner(n,V):
    rows=lower_bounds(n,V)
    assert len(rows)==210
    best=min(rows)
    result=calc(n,V,best[1])
    u,rule,w,z,q=best
    assert result[0]==u
    rivals=[r for r in rows if r[1]!=rule]
    print('未归一的最小误差及其余配法下界',u,min(v[0]for v in rivals))
    print('归一后',q,min(r[-1]for r in rivals))
    assert u<min(r[0]for r in rivals) and q<min(r[-1] for r in rivals)
    return result,sorted(rows)
