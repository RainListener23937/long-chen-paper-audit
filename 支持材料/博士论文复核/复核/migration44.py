"""有整单位迁移时表 1 右列的分派上限。运行 python3 -B migration44.py。
首项放行，每项负载和每次迁移的量均为正整数。仅用标准库。
"""
from fractions import Fraction as F
from itertools import combinations
from functools import cache
from math import prod

TARGET=(10,12,13,13,15)
UNIT=10**10

# g(n)=n ln(n)。在 1..2 上用 atanh 正项级数和余项估计，先界住单位对数。
def logs(r):
    z=(r-1)/(r+1)
    lo=2*sum(z**(2*j+1)/(2*j+1) for j in range(16))
    return lo,lo+2*z**33/(33*(1-z*z))

def base(n):
    if not n:return 0
    j=n.bit_length()-1
    a,b=[UNIT*n*(j*u+v) for u,v in zip(logs(F(2)),logs(F(n,2**j)))]
    assert int(a)<=a<=b<=int(a)+2
    return int(a)
G=[base(n) for n in range(1+sum(TARGET))]

# G[n] <= UNIT*g(n) <= G[n]+2。故 UNIT*sum(v)*H(v) 落在 proxy(v)-10 与 proxy(v)+2 之间。
def proxy(v):
    return G[sum(v)]-sum(G[i] for i in v)
def gt(v,w):
    s,t=sum(v),sum(w)
    if t==0:return True
    d=t*proxy(v)-s*proxy(w)
    if d>10*t+2*s:return True
    if d< -2*t-10*s:return False
    # 区间不足以判定时，直接比较整数幂。
    return (s**s)**t*prod(x**x for x in w)**s>(t**t)**s*prod(x**x for x in v)**t

@cache
def solve(v):
    # 反向做一步分派，或反向做一个单位的两机转移。
    ans=0
    if not v[-1]:return 0
    for j in range(5):
        if j>0 and v[j-1]==v[j]:continue
        for i in range(min(v[0],v[j]-1),-1,-1):
            u=(i,)+v[:j]+v[j+1:]
            if gt(v,u):
                ans=max(ans,1+solve(u))
    # 把所有整数转移细分成逐单位转移。相等值只取该组最左节点减、最右节点加，始终保持有序。
    for i,j in combinations(range(5),2):
        if v[i] and (i==0 or v[i-1]!=v[i]) and (j==4 or v[j]!=v[j+1]):
            u=list(v)
            u[i]-=1
            u[j]+=1
            ans=max(ans,solve(tuple(u)))
    return ans

def run():
    ans=solve(TARGET)
    print('逆向可达状态数',solve.cache_info().currsize,'最大分派数',ans)
    assert ans==44
    # 不迁移也能达到这个上限。
    v=(0,)*5
    steps=[15]+[1]*40+[3,3,2]
    for load in steps:
        w=tuple(sorted((v[0]+load,)+v[1:]))
        assert gt(w,v)
        v=w
    assert len(steps)==ans and v==TARGET
    print('正向验证终值',v)

if __name__=='__main__':
    run()
