"""单机同批同时入队时，两图在共同凸评分下的比较。全为整数或分数运算。
用法  python3 -B profiles.py
"""
from fractions import Fraction as F
from itertools import combinations


def profile(n):
    # 每个基本向量前 t 项耗时为零，后 n-t 项均为 1/(n-t)。
    # 两个数组存的是放大 2(n-t) 倍后的前 k 项开工时刻之和。
    W,V=[],[]
    for t in range(n):
        W.append([])
        V.append([])
        for k in range(n+1):
            m=max(0,k-t)
            W[-1].append(m*(m-1))
            coeff=sorted((max(0,k-i)+max(0,k-(n+1-i)) for i in range(1,n+1)),reverse=True)
            V[-1].append(sum(coeff[:n-t]))
    segments=interior=points=zero=0
    for k in range(2,n+1):
        for j in range(1,k):
            # d=n*delta, x=k-d/(n-1)，只需核对 j<=x<=j+1 的区间。
            left=(k-j-1)*(n-1)
            right=(k-j)*(n-1)
            slope=[v[j+1]-v[j]for v in V]
            const=[(n-1)*(W[t][k]-V[t][j])-right*slope[t]for t in range(n)]
            for a,b in combinations(range(n),2):
                lo=max(n*a,left)
                hi=min(n*b,right)
                if lo>hi:
                    continue
                # 混合系数分别为 (n*b-d)/(n*(b-a))、(d-n*a)/(n*(b-a))。
                # 乘掉正分母后是整系数二次式 A*d*d+B*d+C。
                A=(n-a)*slope[b]-(n-b)*slope[a]
                B=(n-b)*(n*b*slope[a]-const[a])+(n-a)*(const[b]-n*a*slope[b])
                C=n*b*(n-b)*const[a]-n*a*(n-a)*const[b]
                v=min((A*lo+B)*lo+C,(A*hi+B)*hi+C)
                assert v>=0,(k,j,a,b,lo,hi,A,B,C)
                if lo==hi:
                    points+=1
                else:
                    segments+=1
                zero+=int(v==0)
                if A>0 and 2*A*lo < -B < 2*A*hi:
                    interior+=1
                    assert 4*A*C>=B*B,(k,j,a,b,lo,hi,A,B,C)
    print('有长度区间、单点、端点取零、另需查内点',segments,points,zero,interior)
    return segments,points,zero,interior


def numbers():
    # 取支持材料中图 6-3 的 outer.csv 三个 30 项外界，再向外取三位小数。
    TF,TL,TQ=F(127461,1000),F(124244,1000),F(115628,1000)
    delta=31*(1-2*TQ/(TF+TL))
    bound=F(30,29)*delta
    assert delta<F(252,100)
    print('时间给出的加权离散程度上界',delta,float(delta))
    for scale,yf,yl,yq in [(F(25,2),F(57,2),F(65,2),F(147,2)),(F(25,2),30,34,72),(F(66,5),31,35,72)]:
        gap=yq-F(yf+yl,2)
        needed=gap/F(scale)*F(29,30)
        limit=bound*scale
        assert gap>limit
        print('倍率上限、分差下限、等工作量时的分差上限、必有一批的相对工作量上界',
              float(scale),float(gap),float(limit),float(delta/needed))


if __name__=='__main__':
    profile(30)
    numbers()
