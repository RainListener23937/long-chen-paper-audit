"""不增评分可以跳跃。按 30 项和每批 delta<=2.54 核对阈值计数界。"""
from fractions import Fraction as F
from itertools import product


def verify():
    n=30
    D=F(254,100)
    # p_t 是前 t 项为零、后 n-t 项均分 1 的基本向量。
    # 固定总量 1 且 delta<=D 的所有极点。
    vertices=[[(i,F(1))] for i in range(3)]
    vertices.extend([(i,(j-D)/(j-i)),(j,(D-i)/(j-i))] for i,j in product(range(3),range(3,n)))
    assert len(vertices)==84
    for v in vertices:
        assert sum(c for i,c in v)==1 and sum(i*c for i,c in v)<=D
    # U(r) 为最大的 r 项总和。若两端各取若干项的总项数 r 超过 n，
    # 重叠部分至多为最大的 r-n 项，故总和至多 1+U(r-n)。
    def u(r,t):
        if r>n:
            return 1+u(r-n,t)
        return min(F(1),F(r,n-t))
    U=[[sum(c*u(r,t) for t,c in v) for v in vertices] for r in range(2*n+1)]
    L=[[1-x for x in U[n-s]]for s in range(n)]
    # 先让每个必要条件各挑最有利的极点，这样只会放宽判据。
    def max_k(r,m):
        return max(s+1 for s in range(n)if any(a>=m*b for a,b in zip(U[r],L[s])))
    K=[max_k(r,1)for r in range(n+1)]
    H=[max_k(r,2)for r in range(2*n+1)]
    out=[]
    for a,b in product(range(1,n+1),repeat=2):
        k=min(K[a],K[b],H[a+b])
        out.append((4*k-3*a-2*b,a,b,k))
    print('极点、阈值对、4k−3a−2b 最大上界',len(vertices),len(out),max(out)[0])
    print('上界取等的候选',[(a,b,k)for w,a,b,k in out if w==11])
    assert max(out)[0]==11
    print('式 (4-28) 的原始总分须满足 4Q−3F−2L≤11')
    gap=4*F(147,2)-3*F(57,2)-2*F(65,2)
    assert gap>11*F(25,2)
    print('图上差值下界、倍率上限给出的上界',float(gap),float(11*F(25,2)))

if __name__=='__main__':
    verify()
