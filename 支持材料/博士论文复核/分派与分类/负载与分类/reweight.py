"""Python 3，标准库。重算两台机器的熵权分派，并用有理数区间证明所有比例拆分的方向。"""
from functools import lru_cache
from fractions import Fraction as Q
from math import log

A, B, D = (50, 60, 65), (2, 35, 40), (1, 22, 20)


def add(a, d, x=1):
    return tuple(u+x*v for u, v in zip(a, d))


def entropy(a, b):
    p = a/(a+b)
    return -p*log(p)-(1-p)*log(1-p)


def score(a, b, weights=None):
    resource = [entropy(u, v) for u, v in zip(a, b)]
    if weights is None:
        F = [1-h/log(2) for h in resource]
        weights = [f/sum(F) for f in F]
    la, lb = [sum(u*w for u,w in zip(row, weights)) for row in (a,b)]
    return entropy(la, lb), weights, (la, lb), resource


def demo():
    w0 = score(A, B)[1]
    print("每行依次为综合熵、沿用初始权重的综合熵、三项新权重、两台加权读数、三项分别的熵")
    for name,a,b in [('初态',A,B),('给 A',add(A,D),B),('给 B',A,add(B,D))]:
        h,w,l,r = score(a,b)
        print(name, *(f"{z:.8f}" for z in [h,score(a,b,w0)[0],*w,*l,*r]))
    for n in (1,2,5,50,1000):
        for rescore in (True,False):
            a,b=A,B
            for k in range(n):
                h,w,*_ = score(a,b)
                assert h > .20
                weight = None if rescore else w
                ha = score(add(a,D,1/n),b,weight)[0]
                hb = score(a,add(b,D,1/n),weight)[0]
                if rescore:
                    assert ha>h>hb
                    a = add(a,D,1/n)
                else:
                    assert hb>h>ha
                    b = add(b,D,1/n)
            print(n, '逐候选重算全投 A' if rescore else '当前步沿用旧权全投 B', f"实际终熵 {score(a,b)[0]:.8f}")


# 以下所有证书运算均使用有理数。log 的显示值仅用于 demo，绝不用于判断符号。
@lru_cache(None)
def series(z):
    """1<=z<=2。log z 的 atanh 级数，首 12 项与由几何级数给出的尾界。"""
    assert 1<=z<=2
    q = Q(z-1,z+1)
    s = 2*sum(q**k/k for k in range(1,24,2))
    return s, s+2*q**25/(25*(1-q*q))


@lru_cache(None)
def ln(z):
    assert z>0
    if z<1:
        lo,hi=ln(1/z)
        return -hi,-lo
    n=0
    while z>2:
        z/=2
        n+=1
    lo,hi=series(z)
    l2,h2=series(Q(2))
    # 先做有向舍入，避免后续分母过大
    m=10**13
    return Q((lo+n*l2)*m//1,m),-Q((-hi-n*h2)*m//1,m)


@lru_cache(None)
def F(a,b,side):
    """等于 (ln 2) 乘以原式区分度。公因子在权重及负载比中抵消。"""
    t=a+b
    return (a*ln(2*a/t)[side]+b*ln(2*b/t)[side])/t


def dot(u,v):
    return sum(a*b for a,b in zip(u,v))


def rectangle(i,j,n):
    al,ah = [add(A,D,Q(k,n)) for k in (i,i+1)]
    bl,bh = [add(B,D,Q(k,n)) for k in (j,j+1)]
    assert all(a>b>0 for a,b in zip(al,bh))
    fl=[F(a,b,0) for a,b in zip(al,bh)]
    fh=[F(a,b,1) for a,b in zip(ah,bl)]
    assert min(fl)>0
    # R=Y/X，X=F·a，Y=F·b。先上界 R，再从下界 b-Ra 得 X R_x 下界和 X R_y 上界。
    upper=dot(fh,bh)/dot(fl,al)
    rx=-upper*dot(fh,D)
    ry=dot(fh,D)
    for u,U,v,V,d in zip(al,ah,bl,bh,D):
        c=v-upper*U
        k=d*ln(u/V)[0]/(U+V)**2
        K=d*ln(U/v)[1]/(u+v)**2
        rx+=min(v*k*c,V*K*c)
        ry-=min(u*k*c,U*K*c)
    return upper,rx,ry


def certify():
    n=32
    cells=[rectangle(i,j,n) for i in range(n) for j in range(n-i)]
    maxr=max(row[0] for row in cells)
    minx=min(row[1] for row in cells)
    maxy=max(row[2] for row in cells)
    assert maxr<Q(175,1000) and minx>Q(53,100) and maxy<-Q(8,100)
    print("有理数证书",len(cells),"格，R < 0.175，X R_x > 0.53，X R_y < -0.08")
    print("格界汇总，以下仅作小数显示", *(f"{float(t):.9f}" for t in (maxr,minx,maxy)))


def controls():
    print('其他解读。依次为综合时也用列占比、极差归一化定权后加权原值')
    for a,b in [(A,B),(add(A,D),B),(A,add(B,D))]:
        _,w,_,_=score(a,b)
        p=[u/(u+v) for u,v in zip(a,b)]
        # 两台的各项用量次序相同，若按极差标准化，三列均为 (1,0)，等权
        assert all(u>v for u,v in zip(a,b))
        print(*(f'{v:.8f}' for v in [entropy(dot(w,p),1-dot(w,p)),entropy(sum(a),sum(b))]))


def family():
    print('极限组 n, H0, HA, HB, HA-HB。共同缩放因子不影响熵。')
    for n in (5,10,20,50,100,200,500):
        a=(2*n,n**4+n**3,n**4+n**3)
        b=(1,n**4,n**4)
        d=(1,n**3-1,n**3-1)
        h=score(a,b)[0]
        ha=score(add(a,d),b)[0]
        hb=score(a,add(b,d))[0]
        print(n, *(f"{z:.8f}" for z in [h,ha,hb,ha-hb]))


if __name__=='__main__':
    demo()
    certify()
    controls()
    family()
