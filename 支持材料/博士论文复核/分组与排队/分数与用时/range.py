"""同时提交下，期限和服务时长的跨度。精确整数多项式核对。"""
from fractions import Fraction as F
from functools import lru_cache


@lru_cache(None)
def H(n,m,t):
    # sum_{i=0}^{n-1} t^floor(i/m)
    a,r=divmod(n,m)
    if t==1:return F(n)
    p=t**a
    return m*(1-p)/(1-t)+r*p


def check(m,k,upper,lower):
    # 图 6-4 若 Y_L(7)<=upper、Y_Q(160)>=lower，要有
    # upper H(160,m,t)-lower H(7,m,t^k)>=0。逐个二分子区间检验相反不等式。
    def split(a,b,depth=0):
        if upper*H(160,m,b)<lower*H(7,m,a**k):
            return 1,depth
        assert depth<45,(m,k,upper,lower)
        middle=(a+b)/2
        left=split(a,middle,depth+1)
        right=split(middle,b,depth+1)
        return left[0]+right[0],max(left[1],right[1])
    return split(F(0),F(1))


if __name__=='__main__':
    for upper,lower,k in [(F(25,2),303,(31,39,51,71,107,322)),(F(66,5),302,(26,31,37,47,57,100))]:
        assert lower/upper>F(160,7)
        print('7 项蓝线上限、160 项黑线下限、比值',float(upper),lower,float(lower/upper))
        print('机器数、排除的跨度上限、区间数、最大二分深度')
        for m,x in enumerate(k,1):
            print(m,x,*check(m,x,upper,lower))
