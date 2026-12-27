"""[6] 若按各时段跨日递推，第303页的最优系数不能从一条日曲线识别。
这是纯代数的相容性见证，图线的可行性另由 r6_week.py 核对。运行 python3 -B r6_phase.py。
"""
from fractions import Fraction as F
from math import sqrt
A=F(13,20)
R=1-A

def factors(x,y):
    z=(0,0,1,x,0,-y,0)
    p=[-A*sum(z[k:])for k in range(7)]
    h=[u+v for u,v in zip(p,z)]
    return p,h

def forecast(h,b):
    p=[h[0]]
    loss=0
    for u in h:
        e=u-p[-1]
        loss+=e*e
        p.append(p[-1]+b*e)
    return p,loss

def check(chart,m,n,d):
    # y=(m+n*x)/d。取方程 x=R*(R+x)*y 在 (0,0.1) 内的根。
    def y(x): return (m+n*x)/d
    def g(x): return x-R*(R+x)*y(x)
    assert g(F(0))<0<g(F(1,10))
    upper=y(F(1,10))
    assert 1-upper**2-2*R*upper>0
    a,b,c=n*R,m*R+n*R*R-d,m*R*R
    x=(-b-sqrt(b*b-4*a*c))/(2*a)
    assert 0<x<.1 and abs(g(x))<1e-13
    p,h=factors(x,y(x))
    assert abs(sum(p if chart=='P' else h))<1e-13
    pp,base=forecast(h,A)
    assert max(abs(a-b)for a,b in zip(pp,p+[0]))<1e-13
    # 抽查代数恒等式。全区间最优性由正平方分解保证。
    for k in range(101):
        b=k/100
        u=1-b
        w=x+u
        poly=1-y(x)**2-2*R*y(x)+(w-y(x))**2+u*u*w*w+(u*u*w-y(x))**2
        assert abs(forecast(h,b)[1]-base-(u-R)**2*poly)<1e-13
    print(chart,'全区间最优0.65的参数',x,y(x),'正系数下界',1-upper**2-2*R*upper)
    # 同一种平均、同一个第七天、同一个0.65公式产生的第八天预测，但最优性不成立。
    x=F(1,2)
    p,h=factors(x,y(x))
    pp,base=forecast(h,A)
    assert pp==p+[0] and h[-1]==0 and sum(p if chart=='P' else h)==0
    other=forecast(h,F(4,5))[1]
    assert other<base
    print(chart,'另取 x=1/2，0.65 和 0.8 的平方误差',base,other)

if __name__=='__main__':
    check('H',19,32,58)
    check('P',3,4,6)
