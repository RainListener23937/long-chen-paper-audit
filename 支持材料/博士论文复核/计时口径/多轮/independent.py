"""图 6-3 独立轮、相关轮的指数服务界。用 Python 3 标准库直接运行。"""
from fractions import Fraction as Q
from itertools import product
from math import prod
from permutation import cases

def step(z):
    return [x-y for x,y in zip(z,[0]+list(z[:-1]))]
def profiles(n,u,d):
    return [(step(n[:4]+[n[-1]]),step(u[:4]+[d])),
            (n[:3]+[n[-1]],u[:3]+[d]),
            (step(n[:3])+[n[-1]],step(u[:3])+[d])]
def calc(h,v):
    c=[1-Q(t*sum(v),sum(h)*x) for t,x in zip(h,v)]
    assert sum(x*y for x,y in zip(c,v))==0
    assert c[-1]>0 and max(c)<1
    return c,prod((1-x)**(-k) for k,x in zip(h,c))
def check(threshold):
    source,red=cases[threshold][:2]
    u=list(source[1:5])
    d=red[-1]-source[-1]
    n=[29,69,99,129,191]
    names=("逐档追加","全部重抽","任意重合")
    print("亮度差",threshold)
    for j,(h,v) in enumerate(profiles(n,u,d)):
        c,B=calc(h,v)
        if j==0:
            r=[a-b for a,b in zip(c,c[1:])]+[c[-1]]
            volumes=u+[d]
        elif j==1:
            r=list(c);volumes=u[:3]+[d]
        else:
            r=[c[0]-c[1],c[1]-c[2],c[2],c[3]]
            volumes=u[:3]+[d]
            # 一个正系数与任意非空负系数和重合时，分开计算的矩上界更大。
            subset=[sum(x*i for x,i in zip(r[:-1],bits)) for bits in product((0,1),repeat=3)]
            for z in subset:
                assert (1-z)*(1-c[-1])<=1-z-c[-1]
            # 将某一批的负贡献由较大的总系数转给较小的总系数。
            for a in r[:-1]:
                for x,y in product(subset,repeat=2):
                    if x<=y:
                        assert (1-x-a)*(1-y+a)<=(1-x)*(1-y)
        assert all(x<0 for x in r[:-1])
        assert sum(x*y for x,y in zip(r,volumes))==0
        for shift in product((-1,0,1),repeat=5):
            n1=[x+y for x,y in zip((30,70,100,130,190),shift)]
            h1=profiles(n1,u,d)[j][0]
            assert prod((1-x)**(-k) for k,x in zip(h1,c))<=B
        if threshold==40:
            assert B<[Q("1.557e-10"),Q("3.583e-9"),Q("1.355e-5")][j]
        print(names[j],h,v,"c",",".join(map(str,c)))
        print("独立轮数为 1、2、3 时",*(f"{float(B**k):.10g}" for k in (1,2,3)))
if __name__=="__main__":
    for a in (40,38,20):check(a)
