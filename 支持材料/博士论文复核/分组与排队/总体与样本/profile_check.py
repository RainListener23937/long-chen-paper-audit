"""七档同尺度离散度。给定有理切线，核验下界和尾部概率。"""
from fractions import Fraction as F
from math import factorial, prod, isqrt
from functools import lru_cache
from pathlib import Path
import csv
import sys
from repeats import save, show

# 顺序为 7、30、70、100、130、160、190，后两行省去 7。分母十亿。
planes={
    ('同时',7):[81307403,4268631,-2743492,-3082317,-34325,-29336,473352],
    ('首项',7):[59977924,4025230,-2360180,-2895794,0,0,456130],
    ('同时',30):[4912849,-2356171,-2783488,64268,64379,582967],
    ('首项',30):[4594519,-2004344,-2620181,28281,35111,557101],
}

@lru_cache(None)
def log2part(x):
    assert 1<=x<=2
    y=(x-1)/(x+1)
    z=sum(2*y**(2*i+1)/(2*i+1) for i in range(28))
    return z,z+2*y**57/(57*(1-y*y))

def lnlo(x):
    k=0
    while x>2:x/=2;k+=1
    while x<1:x*=2;k-=1
    return log2part(x)[0]+k*log2part(F(2))[int(k<0)]

def rootup(x):
    scale=10**35
    v=isqrt(x.numerator*scale**2//x.denominator)+1
    return F(v,scale)

def expo_upper(x):
    # x 非负。e^(-x) 用 e^(x/256) 的正项部分和下界取倒数。
    assert 0<=x<256
    t=F(1);v=t
    for k in range(1,33):
        t*=x/(256*k)
        v+=t
    # 避免清分母后输入太大，向上到固定网格。
    a=v**256
    scale=10**110
    return F((a.denominator*scale+a.numerator-1)//a.numerator,scale)

@lru_cache(None)
def coeff(b,z):
    # Γ(z)/Γ(b) b^(b-z)/(z/b)^z。z 正整数或半整数。
    assert (z*2).denominator==1 and 0<z<b
    p=b**b
    if z.denominator==1:
        j=int(z)
        return F(factorial(j-1)*p,factorial(b-1)*j**j)
    # z=j+1/2，Γ(z)=(2j)! sqrt(pi) / [4^j j!]。pi < 22/7。
    j=int(z)
    base=F(factorial(2*j)*p,4**j*factorial(j)*factorial(b-1))/z**j
    return base*rootup(F(22,7)/z)

def calc(file,out):
    with open(file,encoding='utf-8-sig') as f:
        bounds={int(n):(F(l)+F(a),F(u)+F(b))
                for n,l,u,a,b,*rest in list(csv.reader(f))[1:]}
    tabs=[];results=[]
    for (label,minimum),line in planes.items():
        ns=sorted(k for k in bounds if k>=minimum)
        assert len(ns)==len(line)
        sizes=[];dual=F(0);res=F(0)
        for n,k in zip(ns,line):
            w=F(k,10**9)
            lo,hi=bounds[n]
            res+=w*(lo if w>=0 else hi)
            terms=[(n,w*(n+1))] if label=='同时' else [(1,w*(2*n if w>=0 else 2)),(n-1,w*n)]
            row=[]
            for m,t in terms:
                assert t<1
                sizes.append(m)
                dual+=m*lnlo(1-t)
                row.append(str(t))
            tabs.append([label,minimum,n,str(lo),str(hi),k,row[0],row[-1]])
        assert res>=0
        v=F(int(dual*10**5),10**5)
        for q in [1,2,3,4,5,6,10,11]:
            # 指数 h=q-1（q=1，h=1/2），另列 q-1/2。
            h=q-F(1,2) if q==1 or label=='同时' else F(q-1)
            C=prod(coeff(q*m,(q-h)*m) for m in sizes)
            ans=min(F(1),C*expo_upper(h*(v+sum(sizes))/64)**64)
            prob=min(F(1),4*239*F(1,8)*(1-F(50,53))**3)
            results.append([label,minimum,str(res),float(v),q,str(h),show(ans),show(prob*ans)])
        print(label,minimum,float(v),[(r[4],r[6])for r in results[-8:]],flush=True)
    save(out/'七档切线.csv','开工 首档 请求数 和下界 和上界 切线分子 第一项系数 末项系数',tabs)
    save(out/'七档离散度.csv','开工 首档 约束余量 离散度下界 轮数 指数 离散度尾界 加上间距的联合上界',results)

if __name__=='__main__':
    root=Path(sys.argv[1])
    calc(root/'平均工时.csv',root)

