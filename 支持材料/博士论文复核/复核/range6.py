"""表 1 右列在 50 次分派下必要的工作量比。仅用标准库，和 sharp44.py 放在同一目录。
运行 python3 -B range6.py [输出目录]。幂级数使用有理数和显式余项。
"""
from functools import lru_cache
import sys
import csv
from fractions import Fraction as F
from pathlib import Path
from sharp44 import LOW, R, D, SLOPES, TARGET


def unitlog(y):
    # 1≤y≤2 时 ln y = 2 atanh((y-1)/(y+1))。余项以首项后的几何级数放宽。
    assert 1 <= y <= 2
    t = (y-1)/(y+1)
    lo = 2*sum(t**(2*j+1)/(2*j+1) for j in range(17))
    return lo, lo+2*t**35/(35*(1-t*t))


@lru_cache(None)
def log_interval(x):
    assert type(x) is int and x>0
    k = x.bit_length()-1
    return tuple(k*a+b for a,b in zip(unitlog(F(2)),unitlog(F(x,2**k))))


def entropy_interval(v):
    s = sum(v)
    return tuple(log_interval(s)[j]-sum(x*log_interval(x)[1-j] for x in v)/s for j in (0,1))


def upper_gain(z, a, m, total):
    # 整数以 0.05 为单位。增加四机负载能提高熵增上界，因为 e>8/3>(z/a)^2。
    assert 3*z*z < 8*a*a and 4*a <= total <= 4*m
    other=[a]*4
    for j in range(4):
        other[j]+=min(m-a,total-sum(other))
    assert sum(other)==total
    old=entropy_interval([a]+other)
    new=entropy_interval([z]+other)
    lo,hi=new[0]-old[1],new[1]-old[0]
    assert hi<0 and hi-lo < F(1,10**15)
    assert z-a == 105
    return [z/20,a/20,m/20,total/20,*[k/20 for k in sorted(other)],f'{float(hi):.12f}']


def run(out):
    rows=[upper_gain(300,195,282,960),upper_gain(282,177,282,878)]
    print('两步熵增上界',*[row[-1] for row in rows])
    data=[1000,1200,1300,1300]
    assert 3*1500**2 < 8*951**2
    no_move=entropy_interval([1500]+data)[1]-entropy_interval([951]+data)[0]
    assert no_move < 0
    print('不迁移时 D 末项若至多 5.49，熵增上界约为',float(no_move))
    factor=F(8,7)
    assert factor*F(7,8)==1 and factor*6<=7
    X=10*factor
    L=X/R
    assert L<16 and LOW**2>8
    P=sum(min(factor*x,X+1) for x in TARGET)-(X+1)
    assert P==4*X+3<50
    assert P+LOW-50==F(429,140)<F(241,77)==D(L)-D(LOW)
    print('刷新超额若有 50 项则至多', P+LOW-50, '实际至少',D(L)-D(LOW))
    assert X/R<=R*X+7
    crosses=[1/(b-a) for a,b in zip(SLOPES,SLOPES[1:])]
    for h in [LOW,*crosses,X]:
        z=R*h+7
        gap=D(h)+h-1-D(z)-h*h/z
        print(f'h={h}，右减左={float(gap):.10f}')
        assert gap>F(149,1000)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'50项工作量比.csv').open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.writer(file)
        w.writerow(['目标 z','最小负载下界 a','其余单机上界','其余总和上界','负载1','负载2','负载3','负载4','熵增上界约值'])
        w.writerows(rows)


if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('.'))
