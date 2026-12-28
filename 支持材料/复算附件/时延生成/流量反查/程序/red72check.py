"""放宽和收紧中心检查，运行参数与 red72.py 相同。"""
from red72 import choose, perfect, x, points, pale, z, ycoord
import numpy as np
from math import ceil, floor

def extra_hour(value,hour,c=80):
    h,sign,first = value
    k = first-1+np.flatnonzero(abs(z[first-1:])<h)[:72]
    slot = slice(12*hour-12,12*hour)
    rows = ycoord(.94+sign*(.01/h)*z[k[slot]])
    # 检查本小时取值范围和中心一一配对。邻时段不能伸进下列区域。
    left = floor(x[12*hour-13]+5.5)+1
    right = ceil(x[12*hour]-5.5)-1
    i,_ = points(50,left,right)
    if min(rows)>min(i)+5.5 or max(rows)<max(i)-5.5:
        return False
    ok = np.array([[pale[ceil(y-1):floor(y+1)+1,ceil(u-1):floor(u+1)+1].max()>=c
                    for u in x[slot]] for y in rows])
    return perfect((ok*(1<<np.arange(12))).sum(1))

if __name__=='__main__':
    for c,s in [(105,50),(95,50),(100,55)]:
        assert choose(c,s)==[(.2,1,2793)]
    sol = choose(80,50)
    assert len(sol)==25
    for hour,n in [(3,4),(4,1)]:
        sol = [v for v in sol if extra_hour(v,hour)]
        print('加查第',hour,'小时，尚余',len(sol),sol)
        assert len(sol)==n
    assert sol==[(.2,1,2793)]
