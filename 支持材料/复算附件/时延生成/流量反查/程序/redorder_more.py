"""补充检查。仅看红线，任意固定平滑系数都不能同时解释第 50、100 期。
另核对蓝线第 50 期的统一界。用法同 red72.py。
"""
from fractions import Fraction as F
from math import ceil,floor
import numpy as np
from red72 import dark,z

def val(s):
    return 1-(F(s)-F('14.2'))/1844

def center(t):
    # 与既有附录一致，把红色中心限制在第 30 至 355 行。
    x=81+F(91*t,32)
    r=29+np.flatnonzero(dark[29:357,ceil(x-1):floor(x+1)+1].max(1)>=90)
    return max(30,int(r.min())-1), min(355,int(r.max())+1)

def red():
    # 一切合格像素都算，不排除相邻笔画或异色像素。
    print('第41至49期，中心的行号下界')
    rows=[center(t)[0]for t in range(41,50)]
    print(rows)
    assert max(val(r)for r in rows[:6])<F('.951')
    assert max(val(r)for r in rows[6:8])<F('.940')
    assert rows[8]==112
    b=F(2,3)
    P47=F('.951')+F('.049')*b**6
    P49=F('.94')+(P47-F('.94'))*b**2
    P50=max(P49,val(112))
    print('alpha 至少为三分之一时，P47、P49、q50 上界',float(P47),float(P49),float(F('.95')*P50))
    assert F('.95')*P50<F('.89965')
    groups=[(50,74,'.829'),(75,80,'.815'),(81,84,'.904'),(85,85,'.815'),
            (86,94,'.864'),(95,98,'.846'),(99,99,'.843')]
    print('其余系数用第 50 至 99 期，每组中心行号上界和 H 下界')
    for start,end,rate in groups:
        r=max(center(t)[1] for t in range(start,end+1))
        print(start,end,r,float(val(r)),rate)
        assert val(r)>F(rate)
    assert F('.89965')/F('.95')==F('.947')
    for a,b in [(F(2,3),F('.9')),(F('.9'),F('.95')),(F('.95'),F(1))]:
        P=F('.947')
        for start,end,rate in groups:
            h=F(rate)
            P=min(h+(P-h)*v**(end-start+1)for v in (a,b))
        q=F('.95')*P
        print('b区间',a,b,'第100期门限下界',float(q))
        assert q>F('.80364')

def blue():
    k=2792+np.flatnonzero(abs(z[2792:])<.2)[:72]
    T=np.array([float(f'{w:.5g}')for w in 1.215+.16*z[k]])
    d=list(map(F,['.0069','.0023','.0057','.0133','.0159']))
    for name,v in [('正态数',.84+.05*z[k]),('时延',.84+(T-1.215)/3.2)]:
        assert min(v[:49])>.83
        print(name,'第49至45期高于 0.83 的差',v[48:43:-1]-.83)
        assert all(F(float(x))>F('.83')+w for x,w in zip(v[48:43:-1],d))
    coef=[d[0]]+[d[j]-d[j-1]for j in range(1,5)]+[-d[4]]
    print('多项式 (1-b)D 的系数',list(map(float,coef)))
    for b in [F(0),F('.75')]:
        assert sum(v*b**j for j,v in enumerate(coef[3:]))>=0
    minimum=coef[0]-coef[1]**2/(4*coef[2])
    lower=F('.95')*(F('.83')*(1-F('.75')**49)+minimum)
    print('蓝线 alpha 在 [0.25,1] 的第50期门限下界',float(lower))
    assert lower>F('.79355')
    # 更小的系数只查第50至99期的图面，不再用固定数列。
    assert F('.79345')/F('.95')>F('.735')
    for t0,t1,limit in [(50,93,'.735'),(94,99,'.712')]:
        upper=[]
        for t in range(t0,t1+1):
            x=81+F(91*t,32)
            r=92+np.flatnonzero(dark[92:592,ceil(x-1):floor(x+1)+1].max(1)>=90)
            upper.append(min(590,int(r.max())+1))
        print('蓝线组别、最高允许行号、H 下界',t0,t1,max(upper),float(val(max(upper))))
        assert val(max(upper))>F(limit)
    q=F('.95')*(F('.712')+F('.023')*F('.75')**6)
    print('蓝线 alpha 在 [0,0.25] 的第100期门限下界',float(q))
    assert q>F('.67965')

if __name__=='__main__':
    red()
    blue()
