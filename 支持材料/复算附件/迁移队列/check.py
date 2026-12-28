"""两刊右列的启动、结束与舍入边界。Python 3.10+，标准库，从本目录运行 python3 check.py。"""
from fractions import Fraction as F
from math import log, prod, sqrt

def log_bounds(x: F, n: int = 60):
    """ln(x) 的有理上下界。x 必须为正。"""
    r = (x - 1) / (x + 1)
    q = r * r
    u = r
    v = F(0)
    for k in range(n):
        v += u / (2*k + 1)
        u *= q
    err = 2 * abs(u) / ((2*n + 1) * (1-q))
    return 2*v-err, 2*v+err

ln5 = log_bounds(F(5))
def stats(x):
    m = sum(x)/5
    q = sum((v-m)**2 for v in x)
    out = list(ln5)
    for v in x:
        z = v/m
        lo, hi = log_bounds(z)
        out[0] -= z*hi/5
        out[1] -= z*lo/5
    return m, q, out

def gate(start_cap, final_min, additions, vec):
    """向量按整数比例给出，直接判定 H(vector)>ln(4)。"""
    t = sum(vec)
    for k,c in enumerate(start_cap, 1):
        assert c <= final_min - additions
        assert F(sum(vec[:k]),t) == (F(c)+additions)/final_min
    assert t**t > 4**t*prod(z**z for z in vec)
    h = sum(z/t * log(t/z) for z in vec)
    print(f'补入上限 {float(additions):.2f}，熵下界 {h:.9f} > ln(4)，整数向量 {vec}')

def verify_round(x, pattern, h0, q0):
    m, q, (lo,hi) = stats(x)
    assert all(abs(v-w)<F(1,2) for v,w in zip(x,pattern))
    assert abs(m-F('12.6')) < F('0.05')
    assert abs(q-F(q0)) < F('0.05')
    assert F(h0)-F('0.00005') < lo <= hi < F(h0)+F('0.00005')
    print(f'均值 {float(m):.7f}，平方和 {float(q):.7f}，熵 {float(lo):.9f}')

def saturation():
    # 若调度后只有 D 是来源。原文两列共用均值 m，逐格误差不超过 δ₀。
    # 最大来源偏差 d > 2.64，最大缺额 a < 2.5。
    c = F('0.17')
    d = F('2.64')
    a = F('2.5')
    M = F('12.585')
    q0 = F('13.25')
    assert d*d+(d-c)**2+c*c < F('13.15')
    assert a*a+(a+c)**2 > q0
    def g_upper(z):
        return (1+z)*log_bounds(1+z)[1]-z
    lower = ln5[0]-(g_upper(d/M)+(q0-d*d)*g_upper(-a/M)/(a*a))/5
    assert lower > F('1.6010588')
    delta = (30 + sqrt(390))/120
    assert abs(24*delta**2-12*delta+2-1.15) < 1e-12
    print(f'单一来源时的熵下界 {float(lower):.10f}，严格误差界 {delta:.12f}')

def path():
    x = [F(z,1000) for z in (10010,12584,12000,14952,13380)]
    finish = [F(z,1000) for z in (11925,13416,12416,12585,12584)]
    verify_round(x,[10,13,12,15,13],'1.6010','13.2')
    m = sum(x)/5
    src, dst = {3,4}, {0,2,1}
    for i,j,s in [(3,0,1119),(3,2,416),(3,1,832),(4,0,796)]:
        z = F(s,1000)
        assert i in src and j in dst and src and dst
        assert 0 < z < x[i]-x[j] and x[i]>=m>x[j]
        x[i] -= z
        x[j] += z
        if x[i] < m:
            src.remove(i)
        if x[j] >= m:
            dst.remove(j)
        print(f'{chr(65+i)} 给 {chr(65+j)} {float(z):.3f}，负载 {[float(v) for v in x]}')
    assert not src and dst == {0,2} and x == finish
    verify_round(x, [12,13,12,13,13],'1.6087','1.2')

def limit():
    # δ₀ 是 24δ²−12δ+2=1.15 的较大根，以下用有理区间包住根的极限向量。
    v = F('0.414570147151')
    f = lambda z: 24*z*z-12*z+2-F('1.15')
    assert f(v)<0<f(v+F('0.000000000001'))
    m = 13-v
    x = [F('10.01'),m,F(12),4*m-F('35.39'),F('13.38')]
    y = [5*m-51,13+v,12+v,m,m]
    for z in (x,y):
        mean,q,(lo,hi) = stats(z)
        print(f'下确界处极限，均值 {float(mean):.8f}，平方和 {float(q):.8f}，熵 {float(lo):.9f}')
    # 当 ε 从 0 右增时，末列平方和的右导数为正。
    assert (4*v-1)*F(39,4)>0

if __name__ == '__main__':
    gate([F('15.5'),29,F('42.5'),55], F('60.5'), F(5), [41,27,27,25,1])
    gate([F('15.5'),29,F('42.5'),F('53.75')], F('62.75'), F('8.25'), [95,54,54,45,3])
    gate([15,28,41,53], F(63), F('9.25'), [97,52,52,48,3])
    saturation()
    path()
    limit()
