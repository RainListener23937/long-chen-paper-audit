"""复核 [1] 第 50–52、54 页同类请求的 M/M/n 反例。仅用 Python 标准库。

运行 python3 queue_tails.py 输出目录，在该目录写出 queue_tails.csv。
固定到达率 1、各机服务率 2/n、D=10、T=n/2，非抢占、共用一队。
所有等待概率条件于到达时全忙。全忙概率对两次序相同。
"""
import csv
from decimal import Decimal, localcontext
from fractions import Fraction as F
from math import comb, factorial
from pathlib import Path
import sys

D, LIMIT = 10, 120

def exp_bounds(x, degree=240):
    """给出 e^(-x) 的严格有理数界。e^x 的余项由几何级数控制。"""
    assert 0 < x < degree + 2
    partial = sum(F(x**j, factorial(j)) for j in range(degree + 1))
    rest = F(x**(degree + 1), factorial(degree + 1)) / (1 - F(x, degree + 2))
    return 1/(partial + rest), 1/partial

def paths(m, r):
    """m 步中 r 次完成，任意前缀的完成数不超过到达数。"""
    return comb(m, r) - (comb(m, r - 1) if r else 0)

def verify():
    fc_lo, fc_hi = exp_bounds(D)
    e_lo, e_hi = exp_bounds(3*D)
    # 第 1 种算法用反射公式逐层穷举。
    # 第 2 种算法记录尚未归零的状态，按下一步转移独立复核。
    states = {1: 1}
    subtotal = F(0)
    for m in range(LIMIT + 1):
        total_weight = sum(paths(m, r)*2**r for r in range(m//2 + 1))
        assert total_weight == sum(states.values())
        subtotal += total_weight*F(D**m, factorial(m))
        new = {}
        for k, weight in states.items():
            new[k + 1] = new.get(k + 1, 0) + weight
            if k > 1:
                new[k - 1] = new.get(k - 1, 0) + 2*weight
        states = new
    # 若全部 121 步及以后都计为超期，误差也不超过以下上界。
    tail = e_hi*F((3*D)**(LIMIT + 1), factorial(LIMIT + 1))/(1 - F(3*D, LIMIT + 2))
    lc_lo = subtotal*e_lo
    lc_hi = subtotal*e_hi + tail
    event = paths(27, 13)*F(D**27*2**13, factorial(27))
    assert event == F(2*D**14*(2*D)**13, 15*factorial(14)*factorial(13))
    assert event*e_lo > 4*fc_hi
    assert 144*fc_hi < lc_lo < lc_hi < 145*fc_lo
    bounds = [('P_FCFS', fc_lo, fc_hi), ('P_LCFS', lc_lo, lc_hi),
              ('P_LCFS_14_13', event*e_lo, event*e_hi),
              ('P_LCFS_14_13/P_FCFS', event*e_lo/fc_hi, event*e_hi/fc_lo),
              ('P_LCFS/P_FCFS', lc_lo/fc_hi, lc_hi/fc_lo),
              ('omitted_Poisson_tail', F(0), tail)]
    with (Path(sys.argv[1])/'queue_tails.csv').open('w', encoding='utf-8', newline='') as f:
        out = csv.writer(f)
        out.writerow(['quantity', 'lower_bound', 'upper_bound'])
        # 写出 20 位有效数字，端点向外舍入。
        with localcontext() as ctx:
            ctx.prec = 20
            for label, lo, hi in bounds:
                ctx.rounding = 'ROUND_FLOOR'
                left = Decimal(lo.numerator)/Decimal(lo.denominator)
                ctx.rounding = 'ROUND_CEILING'
                right = Decimal(hi.numerator)/Decimal(hi.denominator)
                out.writerow([label, left, right])
                print(label, left, right)
    with localcontext() as ctx:
        ctx.prec = 28
        s = Decimal(1)/D
        b = (3 + s - ((3 + s)**2 - 8).sqrt())/2
        print('FCFS and LCFS mean scores conditional on a wait', 1/(1 + s), b)

if __name__ == '__main__':
    verify()
