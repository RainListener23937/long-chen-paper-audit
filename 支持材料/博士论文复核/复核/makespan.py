"""文献 [1] 第 75 页图 6-3，整批完工时长之比的单批及加权平均概率上界。

运行 python3 makespan.py [结果目录]。Python 3 标准库，全部比较和递推用整数。
单批按空系统，最多 191 项，任意外生到达时刻，先来先服务，同速独立指数服务。
比较策略准许事先知道所有耗时，保留相同到达、单项工作量和机器数。
两列时间采用同一正倍率。多次平均每次按 189 至 191 项，权重事前给定且两列相同。
结果只适用于这套计时和服务模型。
"""
import csv
import sys
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from math import comb
from pathlib import Path

NMIN, N = 189, 191
EXTRA = Fraction(3, 1000)
# e < 2.72，故 sqrt(e)/2 < 33/40。
TAIL = Fraction(33, 40) ** NMIN
# 每项依次为容许误差、FCFS 下界、另一策略上界。先按误差放宽，再向外取整。
CASES = [(12, 3834, 1998), (23, 3823, 2009), (50, 3796, 2036)]

def coefficients(m, delta):
    """三类事件 A、B、C 的概率为三个整数各自除以它们的和。"""
    x, y = delta.numerator, delta.denominator
    return m*x-y, m*(y-x), y

def union_bound(n, m, delta):
    """计算所有可能最后完工的请求的概率上界之和。"""
    assert 0 < delta < Fraction(1, 2)
    A, B, C = coefficients(m, delta)
    if m >= n or A <= 0:
        return Fraction(0)
    D, E, K = A+B+C, B+C, n-m
    # 第 u 行第 k 列的整数表示 f(u,k) * E^K * D^(u+k)。
    # f(0,k) = 1 - (B/E)^k。先只设 u=0 一行。
    row = [D**k * E**(K-k) * (E**k-B**k) for k in range(K+1)]
    total = 0
    for u in range(1, n-1):
        kmax = min(K, n-1-u)
        for k in range(1, kmax+1):
            row[k] = A*row[k] + B*row[k-1]
        if u >= m-1:
            # 同一条对角线上 u+k=n-1，故整数分母一致。
            total += row[kmax]
    return Fraction(total, E**K * D**(n-1))

def direct_count(n, m, delta):
    """独立按第 u 次 A 发生前的 B 数 i 直接计数，在最不利的机器数处核对。"""
    A, B, C = coefficients(m, delta)
    assert A > 0 and m < n
    D, E, K = A+B+C, B+C, n-m
    dpows = [D**j for j in range(n+1)]
    epows = [E**j for j in range(K+1)]
    bpows = [B**j for j in range(K+1)]
    total = 0
    for u in range(m-1, n-1):
        k = n-1-u
        # 第 u 次 A 前没有 C，且有 i 次 B。此后只需 C 比余下的 k-i 次 B 先到。
        scale = A**u
        for i in range(k):
            gap = k-i
            total += (scale * comb(u+i-1, i) * bpows[i] * dpows[gap]
                      * (epows[gap]-bpows[gap]) * epows[K-gap])
    return Fraction(total, epows[K]*dpows[n-1])

def upward(f):
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = 14, ROUND_CEILING
        return str(Decimal(f.numerator)/Decimal(f.denominator))

def excess_bound(n, m, eta):
    """m 乘以完工时间超额正部的期望上界，时间尺度取平均服务时间为 1。"""
    return max(0, m * eta - 1) * union_bound(n, m, eta)

def mean_bound(excess):
    """上界针对两种策略各自先按同一组非负权重求平均，再取两者之比。"""
    return min(1, TAIL + excess * 2 / (NMIN * EXTRA))

def check(outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    head = ['每条曲线的纵值放宽量','FCFS下界','QoSbased上界']
    h_single = head + ['允许的最大请求数','机器数','单批概率上界_向上取整']
    h_mean = head + ['最少请求数','最多请求数','机器数','超额界使用的eta','m乘超额正部期望的上界_向上取整','加权平均概率上界_向上取整']
    h_full = head + ['机器数','单批概率上界_向上取整','加权平均概率上界_向上取整']
    summary, averages, details = [], [], []
    assert 0 < EXTRA and NMIN <= N
    for eps, f, q in CASES:
        d = 2 - Fraction(f, q)
        eta = d + EXTRA
        by_machine = [(union_bound(N, m, d), excess_bound(N, m, eta), m)
                      for m in range(1, N+1)]
        highest, worst = max((u,m) for u,_,m in by_machine)
        excess, worst_mean = max((v,m) for _,v,m in by_machine)
        # 另按第 u 次 A 前 B 的个数计数，复核两个最大值，所有计算使用有理数。
        assert highest == direct_count(N, worst, d) < 1
        assert excess == (worst_mean*eta-1) * direct_count(N, worst_mean, eta)
        common = [eps, f, q]
        summary.append(common + [N, worst, upward(highest)])
        averages.append(common + [NMIN, N, worst_mean, str(eta), upward(excess), upward(mean_bound(excess))])
        details.extend(common + [m, upward(u), upward(mean_bound(v)) if v else '0']
                       for u, v, m in by_machine)
        print(f'纵值各放宽 {eps}，单批 m={worst} 时至多 {upward(highest)}，'
              f'加权均值 m={worst_mean} 时至多 {upward(mean_bound(excess))}')
    for name, header, rows in [('完工时间单批上界.csv', h_single, summary),
                               ('完工时间均值上界.csv', h_mean, averages),
                               ('完工时间逐机上界.csv', h_full, details)]:
        with (outdir/name).open('w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

if __name__ == '__main__':
    check(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent)
