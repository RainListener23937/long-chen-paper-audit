"""核对两图联合界和最大正熵增反例，Python 3.11 以上，只用标准库。

python3 check_blocked_joint.py [复算值目录]
无参数时从脚本所在目录的上一级查找“复算值”。从中只读 fig6-3.csv、fig6-4.csv。
无权重日志的任务序列均为构造输入。程序只打印结果，不更改输入或写入文件。
"""
from decimal import Decimal as D, ROUND_CEILING, getcontext
from fractions import Fraction as R
from pathlib import Path
from math import gcd, lcm, prod
import csv
import sys

getcontext().prec = 48
START = (10, 13, 12, 15, 13)


def entropy(x):
    total = D(sum(x))
    return sum(D(t) / total * (total / t).ln() for t in x if t)


def powers(x):
    return prod(t**t for t in x if t)


def compare(x, y):
    """精确比较非负整数负载的熵。消去对数后右侧是两个整数。"""
    a, b = sum(x), sum(y)
    h = gcd(a, b)
    left = (a**a)**(b//h) * powers(y)**(a//h)
    right = (b**b)**(a//h) * powers(x)**(b//h)
    return (left > right) - (left < right)


def candidates(x, d):
    return [tuple(v + d * (i == j) for i, v in enumerate(x)) for j in range(5)]


def allocation(fresh=False, alternative=False):
    """逐步核对所有候选。失败后未派出的任务等重，无其他事件时状态不再改变。"""
    if fresh:
        x = (0,) * 5
        jobs = [15, 13, 13, 12, 10, 6, 1] + [5] * 43
        assert R(21, 95) * sum(jobs) == 63
        prefix = 5
    else:
        x = START
        jobs = [6, 1] + [5] * 48
        prefix = 0
        assert entropy(x) > D('1.60')
    print("空系统" if fresh else "表列初态", "改一次选择" if alternative else "原规则")
    assigned = []
    for j, d in enumerate(jobs, 1):
        choices = candidates(x, d)
        if not fresh:
            assert all(len(set(z)) > 1 and max(z) <= 100 for z in choices)
        pos = x.index(min(x))
        assert all(compare(choices[pos], z) >= 0 for z in choices)
        if alternative and j == prefix + 2:
            assert x[1] == 13 and min(x) == 12
            pos = 1
        first = fresh and j == 1
        accepted = first or compare(choices[pos], x) > 0
        if j <= prefix + 3:
            vals = ' '.join(f'{entropy(z):.9f}' for z in choices)
            print("序号", j, "增量", d, "原熵", '-' if first else f'{entropy(x):.9f}',
                  "候选熵", vals, "去向", 'ABCDE'[pos] if accepted else "无")
        if not accepted:
            assert all(compare(z, x) < 0 for z in choices)
            assert len(set(jobs[j-1:])) == 1
            break
        x = choices[pos]
        assigned.append(d)
        if alternative and j >= prefix + 2:
            low = 12 + j - (prefix + 2)
            assert sorted(x) == list(range(low, low + 5))
    assert len(assigned) == (50 if alternative else prefix + 2)
    print("分派项数", len(assigned), "有序终态（按缩放前计）", sorted(x),
          "终态熵", f'{entropy(x):.9f}', "未分工作量占比", 1 - R(sum(assigned), sum(jobs)))


def gain_bound(w, low, d):
    """熵增上界取 H(START)。用有理数幂精确验证严格负号，再用高精度数向上取值。"""
    y = R(low)
    s = sum(START)
    n = lcm(y.denominator, s)
    # ratio = exp(n*(w+d)*G(w,y,H(START),d)).
    ratio = R(w+d, w)**((w+d)*n) * R(w, s)**(d*n) * powers(START)**(d*n//s)
    ratio *= y**int(y*n) / (y+d)**int((y+d)*n)
    assert ratio < 1
    t = D(low)
    g = lambda z: z * z.ln()
    upper = (1 + D(d)/w).ln() + (d*(D(w).ln() - entropy(START)) - g(t+d) + g(t))/(w+d)
    return upper.quantize(D('0.000001'), rounding=ROUND_CEILING)


def migration():
    print("允许主动迁移的各分支，负值均向上取至六位小数")
    cases = [
        ('首项5', 63, '10.8', [5]),
        ('首项6', 63, '10.5', [6]),
        ('已分1', 64, '11', [5, 6]),
        ('已分5', 68, '11.8', [5, 6]),
        ('已分6', 69, '12', [5]),
        ('已分5、1', 69, '12.1', [5, 6]),
        ('已分6、1', 70, '12.25', [5]),
    ]
    for stage, w, y, ds in cases:
        for d in ds:
            print(stage, "总量", w, "最小值下界", y, "新任务", d, "熵增上界", gain_bound(w, y, d))


def joint(folder):
    def pair(fig, count):
        with (folder / f'fig6-{fig}.csv').open(encoding='utf-8-sig') as f:
            data = {r['组别']: D(r['线段估计纵值']) for r in csv.DictReader(f)
                    if int(r['推定横值']) == count}
        return data['FCFS'], data['QoSbased']
    f, q = pair(3, 190)
    fs, qs = pair(4, 30)
    print("图6-3 FCFS、QoSbased", f, q, "向有利于相容的方向各放宽12后", f-12, q+12)
    print("图6-4 FCFS、QoSbased", fs, qs, "向有利于相容的方向各放宽2后", fs+2, qs-2)
    assert f-12 >= 3834 and q+12 <= 1998 and fs+2 <= 30 and qs-2 >= 72
    assert R(3834, 1998) > R(23, 12)
    assert R(31*30, 72) < 13
    print("完工时间比下界", R(3834, 1998), "大于", R(23, 12), "故至少13台")
    print("满意度所容许的台数上界", R(31*30, 72), "故至多12台")


if __name__ == '__main__':
    for start_empty in (False, True):
        for changed in (False, True):
            allocation(start_empty, changed)
    migration()
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / '复算值'
    joint(directory)
