"""核对 [1] 第 62–65、69–70 页的监测与迁移反例。

运行 python3 chapter5.py 输出目录，在该目录写出 chapter5.csv。
标准库即可，使用率均为百分点。反例是检验公式的构造。
"""
import csv
from fractions import Fraction as F
from itertools import combinations
from math import log, isclose
from pathlib import Path
import sys

def entropy(*parts):
    total = sum(parts)
    return sum(x / total * log(total / x) for x in parts if x)

def evaluate(a, b):
    # 逐列除以列和，再按第 62 页公式计算三项熵权。
    gaps = [1 - entropy(x, y) / log(2) for x, y in zip(a, b)]
    assert min(gaps) > 0
    weights = [v / sum(gaps) for v in gaps]
    la, lb = [sum(x * w for x, w in zip(row, weights)) for row in (a, b)]
    return [*a, *b, *weights, la, lb, entropy(la, lb)]

def swaps(out):
    # 四个三元组是四项实际用于计算的合成请求。
    jobs = [(8, 8, 15), (9, 9, 15), (4, 4, 15), (7, 7, 11)]
    totals = [sum(z) for z in zip(*jobs)]
    assert totals == [28, 28, 56]
    rows = {}
    for size in range(5):
        for assigned in combinations(range(4), size):
            a = [sum(jobs[j][k] for j in assigned) for k in range(3)]
            b = [t - v for t, v in zip(totals, a)]
            row = evaluate(a, b)
            rows[assigned] = row
            out.writerow(['迁移', 'A 留有任务 ' + ','.join(str(i + 1) for i in assigned), *row])
    start = rows[(0, 1)][-1]
    goal = rows[(0, 3)][-1]
    assert entropy(11, 17) < start < entropy(15, 13) < .692 < goal
    assert isclose(goal, log(2), abs_tol=1e-14)
    assert all(isclose(w, 1/3, abs_tol=1e-13) for w in rows[(0, 3)][6:9])
    moves = [(), (0,), (1,), (0, 1, 2), (0, 1, 3), (0, 1, 2, 3)]
    assert max(rows[s][-1] for s in moves) <= entropy(9, 19) < start
    print('初态、互换两台第二项后', start, goal)
    print('允许一个方向搬任意子集时的最高熵', max(rows[s][-1] for s in moves))
    print('达到 ln(2) 的 A 上任务编号', [tuple(j+1 for j in s) for s, r in rows.items() if isclose(r[-1], log(2))])

def monitor(out):
    # 按第 64 页正文，稳定分支在存入后立即检查满窗。
    cap, occupied = 8, 0
    reports = []
    for sample in range(1, 1001):
        occupied += 1
        if occupied == cap:
            reports.append(sample)
            cap = max(1, cap // 2)  # 本核对向论文额外提供的下限。
            occupied = 0
    assert reports[:5] == [8, 12, 14, 15, 16]
    assert len(reports) == 989
    print('稳定读数最初五次上报及千次采集上报次数', reports[:5], len(reports))
    # 第二组例子在第一次满窗之前就能使候选服务器次序颠倒。
    readings = []
    for j in range(1, 8):
        average = sum(readings)/len(readings) if readings else F(40)
        value = average + 9
        readings.append(value)
        assert value - average == 9 < 10
        assert sum(readings)/j == 40 + 9*sum(F(1, i) for i in range(1, j + 1))
    assert readings[-1] == F(7105, 100)
    print('七次测量', *map(float, readings))
    for label, first in [('中心', 40), ('真实', float(readings[-1]))]:
        values = []
        for case, x, y in [('原状', first, 60), ('交给第一台', first + 6, 60), ('交给第二台', first, 66)]:
            row = evaluate([x]*3, [y]*3)
            out.writerow(['监测', label + case, *row])
            values.append(row[-1])
        assert values[0] > .65
        if label == '中心':
            assert values[1] > values[0] > values[2]
        else:
            assert values[2] > values[0] > values[1]
        print(label, *values)

if __name__ == '__main__':
    with (Path(sys.argv[1])/'chapter5.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['检查', '情况', 'A_CPU', 'A_内存', 'A_磁盘', 'B_CPU', 'B_内存', 'B_磁盘',
                         '权重_CPU', '权重_内存', '权重_磁盘', '综合A', '综合B', '系统熵'])
        swaps(writer)
        monitor(writer)
