"""按图 6-4 的八档整数核对三参数最小误差。只读，只用 Python 标准库。

先在给定误差下求斜率 b 的区间，再求请求数差系数 c 的区间。
全程用整数交叉相乘。这里不调用原有消元向量和穷举程序。
"""

import csv
from fractions import Fraction
from itertools import combinations, product
from math import gcd
from pathlib import Path

READINGS = Path(__file__).resolve().parent / '读数'
N = (7, 30, 50, 70, 110, 130, 160, 190)
RED = (12, 28, 58, 110, 140, 167, 184, 205)
BLUE = (11, 32, 65, 98, 136, 173, 198, 220)
BLACK = (14, 74, 115, 154, 235, 264, 305, 330)
TOTAL = tuple(x + y for x, y in zip(RED, BLUE))
TARGET = ('F', 'L', 2, 1, 2)


def rows(name):
    with (READINGS / name).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        next(reader)
        yield from reader


def make_rules():
    for x, y in combinations('FLQ', 2):
        for shift in range(-2, 3):
            for p in range(1, 9):
                for q in range(-8, 9):
                    if q and gcd(p, q) == 1:
                        yield x, y, shift, p, q


def make_pairs(size, shift):
    d = [N[i + shift] - N[i] for i in range(size - shift)]
    return [(i, j, j - i, d[j] - d[i]) for i, j in combinations(range(len(d)), 2)]


PAIRS = {(size, k): make_pairs(size, k) for size, k in product((6, 7, 8), range(3))}


def combined(table, rule, size):
    left, right, k, p, q = rule
    a, b = table[left], table[right]
    return [p * a[i + max(k, 0)] + q * b[i - min(k, 0)] for i in range(size - abs(k))]


def projection(z, pairs, num, den):
    """0 为不可能，1 为可行且不可缩小，2 为还可以缩小误差。

    令 e=num/den、y=b*den、x=c*den。对任意 i<j，消去截距 a 后有
    |(zj-zi)den - (j-i)y - (dj-di)x| <= 2*num。
    给定 x，所有 y 区间有公共点等价于它们两两相交。
    比较任意两个 y 区间得到 |A-Bx| <= C。
    容许缩小误差等价于所有不等式可同时严格成立。
    """
    lower = upper = None
    tight = False
    previous = []
    for i, j, s, v in pairs:
        u = (z[j] - z[i]) * den
        for w, t, h in previous:
            a, b, c = u * t - w * s, v * t - h * s, 2 * num * (s + t)
            if b == 0:
                if abs(a) > c:
                    return 0
                tight |= abs(a) == c
                continue
            if b < 0:
                a, b = -a, -b
            lo, hi = a - c, a + c
            if lower is None or lo * lower[1] > lower[0] * b:
                lower = lo, b
            if upper is None or hi * upper[1] < upper[0] * b:
                upper = hi, b
            if lower[0] * upper[1] > upper[0] * lower[1]:
                return 0
        previous.append((u, s, v))
    if tight or num == 0 or (lower and lower[0] * upper[1] == upper[0] * lower[1]):
        return 1
    return 2


def check_rankings(rules):
    small = {r for r in rules if min(r[3], abs(r[4])) == 1 and max(r[3], abs(r[4])) <= 4}
    assert len(small) == 210 and len(rules) == 1290
    table = {'F': RED, 'L': BLUE, 'Q': BLACK}
    groups = {(size, w): [] for size, w in product((6, 7, 8), (210, 1290))}
    for row in rows('配法排序.csv'):
        size, w, pos = map(int, row[:3])
        rule = (*row[3:5], *map(int, row[5:8]))
        e = Fraction(row[8])
        z = combined(table, rule, size)
        pairs = PAIRS[size, abs(rule[2])]
        assert projection(z, pairs, e.numerator, e.denominator) == 1, (rule, size, e)
        group = groups[size, w]
        assert len(group) + 1 == pos and (not group or group[-1][0] <= e)
        group.append((e, rule))
    for (size, w), group in groups.items():
        assert len(group) == w and {r for _, r in group} == (set(rules) if w == 1290 else small)
        place = [r for _, r in group].index(TARGET) + 1
        print('档数', size, '配法', w, '目标名次', place, '误差', group[place - 1][0])


def check_tails(rules):
    tail = {(int(a), int(b)): Fraction(e) for a, b, e in rows('两档穷举.csv')}
    choices = [[i for i in range(q) if 0 <= t - i < q and abs(2 * i - t) <= 15]
               for q, t in zip(BLACK[-2:], TOTAL[-2:])]
    assert set(tail) == set(product(*choices)) and len(tail) == 240
    scaled = {}
    for (a, b), e in tail.items():
        table = {'F': RED[:6] + (a, b), 'L': BLUE[:6] + (TOTAL[6] - a, TOTAL[7] - b), 'Q': BLACK}
        hit = False
        for rule in rules:
            z = combined(table, rule, 8)
            pairs = PAIRS[8, abs(rule[2])]
            result = projection(z, pairs, e.numerator, e.denominator)
            assert result < 2, (a, b, e, rule, '可缩小')
            hit |= result == 1
            if projection(z, pairs, 29 * (rule[3] + abs(rule[4])), 258):
                scaled.setdefault((a, b), []).append(rule)
        assert hit, (a, b, e, '无解')
    print('逐张核定', len(tail), '种末两档填法，每一张均检查了全部', len(rules), '种配法。')
    for limit in (Fraction(29, 86), Fraction(1, 2)):
        print('不超过', limit, sorted((k, str(v)) for k, v in tail.items() if v <= limit))
    print('按绝对权重和归一后达到 29/258 的填法和配法', scaled)
    assert {k for k, v in tail.items() if v <= Fraction(29, 86)} == {(184, 205)}
    assert scaled == {(184, 205): [TARGET]}
    assert sorted(tail.items(), key=lambda item: item[1])[:2] == [
        ((184, 205), Fraction(29, 86)), ((185, 205), Fraction(57, 128))
    ]


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('核对依赖断言，请去掉 -O 选项。')
    rules = list(make_rules())
    check_rankings(rules)
    check_tails(rules)
    print('4,500 个排名误差及 240 个全局最优值均以开、闭区间分别核实。')
