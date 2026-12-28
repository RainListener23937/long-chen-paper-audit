"""文献 [4] 图 7(c)、7(d) 的可见笔画对各自整批平均数的限制。

运行 python3 -B 密度上界.py 项目根目录
本程序仅计算主报告给定读图条件与核条件下的界。各步骤不读散点记录或构造文件。
"""
import math
import sys
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '程序' / '时延同源'))
import grid


def read(root, panel='c'):
    """从原 PDF 的色通道还原二值格。只认在两档误差下均唯一且可正向重画的结果。"""
    images = list(grid.source(root / '论文与专利').pages[9].images)
    if panel == 'c':
        size, x0, y0 = (757, 596), 55, 550
        y, u, x = np.arange(32, 554), np.arange(10, 91), np.arange(145)
        band = (x >= 18) & (x <= 117)
        height = 707
    else:
        assert panel == 'd'
        size, x0, y0 = (755, 597), 54, 550
        y, u, x = np.arange(152, 556), np.arange(565, 662), np.arange(753, 923)
        band = (x >= 780) & (x <= 898)
        height = 507
    image, = (obj.image for obj in images if obj.image.size == size)
    A = np.asarray(image.convert('RGB'), dtype=float)
    rgb = A[y[:, None], x0 + u, :]
    values = rgb[:, :, 0] - rgb[:, :, 1]
    last = None
    for tol in [1, 4]:
        lo, hi, h = grid.decode(values, y + 554 - y0, u, x, tol)
        box = band & (h[:, None] >= 0) & (h[:, None] <= height)
        assert np.array_equal(lo[box], hi[box])
        ink = lo & box
        if last is not None:
            assert np.array_equal(last, ink)
        last = ink
    wx = grid.area(u, grid.BX, grid.SX, x)
    wy = grid.area(y, y0 + grid.BY, grid.SY, -h)
    err = abs(255 * (wy @ ink.astype(float) @ wx.T) - values)
    assert err.max() < 1
    cells = {(int(x[i]), int(h[j])) for j,i in zip(*np.where(ink))}
    print(panel, '原生色格', len(cells), '回投像素', err.size, '最大通道差', f'{err.max():.9f}')
    return cells


def patterns(width, minimum=Q(3, 4)):
    """按相位断点的次序分割步长区间。每串列号保留最早出现的步长区间左端。"""
    # 横向列号均以各组的首列作零点。N-1 < width/minimum。
    n = math.ceil(width / minimum)
    assert n < 256
    edges = sorted({Q(j, i) for i in range(1, n)
                    for j in range(math.ceil(i * minimum), i + 1)} | {minimum})
    seqs = {}
    i = np.arange(n)
    for left, right in zip(edges, edges[1:]):
        d = (left + right) / 2
        num, den = d.numerator * i, d.denominator
        phases = (-num) % den
        col = ((phases[:, None] + num) // den).astype('uint8')
        for j in range(n - 1, width-2, -1):
            for row in col[col[:, j] == width-1, :j+1]:
                seqs.setdefault(row.tobytes(), left)
            if col[:, j].max() < width-1:
                break
    print('步长断点、列号串', len(edges), len(seqs))
    return seqs


def bounds(cells, seqs):
    """每个末行号只保留最小前缀和。排序后共享前缀不会改变可选后缀。"""
    start = min(x for x, y in cells)
    width = max(x for x, y in cells) - start + 1
    assert (start, width) in ((23, 94), (787, 97))
    rows = {c: np.array(sorted(h for x, h in cells if x == c+start), dtype=np.int64)
            for c in range(width)}
    assert all(np.all(np.diff(r) == 1) for r in rows.values())
    assert all(1 <= r[0] <= r[-1] <= 694 for r in rows.values())

    def weight(x):
        return 931*11-9*(x+1) if start == 23 else 140*x-117*931
    cost = {c: (r-1)*weight(c+start) for c,r in rows.items()}
    # 可行费用小于 130 × 694 × 15000。无穷哨值与加法和均在 int64 内。
    inf = 10**12

    @lru_cache(None)
    def transition(x, y):
        assert x + 1 == y
        a, b = rows[x], rows[y]
        total = a[:, None] + b
        ok = (total >= 2 * max(a[0], b[0]) - 2) & (total <= 2 * min(a[-1], b[-1]) + 2)
        return np.where(ok, 0, np.int64(inf))

    previous, cache, invalid = b'', [], None
    result = {}
    for v in sorted(seqs):
        m = 0
        for x, y in zip(previous, v):
            if x != y:
                break
            m += 1
        if invalid is not None and invalid <= m:
            continue
        if m == 0:
            cache, m = [cost[v[0]]], 1
        cache = cache[:m]
        previous, invalid = v, None
        for j in range(m, len(v)):
            x, y = v[j-1], v[j]
            old = cache[-1]
            least = old.min() if x == y else np.min(old[:, None] + transition(x, y), axis=0)
            now = cost[y] + least
            if now.min() >= inf:
                invalid = j + 1
                break
            cache.append(now)
        if invalid is None:
            score = int(cache[-1].min())
            if start == 23:
                lower = seqs[v] * score * Q(27, 931**2 * 733)
                value = 12 + Q(9, 1862) - lower * Q(1000, 1001)
            else:
                lower = seqs[v] * score * Q(42, 10 * 931**2 * 733)
                value = Q(117,10) + (lower - Q(142,10**6)) * Q(1000,1001)
            result[v] = value, score, lower, seqs[v]
    return result


if __name__ == '__main__':
    root = Path(sys.argv[1])
    cells = read(root)
    assert len(cells) == 1396
    alternatives = patterns(94)
    answers = bounds(cells, alternatives)
    assert (len(alternatives), len(answers)) == (38436, 7715)
    print('通过必要条件的列号串', len(answers))
    for n in (None, 100):
        choices = [v for v in answers if n is None or len(v) == n]
        key = max(choices, key=answers.get)
        upper, score, lower, d = answers[key]
        print('不限点数' if n is None else '100 个点', len(choices), '上界最大的串长', len(key))
        print('同列处', [23+x for x, y in zip(key, key[1:]) if x == y])
        print('步长下界', d, '最小整数和', score, '加权和下界', lower, float(lower))
        print('截至 10 毫秒的均值上界', upper, float(upper))
        print('若表值成立，超过 10 的部分合计至少为', float((Q(16835, 10000) - upper) * 12000))
        assert upper < (Q(1649, 1000) if n is None else Q(1589, 1000))

    # 图 7(d) 使用高斯核。以最宽步长、尾项最大宽度及最小宽度比作上界。
    dx = 14/931
    q = math.exp(-2*math.pi**2*(5/8)**2)
    drift = 4*math.pi*dx*(5/8)**2*q/(1-q)**2
    def tail_bound(r):
        a = r-dx
        b = .07
        return b**3 * math.exp(-a*a/(2*b*b)) / (math.sqrt(2*math.pi)*(a*a+b*b))
    assert 2*q/(1-q)<.001 and drift<.000035
    assert tail_bound(.20)<.000107 and tail_bound(.13)<.001961
    print('离散一阶矩、两档单侧尾项上界', drift, tail_bound(.20), tail_bound(.13))
    cells = read(root,'d')
    assert len(cells) == 889
    alternatives = patterns(97)
    answers = bounds(cells, alternatives)
    assert len(alternatives) == len(answers) == 42078
    for n in (None,100):
        choices = [v for v in answers if n is None or len(v)==n]
        key = min(choices, key=answers.get)
        value, score, lower, d = answers[key]
        print('不限点数' if n is None else '100 个点', len(choices), '下界最小的串长',len(key))
        print('同列处',[787+x for x,y in zip(key,key[1:]) if x==y])
        print('步长下界',d,'最小整数和',score,'加权和下界',lower,float(lower))
        print('补到 11.90 毫秒后的均值下界',value,float(value))
        print('若表值成立，低于 11.90 的部分合计至少为',float((value-Q(123045,10000))*12000))
        alt = Q(117,10)+(lower-Q(1996,10**6))*Q(1000,1001)
        print('补到 11.83 毫秒后的均值下界', alt, float(alt))
        print('若表值成立，低于 11.83 的部分合计至少为',float((alt-Q(123045,10000))*12000))
        assert value>Q(1230699,100000) and alt>Q(1230513,100000)
