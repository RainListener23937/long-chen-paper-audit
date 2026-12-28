"""只看文献 [4] 图 7(c) 红线，反查高斯核等距连线的节点总数。

python3 -B knots100.py 项目根目录
与 density7.py、normal5.py、replay.py 同目录，使用项目既有的 grid.py。
枚举包含未知端点和所有正带宽。各处平局独立放宽，所有用于排除的核高度均作整数外包。
"""
import argparse
from functools import lru_cache
from fractions import Fraction as Q
from pathlib import Path
import sys

import numpy as np

from density7 import decode, knots, line, cells
from normal5 import normal5
from replay import samples

N = 12000
M = 1 << 30
U = 100000
K = 13
B0 = 16
MAX_BINS = 64
LEFT, LAST, CUT = 23, 116, 100
GAP = LAST-LEFT


@lru_cache(maxsize=8)
def exp_table(b, lower):
    """带宽是 b/U 毫秒，距离为 i/U。夹住 exp(-i²/(2b²))，结果乘 M。
    下界从 max(0,1-z/2^K) 起，上界从 1/(1+z/2^K) 起，各平方 K 次。
    初值用 Python 整数，后续平方最多为 M²=2^60。
    """
    d = 2*b*b*(1 << K)
    if lower:
        w = [max(0, M*(d-i*i)//d) for i in range(U+1)]
    else:
        w = [(M*d+d+i*i-1)//(d+i*i) for i in range(U+1)]
    t = np.array(w, dtype=np.int64)
    for _ in range(K):
        t = (t*t + (0 if lower else M-1)) // M
    assert t[0] == M and t[-1] >= 0 and np.all(t[1:] <= t[:-1])
    return t


class Bounds:
    """带宽和距离以十万分之一毫秒为单位。格坐标 X 的输入单位为 1/A 格。"""
    A = 4*MAX_BINS

    def __init__(self, t):
        values = np.rint(t*10000).astype(np.int64)
        assert len(values) == N and np.array_equal(values/10000, t)
        assert (int(values.min()), int(values.max())) == (12700, 20806)
        q, self.counts = np.unique(values, return_counts=True)
        # u(X) = 1 + 9X/931，差 u(X)-s 用 A*931*10000 作分母。
        self.denom = self.A*931*10000
        self.center = (q-10000)*(self.A*931)

    def distances(self, left, right):
        a = 90000*left - self.center
        b = 90000*right - self.center
        low = np.maximum(np.maximum(a, -b), 0)
        high = np.maximum(np.abs(a), np.abs(b))
        assert high.max() < self.denom
        i = low*U//self.denom
        j = (high*U+self.denom-1)//self.denom
        return i.astype(np.int32), j.astype(np.int32)

    @lru_cache(None)
    def tile(self, bins, index):
        """外包第 index 个细格，左端从第 23 列起算。"""
        assert self.A % bins == 0
        x = self.A*LEFT + index*(self.A//bins)
        return self.distances(x, x+self.A//bins)

    def heights(self, low_b, high_b, distances):
        """正态核的指数和归一化系数独立放宽。2.5066 < sqrt(2π) < 2.5067。"""
        i, j = distances
        # 非负加权和不超过 M*N < 2^44，以下分式的乘法另用 Python 大整数。
        small = int(exp_table(low_b, True)[j] @ self.counts)
        large = int(exp_table(high_b, False)[i] @ self.counts)
        lo_d = 3*N*M*high_b*25067
        hi_d = 3*N*M*low_b*25066
        factor = 733*U*10000
        lo = (factor*small + lo_d-1)//lo_d
        hi = (factor*large + hi_d-1)//hi_d
        return max(1, lo), hi


def red_cells(g):
    """读取左侧无其他图层的区域及首末色格。"""
    T = cells(g, 1)
    assert {x for x, y in T} == set(range(LEFT, LAST+1))
    assert max(y for x, y in T) == 694
    assert np.all(g[1:733, 22] == 7) and g[1, 117] == 7
    assert set(np.unique(g[1:733, LEFT:CUT+1])) == {1, 7}
    assert np.array_equal(np.flatnonzero(g[:, LEFT] == 1), np.arange(6, 11))
    assert np.array_equal(np.flatnonzero(g[:, LAST] == 1), [1])
    assert np.flatnonzero(g[:, 28] == 1).min() == 183
    return T


def limits(bnd):
    """配合说明中的证明排除表外带宽和不小于 377 的点数。"""
    A = bnd.A
    def at(x):
        return bnd.distances(x*A, x*A)
    assert 2700*931 - 9*24*10000 > 180*931  # 1.27-u(24) > 0.018
    left_max = bnd.heights(1800, 1800, at(24))[1]
    left_min = [bnd.heights(a, b, at(23))[0] for a, b in
                [(2800, 3100), (3100, 4500), (4500, 15000)]]
    assert left_max <= 5 and min(left_min) > 10
    assert 733*100*10000 < 650*3*15*25066
    print('小带宽上界、三段大带宽下界（格高）', left_max, *left_min)
    assert 10806*931 < 9*116*10000  # 2.0806 < u(116)
    last = gap = 0
    D = bnd.distances(28*A, 28*A+A//4)
    for a in range(1800, 2800, 20):
        last = max(last, bnd.heights(a, a+20, at(116))[1])
        gap = max(gap, bnd.heights(a, a+20, D)[1])
    print('从第 116 列起、区间 [28,28.25] 的最大允许格高', last, gap)
    assert last == 1 and gap < 183


def segments(T):
    @lru_cache(None)
    def valid(a, b):
        """对原图的白格作必要检验。第 100 列之后完全放过。"""
        x, h = a
        dx, dh = b[0]-x, b[1]-h
        if dx < 0:
            return False
        length = max(dx, abs(dh))
        for j in range(1, length):
            u = 2*(x*length + j*dx) + length
            v = 2*(h*length + j*dh) + length
            # 长方向坐标是整数，短方向若恰在半格可独立取任一侧。
            down = (u-1)//(2*length), (v-1)//(2*length)
            up = u//(2*length), v//(2*length)
            if up[0] <= CUT and down not in T and up not in T:
                return False
        return True
    return valid


class Range:
    def __init__(self, T, bnd, valid, bins, low_b, high_b):
        self.T, self.bnd, self.valid = T, bnd, valid
        self.B, self.lo, self.hi = bins, low_b, high_b
        self.memo = {}

    def single(self, r):
        if r >= self.B*(GAP+1):
            return set()
        if r not in self.memo:
            x = LEFT+r//self.B
            lo, hi = self.bnd.heights(self.lo, self.hi, self.bnd.tile(self.B, r))
            self.memo[r] = {(x, y) for y in range(lo, hi+1) if x > CUT or (x, y) in self.T}
        return self.memo[r]

    def allowed(self, r):
        # 首、末细格的相位都未知。第 j 个等距节点必在第 r 或 r+1 个细格。
        return self.single(r) | self.single(r+1)

    def path(self, m, a, b):
        """给定首末点在细格 a,b，逐段保留所有可能的末端格点。"""
        cur = self.single(a)
        if not cur:
            return False
        for j in range(1, m):
            r = a + j*(self.B*GAP + b-a)//(m-1)
            cur = {v for v in self.allowed(r) if any(self.valid(u, v) for u in cur)}
            if not cur:
                return False
            if LEFT+r//self.B > CUT:
                break
        return True

    def scan(self, limit=376):
        """先只按节点去除不可能的细格对，再逐段核对相邻节点。"""
        B = self.B
        ok = np.array([bool(self.allowed(i)) for i in range(B*(GAP+1))])
        i, k = np.mgrid[:B, :B].reshape(2, -1)
        out = []
        for m in range(2, limit+1):
            first, last = i, k
            for j in range(m):
                r = first + j*(B*GAP + last-first)//(m-1)
                keep = ok[r]
                first, last = first[keep], last[keep]
                if not len(first):
                    break
            for a, b in zip(first.tolist(), last.tolist()):
                if self.path(m, a, b):
                    out.append((self.lo, self.hi, m, a, b))
        return out


def refine(T, bnd, valid, bins, previous):
    """将有可能的区间三维同时平分，不改变任何绘图规则。"""
    work = {}
    for lo, hi, m, a, b in previous:
        mid = (lo+hi)//2
        for band in [(lo, mid), (mid, hi)]:
            work.setdefault(band, set()).update(
                (m, i, k) for i in (2*a, 2*a+1) for k in (2*b, 2*b+1))
    out = []
    for (lo, hi), cases in sorted(work.items()):
        sweep = Range(T, bnd, valid, bins, lo, hi)
        for m, a, b in sorted(cases):
            if sweep.path(m, a, b):
                out.append((lo, hi, m, a, b))
    return out


def report(bins, boxes):
    print('每列细分', bins, '保留小区间数', len(boxes),
          '点数', sorted({r[2] for r in boxes}),
          '带宽外界（十万分之一毫秒）', min(r[0] for r in boxes), max(r[1] for r in boxes))
    print('首末相位外界（单位为 1/'+str(bins)+' 格）',
          min(r[3] for r in boxes), 1+max(r[3] for r in boxes),
          min(r[4] for r in boxes), 1+max(r[4] for r in boxes), flush=True)


def padding(bins, boxes):
    """比较样本极值和首末点。两侧延伸长度各除以未知带宽，独立向外取界。"""
    lo = Q(min(r[0] for r in boxes), U)
    hi = Q(max(r[1] for r in boxes), U)
    first = [LEFT+Q(min(r[3] for r in boxes), bins), LEFT+Q(1+max(r[3] for r in boxes), bins)]
    last = [LAST+Q(min(r[4] for r in boxes), bins), LAST+Q(1+max(r[4] for r in boxes), bins)]
    def time(x):
        return 1 + 9*x/931
    left = ((Q(12700, 10000)-time(first[1]))/hi, (Q(12700, 10000)-time(first[0]))/lo)
    right = ((time(last[0])-Q(20806, 10000))/hi, (time(last[1])-Q(20806, 10000))/lo)
    for k, pair in zip(('左', '右'), (left, right)):
        assert Q(194, 100) < pair[0] <= pair[1] < Q(207, 100)
        print(k+'侧延长量除以带宽的外界（显示近似值）', *(f'{float(a):.8f}' for a in pair))


def original(path):
    if path.is_dir():
        folder = path / '论文与专利' if (path / '论文与专利').is_dir() else path
        path, = folder.glob('文献4_*.pdf')
    sys.path.insert(0, str(path.parent.parent / '支持材料' / '复算附件' / '程序' / '时延同源'))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '程序' / '时延同源'))
    import grid
    image, = (x.image for x in grid.source(path).pages[9].images if x.image.size == (757, 596))
    raw = np.asarray(image.convert('RGB'))
    g = decode(2, raw, grid, 1)
    assert np.array_equal(g, decode(2, raw, grid, 4))
    return red_cells(g)


def run(path):
    T = original(path)
    t, _ = samples(normal5(27*N), 10)
    bnd = Bounds(t)
    limits(bnd)
    valid = segments(T)
    boxes = []
    for lo in range(1800, 2800, 20):
        found = Range(T, bnd, valid, B0, lo, lo+20).scan()
        boxes.extend(found)
        if found:
            print('宽度区间', lo, lo+20, '留下', len(found), '点数', sorted({r[2] for r in found}))
    report(B0, boxes)
    assert {r[2] for r in boxes} == {100}
    for bins in (32, 64):
        bnd.tile.cache_clear()
        boxes = refine(T, bnd, valid, bins, boxes)
        report(bins, boxes)
    assert {r[2] for r in boxes} == {100}
    padding(MAX_BINS, boxes)
    # 必要检验仅用于排除。最后另给相容的实算例。
    xy, bw, _, _ = knots(t, 2)
    assert len(xy) == 100 and line(xy)[0] == T
    print('在保留的点数下直接重画。带宽', f'{bw:.10f}', '目标与重画红色格', len(T))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('请启用断言并去掉 -O 选项。')
    run(args.path.resolve())
