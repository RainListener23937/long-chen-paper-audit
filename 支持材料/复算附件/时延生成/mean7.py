"""[4] 图 7 原色格约束的均值区间。项目根目录运行
python3 -B 支持材料/复算附件/时延生成/mean7.py .
外部输入只取原 PDF 的表 1 和图 7。程序不读时延序列、随机数或图 6。
"""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

from collections import Counter
from pathlib import Path
import math
import re
import sys
import numpy as np

# 各面板的图像尺寸、绘图原点、横轴下界和跨度（千分之一毫秒）、两倍纵轴上界
SIZES = ((763, 599), (751, 593), (757, 596), (755, 597))
ORIGINS = ((57, 551), (54, 550), (55, 550), (54, 550))
SCALE = ((500, 4500, 8), (1000, 5000, 7), (1000, 9000, 6), (0, 14000, 6))
LEGEND = np.s_[592:724, 701:921]
COLORS = (1, 4, 2, 6, 5)
XX = np.arange(-5, 937)
N = 10**7  # 以 10^-7 毫秒为输出单位
# TAIL、KTAIL 是首点相对界中几何级数两项的四倍，ERROR 是求和误差。
TAIL, KTAIL, ERROR = 6, 15, 1
J = np.arange(100, dtype=np.int64)


def decode(p, raw, grid, tol):
    """每片按原图像素解三色二值格，逐格检查上下界相同。重叠带供局部反演用。"""
    x0, y0 = ORIGINS[p]
    cols = np.arange(-2, 686)
    result = np.zeros((734, 932), np.uint8)
    for y1 in range(0, 734, 40):
        y2 = min(734, y1+40)
        rows = np.arange(math.floor(y0-grid.SY*y2)-8, math.ceil(y0-grid.SY*y1)+9)
        assert 0 <= rows[0] < rows[-1] < raw.shape[0]
        rgb = raw[rows[:, None], x0+cols, :]
        for k in range(3):
            lo, hi, h = grid.decode(rgb[:, :, k], rows+554-y0, cols, XX, tol)
            s = np.s_[y1-h[0]:y2-h[0], 5:937]
            assert np.array_equal(lo[s], hi[s]), '色格存在歧义'
            result[y1:y2] |= lo[s].astype(np.uint8) << k
    assert np.all(result[[0, 733], :] == 0) and np.all(result[:, [0, 931]] == 0)
    assert set(np.unique(result)) <= {0, 7, *COLORS}
    assert [(result[LEGEND] == c).sum() for c in COLORS] == [39]*5
    result[LEGEND] = 7
    return result


def inputs(root):
    """颜色反演只借用共用的格宽、面积投影和二值枚举函数。"""
    sys.path.insert(0, str(root / '支持材料/复算附件/程序/时延同源'))
    import grid
    doc = grid.source(root / '论文与专利')
    page = doc.pages[8]
    table = re.findall(r'(\d+)\.(\d{3})\s*ms', page.extract_text())
    assert len(table) == 20
    data = [int(m) * 1000 + int(n) for m, n in table]
    for p, size in enumerate(SIZES):
        page = doc.pages[8 if p == 0 else 9]
        image, = (o.image for o in page.images if o.image.size == size)
        rgb = np.array(image.convert('RGB'))
        g = decode(p, rgb, grid, 1)
        assert np.array_equal(g, decode(p, rgb, grid, 4))
        yield p, g, data[p::4]


def columns(g, color, free=False):
    """逐列列出可能容纳整段笔画的区间，允许被后画的颜色、刻度、图例遮住。"""
    target = g == COLORS[color]
    avail = np.isin(g, COLORS if free else COLORS[color:]) | (g == 0)
    avail[LEGEND] = True
    avail[[0, -1]] = False
    xval = np.where(target)[1]
    left, last = int(xval.min()), int(xval.max())

    def runs(x):
        mask = avail[:, x].copy()
        # 允许纵格 1 至 3 遗失拐角，前提是该列低带仍有可用格
        if mask[1:4].any():
            mask[1:4] = True
        dif = np.diff(np.r_[0, mask, 0])
        spans = list(zip(np.where(dif == 1)[0].tolist(), (np.where(dif == -1)[0] - 1).tolist()))
        visible = np.flatnonzero(target[:, x])
        if len(visible):
            spans = [(a, b) for a, b in spans if a <= visible[0] and visible[-1] <= b]
        return spans

    def connected(prev, now):
        return [(a, b) for a, b in now if any(y <= b + 1 and z >= a - 1 for y, z in prev)]

    paths = {left: runs(left)}
    end = left
    for x in range(left + 1, 931):
        paths[x] = connected(paths[x - 1], runs(x))
        if not paths[x]:
            break
        end = x
    assert end >= last
    for x in range(last - 1, left - 1, -1):
        paths[x] = connected(paths[x + 1], paths[x])
    # 不假定可见首列就是起点，逐列检查还能向左延伸多远。
    begin = left
    for x in range(left - 1, 0, -1):
        paths[x] = connected(paths[x + 1], runs(x))
        if not paths[x]:
            break
        begin = x
    low = np.zeros(932, dtype=np.int64)
    high = low.copy()
    for x in range(begin, end + 1):
        assert paths[x]
        low[x] = min(u for u, v in paths[x])
        high[x] = max(v for u, v in paths[x])
        assert x < 701 or x > 920 or high[x] < 592 or low[x] > 723
    return left, last, end, low, high, target, begin


def abscissa(panel, A, B, Q):
    """端点横格在 [A/Q,(A+1)/Q) 和 [B/Q,(B+1)/Q)。时间单位为 1/(1000 D) 毫秒。"""
    origin, span, top2 = SCALE[panel]
    D = 931 * 99 * Q
    X = (99 - J) * A + J * B
    low, high = X // (99 * Q), (X + 98) // (99 * Q)
    assert (high - low <= 1).all()
    lo = origin * D + span * X
    hi = lo + 99 * span
    dl = span * (B - A - 1)
    dh = span * (B - A + 1)
    assert np.all(0 < dl) and np.all(dl <= dh)
    return low, high, lo, hi, dl, dh, D, top2


def finish(centers, costs, dl, dh, D, top2):
    """转回毫秒。两行是第一矩的下界与负上界。乘大数前先转 Python 无界整数。"""
    den = 8 * 733 * (1000 * D)**2

    def adjust(r):
        r = int(r)
        return r * top2 * (dl if r >= 0 else dh) * N // den - ERROR

    lower = max(int(c) * 10000 + adjust(r) for c, r in zip(centers, costs[0]))
    upper = min(int(c) * 10000 - adjust(r) for c, r in zip(centers, costs[1]))
    return lower, upper


def coarse(panel, c, L, Z, l, h):
    """简单版本。每个端点列等分成 32 份，中间节点按各自列高独立放宽。"""
    Q = 32
    A, B = np.mgrid[0:Q, 0:Q].reshape(2, -1, 1)
    A += Q * L
    B += Q * Z
    x, y, lo, hi, dl, dh, D, t2 = abscissa(panel, A, B, Q)
    assert (lo[:, 99] >= c * D).all() and (hi[:, 0] <= c * D).all()
    lo -= c * D
    hi -= c * D
    v = np.maximum(h[x], h[y])
    u = np.minimum(l[x], l[y]) - 1
    r = 4 * (lo * np.where(lo < 0, v, u)).sum(1) - v[:, 0] * (-TAIL * lo[:, 0] + KTAIL * dh[:, 0])
    s = 4 * (hi * np.where(hi > 0, v, u)).sum(1) + v[:, -1] * (TAIL * hi[:, -1] + KTAIL * dh[:, 0])
    vals = [finish((c,), ((a,), (-b,)), int(d1), int(d2), D, t2)
            for a, b, d1, d2 in zip(r, s, dl[:, 0], dh[:, 0])]
    return min(a for a, b in vals), max(b for a, b in vals)


def links(L, Z, l, h, target):
    """相邻节点的必要条件，允许最近格平手时任取一边。"""
    knot_max = h.copy()
    if Z - L - 1 >= 99:
        # 步长至少一列，首末列只能是首末线段的一部分。
        # 端点离任一样本至少 2b，故首段上升、末段下降。
        for x in (L, Z):
            visible = np.flatnonzero(target[:, x])
            if len(visible):
                knot_max[x] = min(h[x], visible[0])
    edges = {}
    assert Z - L + 1 < 4 * 99
    for x in range(L, Z + 1):
        for y in range(x, min(Z + 1, x + 5)):
            a, b = np.mgrid[l[x]:knot_max[x]+1, l[y]:knot_max[y]+1].reshape(2, -1)
            d = y - x
            for k in range(x, y):
                t = 2 * (k - x) + 1
                w = a * (2 * d - t) + b * t
                ok = ((w >= 2 * d * (max(l[k], l[k+1]) - 1))
                      & (w <= 2 * d * (min(h[k], h[k+1]) + 1)))
                a, b = a[ok], b[ok]
            if len(a):
                edges[x, y] = a, b
    return edges


class Paths:
    """用所有仍允许的折线计算下界。上界同样处理，先把矩取负号。"""
    def __init__(self, panel, c, L, Z, l, h, target):
        self.panel = panel
        self.c = c
        self.edges = links(L, Z, l, h, target)
        self.cache = {}
        self.count = Counter()

    def transition(self, x, u, y, v):
        # 两个相邻时刻的可能列区间分别是 [x,u]、[y,v]，各有一至两列。
        key = x, u, y, v
        if key not in self.cache:
            choices = []
            for a in range(x, u + 1):
                for b in range(y, v + 1):
                    if (a, b) in self.edges:
                        r, s = self.edges[a, b]
                        choices.append((734 * (a-x) + r, 734 * (b-y) + s))
            answer = None
            if choices:
                previous, current = (np.concatenate(z) for z in zip(*choices))
                dest, inverse = np.unique(current, return_inverse=True)
                answer = previous, dest, inverse.reshape(-1)
            self.cache[key] = answer
        return self.cache[key]

    def path(self, A, B, Q):
        low, high, lo, hi, dl, dh, D, t2 = abscissa(self.panel, A, B, Q)
        # 以表值及横轴区间内每 0.1 毫秒为中心，所有界可同时使用。
        first = (int(hi[0]) + 100 * D - 1) // (100 * D)
        last = int(lo[99]) // (100 * D)
        c = np.unique(np.r_[100 * np.arange(first, last + 1), self.c])
        assert min(c) * D >= hi[0] and max(c) * D <= lo[99]
        W = np.concatenate((lo[:, None] - c * D, c * D - hi[:, None]), axis=1)
        weights = 4 * W
        weights[0, :len(c)] += TAIL * W[0, :len(c)] - KTAIL * dh
        weights[-1, len(c):] += TAIL * W[-1, len(c):] - KTAIL * dh
        offsets = 4 * np.maximum(0, W)
        # 每条路径全程绝对代价小于 10^17。不可达位置用 10^18，后续不会变成有效值。
        costs = np.arange(734)[:, None] * weights[0] - offsets[0]
        blank = np.full((1468, len(c) * 2), 10**18, dtype=np.int64)
        for j in range(1, 100):
            pair = self.transition(low[j-1], high[j-1], low[j], high[j])
            if pair is None:
                return None
            previous, dest, inv = pair
            pooled = blank[:len(dest)].copy()
            np.minimum.at(pooled, inv, costs[previous])
            costs = blank.copy()
            costs[dest] = pooled + (dest % 734)[:, None] * weights[j] - offsets[j]
        signed = costs.min(axis=0)
        if signed.max() > 10**17:
            return None
        bounds = finish(c, signed.reshape(2, -1), dl, dh, D, t2)
        if bounds[0] <= bounds[1]:
            return bounds

    def branch(self, A, B, Q):
        bounds = self.path(A, B, Q)
        if bounds is None:
            self.count['empty', Q] += 1
            return None
        if bounds[0] > self.c*10000 + 10000 or bounds[1] < self.c*10000 - 10000 or Q == 128:
            self.count['keep', Q] += 1
            return bounds
        self.count['split', Q] += 1
        sub = [self.branch(A*2+a, B*2+b, Q*2) for a in range(2) for b in range(2)]
        valid = [s for s in sub if s is not None]
        if valid:
            return min(a for a, b in valid), max(b for a, b in valid)


def arbitrary(p, g, j, m):
    """允许任何其他颜色盖住当前线，在原本能排除的组中检查结论是否保留。"""
    L, H, U, l, h, target, begin = columns(g, j, free=True)
    keep = []
    for first in range(begin, L + 1):
        for last in range(H, U + 1):
            x, y = abscissa(p, first, last, 1)[:2]
            # 高斯核在第 2 个步长处比首点高一倍以上，必要条件不成立就略过。
            if max(h[x[2]], h[y[2]]) <= 2 * (l[first] - 1):
                continue
            v = Paths(p, m, first, last, l, h, target).branch(first, last, 1)
            if v:
                keep.append((first, last, *v))
    assert keep
    first = sorted({row[0] for row in keep})
    last = sorted({row[1] for row in keep})
    return begin, U, first, last, min(row[2] for row in keep), max(row[3] for row in keep)


def show(n):
    return f'{n//N}.{n%N:07d}'


def main(root):
    print('仅用表 1 和图 7。二值反演每通道容差 1 与 4 的结果须一致。')
    print('面板及颜色 表值 可见首列 可见末列 允许最右列 简单下界 简单上界 联合下界 联合上界 分割后保留块数')
    first, final, ink = 0, 0, 0
    extra = []
    for p, g, table in inputs(root):
        for j, m in enumerate(table):
            L, H, U, l, h, target, begin = columns(g, j)
            assert begin == L
            ink += int(target.sum())
            broad, joint = [], []
            counter = Counter()
            for Z in range(H, U + 1):
                broad.append(coarse(p, m, L, Z, l, h))
                algo = Paths(p, m, L, Z, l, h, target)
                pair = algo.branch(L, Z, 1)
                counter.update(algo.count)
                if pair is not None:
                    joint.append(pair)
            assert joint
            rb = min(a for a, b in broad), max(b for a, b in broad)
            r = max(rb[0], min(a for a, b in joint)), min(rb[1], max(b for a, b in joint))
            assert r[0] <= r[1]
            c = m * 10000
            first += max(rb[0]-c, c-rb[1]) > 5000
            final += max(r[0]-c, c-r[1]) > 5000
            if max(r[0]-c, c-r[1]) > 5000:
                v = arbitrary(p, g, j, m)
                extra.append(('abcd'[p] + '红蓝绿青紫'[j], c, *v))
            num = sum(n for (status, q), n in counter.items() if status == 'keep')
            print('abcd'[p] + '红蓝绿青紫'[j], f'{m//1000}.{m%1000:03d}', L, H, U,
                  *map(show, rb), *map(show, r), num, flush=True)
    print(f'可见色格 {ink}，按表值两侧各放宽 0.0005 毫秒，简单界排除 {first} 组，联合界排除 {final} 组。')


    print('将上面已排除的组改为允许任意颜色遮挡。依次为列连通性给的最左和最右列、进一步放宽检验后尚余的首末列集合、均值下界与上界。')
    n = 0
    for name, c, begin, end, lefts, ends, a, b in extra:
        print(name, begin, end, lefts, ends, show(a), show(b))
        n += max(a-c, c-b) > 5000
    print(f'解除颜色覆盖顺序限制后仍排除 {n} 组。')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='项目根目录')
    parser.add_argument('--wide', action='store_true', help='把带宽相对步长范围从 1 至 4 放宽到 0.8 至 5')
    args = parser.parse_args()
    if args.wide:
        TAIL, KTAIL, ERROR = 8, 24, 1000
        print('敏感性检验，允许 0.8 至 5 个步长的带宽。')
    main(args.root.resolve())
