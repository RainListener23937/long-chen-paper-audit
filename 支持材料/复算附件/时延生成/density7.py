"""只用图6的生成数列及参数重画文献[4]图7，并与 PDF 嵌图逐格、逐像素核对。

python3 -B density7.py 项目根目录 [--csv 图7整块核对.csv]
同目录需要 normal5.py、replay.py。格点几何及二值反演沿用项目的 grid.py。
不读图6的拟合残差、图7的拟合参数、旧构造或任何预解码文件。
"""
from pathlib import Path
import argparse
import csv
import math
import sys

import numpy as np

N = 12000
# 图 6 的 20 个预定起点。只用于接入检查及整块错位对照，不能按图 7 逐条改动。
BLOCKS = (6, 0, 7, 1, 3, 8, 9, 13, 15, 17, 10, 19, 21, 23, 25, 2, 4, 6, 8, 10)
# 图 7 的坐标范围，(a) 图横轴最高为 5 毫秒。
AXES = ((0.5, 5, 4), (1, 6, 3.5), (1, 10, 3), (0, 14, 3))
COUNTS = ((9, 8), (10, 7), (9, 6), (7, 6))
ORIGINS = ((57, 551), (54, 550), (55, 550), (54, 550))
SIZES = ((763, 599), (751, 593), (757, 596), (755, 597))
COLORS = (1, 4, 2, 6, 5)  # 红蓝绿青紫，按表列自上而下
LABELS = ('none', 'WhirlpoolRSA', 'SHA1RSA', 'basic128rsa15', 'basic256')
LEGEND = np.s_[592:724, 701:921]
XX = np.arange(-5, 937)
HH = np.arange(0, 737)
PLOT = np.s_[:734, 5:937]


def knots(t, p, scale='mad'):
    """每条线只取同一组时延 t 和图幅 p。横轴、带宽及密度一次算定。"""
    t = np.asarray(t, float)
    assert t.shape == (N,)
    sigma = np.median(np.abs(t - np.median(t))) / 0.6744897501960817
    if scale == 'short':
        sigma = np.median(np.abs(t - np.median(t))) / 0.6745
    elif scale == 'sd':
        sigma = np.std(t, ddof=1)
    else:
        assert scale == 'mad'
    b = sigma * (4 / (3 * N)) ** 0.2
    u = np.linspace(t.min() - 2*b, t.max() + 2*b, 100)
    d = (t[None, :] - u[:, None]) / b
    d *= d
    d *= -0.5
    np.exp(d, out=d)
    f = d.mean(axis=1) / (b * math.sqrt(2 * math.pi))
    left, right, top = AXES[p]
    x = (u - left) * 931 / (right - left)
    y = f * 733 / top
    dx = float(np.min(np.abs(x - np.rint(x))))
    dy = float(np.min(np.abs(y - np.rint(y))))
    xy = list(zip(np.floor(x).astype(int).tolist(), np.ceil(y).astype(int).tolist()))
    return xy, float(b), dx, dy


def corners(xy):
    """看到差异后才作的诊断，正式逐格比较始终保留全体节点。"""
    return [(i+1, x, y) for i, (x, y) in enumerate(xy)
            if 0 < i < len(xy)-1 and xy[i-1] == (x-1, y) and xy[i+1] == (x, y-1)]


def line(xy):
    """返回两份格集。第一份按最近格，第二份把每个插值的相邻两格都计入。
    计算在无限平面做，只有画到图上才裁边。长方向每步一格，短方向若等距则偏向高端。
    """
    ink = set(xy)
    relaxed = set(xy)
    for (x, y), (u, v) in zip(xy, xy[1:]):
        assert u >= x
        dx, dy = u-x, abs(v-y)
        tall = dy > dx
        a, b = (dy, dx) if tall else (dx, dy)
        sign = 1 if v > y else -1
        for k in range(1, a):
            low, r = divmod(k*b, a)
            near = low + int(2*r > a or (2*r == a and sign > 0))
            high = low + int(r > 0)
            if tall:
                ink.add((x+near, y+sign*k))
                relaxed.update(((x+low, y+sign*k), (x+high, y+sign*k)))
            else:
                ink.add((x+k, y+sign*near))
                relaxed.update(((x+k, y+sign*low), (x+k, y+sign*high)))
    assert ink <= relaxed
    return ink, relaxed


def canvas(p, lines):
    """先画刻度，再按五种颜色顺序覆盖，最外框保留黑色。图例区只用于排除。"""
    g = np.full((734, 932), 7, np.uint8)
    nx, ny = COUNTS[p]
    for x in 931*np.arange(1, nx)//nx:
        g[:11, x] = g[-10:, x] = 0
    for y in (733*np.arange(1, ny)+ny-1)//ny:
        g[y, :10] = g[y, -11:] = 0
    over = ticks = 0
    for color, ink in zip(COLORS, lines):
        x, y = np.array(list(ink)).T
        inside = (x > 0) & (x < 931) & (y > 0) & (y < 733)
        x, y = x[inside], y[inside]
        old = g[y, x]
        ticks += int((old == 0).sum())
        over += int(((old != 7) & (old != 0)).sum())
        g[y, x] = color
    g[[0, 733], :] = 0
    g[:, [0, 931]] = 0
    return g, over, ticks


def raw_images(src, grid):
    doc = grid.source(src)
    for p, expected in enumerate(SIZES):
        page = doc.pages[8 if p == 0 else 9]
        image, = (obj.image for obj in page.images if obj.image.size == expected)
        yield np.array(image.convert('RGB'))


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


def project(p, raw, g, grid):
    """直接由候选时延画框、刻度、曲线，投回原嵌图。此步不读逆向解码结果。"""
    x0, y0 = ORIGINS[p]
    cols, rows = np.arange(-2, 686), np.arange(538)
    rgb = raw[y0-rows[:, None], x0+cols, :]
    wx = grid.area(cols, grid.BX, grid.SX, XX)
    wy = grid.area(-rows, grid.BY, grid.SY, -HH)
    assert np.allclose(wx.sum(1), 1) and np.allclose(wy.sum(1), 1)
    # 只舍去投影覆盖图例格的原像素（含部分覆盖）。横轴所在像素行保留。
    legend_x = wx[:, (XX >= 701) & (XX <= 920)].sum(1) > 0
    legend_y = wy[:, (HH >= 592) & (HH <= 723)].sum(1) > 0
    use = ~(legend_x & legend_y[:, None])
    sheet = np.full((len(HH), len(XX)), 7, np.uint8)
    sheet[PLOT] = g
    colored = (sheet != 0) & (sheet != 7)
    assert not np.any((wy @ colored @ wx.T > 0) & ~use)
    hy, hx = np.where(colored)
    assert np.allclose(wy.sum(0)[hy], grid.SY)
    assert np.allclose(wx.sum(0)[hx], grid.SX)
    err = np.zeros(use.shape)
    for k in range(3):
        predicted = 255 * (wy @ ((sheet & (1 << k)) != 0) @ wx.T)
        err = np.maximum(err, np.abs(predicted - rgb[:, :, k]))
    bad = use & (err >= 1)
    return int(use.sum()), int(bad.sum()), float(err[use].max())


def cells(g, c):
    y, x = np.where(g == c)
    return set(zip(x.tolist(), y.tolist()))


def by_block(i, z, samples, target):
    """每次只与该条曲线的实际色格比较。候选线不裁边、无遮盖、不罚多画。"""
    p, j = divmod(i, 5)
    ref = BLOCKS[i]
    for k in range(26):
        t, ix = samples(z, i, shift=(k-ref)*N)
        assert len(t) == len(ix) == N and k*N <= ix[0] <= ix[-1] < (k+2)*N
        xy, b, _, _ = knots(t, p)
        ink, wide = line(xy)
        yield ('abcd'[p], LABELS[j], ref, k, f'{b:.10f}', len(target),
               len(target-ink), len(target-wide))


def check_ends(z, samples, purple):
    """(a) 最后绘制的紫线可直接约束一项全局设定，无需假定软件默认值。"""
    t, _ = samples(z, 4)
    xy, b, _, _ = knots(t, 0)
    assert min(purple) == xy[0] == (502, 1) and max(purple) == xy[-1] == (830, 1)
    u, v = (t.min()-.5)*931/4.5, (t.max()-.5)*931/4.5
    c = b*931/4.5
    lower, upper = (830-v)/c, (u-502)/c
    assert 1.99795 < lower <= 2 <= upper < 2.01875
    print('  紫线最小值、最大值、带宽、端点原列坐标及单位带宽列数',
          t.min(), t.max(), f'{b:.12f}', f'{u:.8f}', f'{v:.8f}', f'{c:.8f}')
    print('  两侧相同延伸倍数的必要范围', f'{lower:.9f}', f'{upper:.9f}')


def local_shift(z, samples):
    """图 7(c) 的第 1 组多跳过一个原数。两组时延的多重集确有改变。"""
    t, ix = samples(z, 10)
    u, jx = samples(z, 10, shift=1)
    assert np.array_equal(ix[1:], jx[:-1]) and np.array_equal(t[1:], u[:-1])
    assert t[0] == 1.4179 and u[-1] == 1.4181
    assert knots(t, 2)[0] == knots(u, 2)[0]
    print('图 7(c) 红多跳过一个数，去掉', t[0], '加入', u[-1], '取整后节点全同')


def check(src, csv_name):
    if src.is_dir():
        folder = src / '论文与专利' if (src / '论文与专利').is_dir() else src
        src, = folder.glob('文献4_*.pdf')
    # 支持在原目录就地运行，也可将三份前向程序放在同一个单独目录。
    sys.path.insert(0, str(src.parent.parent / '支持材料' / '复算附件' / '程序' / '时延同源'))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '程序' / '时延同源'))
    import grid
    from normal5 import normal5
    from replay import samples, BLOCK

    assert tuple(BLOCK) == BLOCKS
    z = np.asarray(normal5(27*N))
    assert z.shape == (27*N,)
    local_shift(z, samples)
    all_rows = []
    margins = []
    totals = np.zeros(8, np.int64)
    band_controls = np.zeros(2, np.int64)
    nbadmax = 0.
    # 先从数列生成完整四图及诊断图，再打开论文的位图。
    plans = []
    for p in range(4):
        main = []
        diag = []
        control = [[], []]
        details = []
        for j in range(5):
            i = 5*p+j
            t, _ = samples(z, i)
            xy, _, dx, dy = knots(t, p)
            margins.append((dx, dy))
            assert min(y for x, y in xy) == 1
            main.append(line(xy)[0])
            assert all(0 < x < 931 and 0 < y < 733 for x, y in main[-1])
            turn = corners(xy)
            skips = {a[0] for a in turn}
            diag.append(line([v for r, v in enumerate(xy, 1) if r not in skips])[0])
            if turn:
                details.append((LABELS[j], turn))
            for out, scale in zip(control, ('short', 'sd')):
                out.append(line(knots(t, p, scale)[0])[0])
        pred, over, ticks = canvas(p, main)
        assert np.all(pred[LEGEND] == 7)
        amended = canvas(p, diag)[0]
        count = sum(map(len, main))
        plans.append((pred, over, ticks, amended, count, details, control))
    for p, raw in enumerate(raw_images(src, grid)):
        print('图 7(' + 'abcd'[p] + ')', flush=True)
        pred, over, ticks, amended, count, details, control = plans[p]
        for label, turn in details:
            print('  先向右一格再向下一格的中间点（节点从 1 计）', label, turn)
        n, bad, peak = project(p, raw, pred, grid)
        n2, bad2, peak2 = project(p, raw, amended, grid)
        assert n == n2 == 354170 and bad2 == 0
        nbadmax = max(nbadmax, peak2)
        print('  回投像素数、通道差至少 1 的像素数（原规则、诊断规则）、最大通道差',
              n, bad, bad2, f'{peak:.8f}', f'{peak2:.8f}', flush=True)
        g = decode(p, raw, grid, 1)
        assert np.array_equal(g, decode(p, raw, grid, 4))
        assert np.array_equal(amended, g)
        assert np.all(g[pred != g] == 7)
        targets = [cells(g, c) for c in COLORS]
        if p == 0:
            check_ends(z, samples, targets[4])
        hits = sum(len(T) for T in targets)
        miss = sum(len(T-cells(pred, c)) for c, T in zip(COLORS, targets))
        extra = sum(len(cells(pred, c)-T) for c, T in zip(COLORS, targets))
        assert not miss and extra == int(np.count_nonzero(g != pred))
        assert extra == [0, 0, 0, 3][p]
        assert count - over == hits+extra
        totals += (hits, miss, extra, over, ticks, n, bad, bad2)
        print('  原格、漏格、多格、线间遮挡、压住刻度格', hits, miss, extra, over, ticks)
        for j, T in enumerate(targets):
            rows = list(by_block(5*p+j, z, samples, T))
            designated = next(r for r in rows if r[2] == r[3])
            others = [r for r in rows if r[2] != r[3]]
            assert designated[6] == designated[7] == 0
            print(' ', LABELS[j], '原格、预定块号、预定漏格、其余块最少漏格（原规则、放宽）',
                  len(T), designated[2], designated[6], *(min(r[k] for r in others) for k in (6, 7)))
            all_rows.extend(rows)
        for j, lines in enumerate(control):
            gc = canvas(p, lines)[0]
            band_controls[j] += sum(len(T ^ cells(gc, c)) for c, T in zip(COLORS, targets))
    print('合计原格、漏格、多格、线间遮挡、刻度、原图像素、原规则超差、诊断超差', *totals)
    print('诊断规则最大通道差', f'{nbadmax:.9f}')
    print('2000 节点横纵坐标各距最近整数至少', *np.min(margins, axis=0))
    print('MAD 分母改 0.6745 或用样本标准差，逐色对称差之和', *band_controls)
    alternatives = [r for r in all_rows if r[2] != r[3]]
    best = [min(r[k] for r in alternatives) for k in (6, 7)]
    print('其他整块共', len(alternatives), '最少漏格（原规则、放宽）', *best)
    assert len(alternatives) == 500 and best == [295, 69]
    assert totals.tolist() == [22584, 0, 3, 103, 5, 1416680, 8, 0]
    if csv_name:
        with Path(csv_name).open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(('图7分图', '颜色所列组别', '图6所用起点块', '尝试起点块',
                             '带宽毫秒', '原色格', '单向漏格', '宽松单向漏格'))
            writer.writerows(all_rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, help='项目根目录、论文目录或文献 4 的 PDF')
    parser.add_argument('--csv', type=Path, help='可选的 520 行分块比较结果')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('请启用断言并去掉 -O 选项。')
    check(args.path.resolve(), args.csv)
