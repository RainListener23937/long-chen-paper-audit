"""只读文献 [4] 中两幅绿色密度曲线及表 1。运行 python3 -B 绿线均值.py 项目根目录。"""
import os
import re
import sys
from fractions import Fraction as Q
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import factorial
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np

SHA = '997ea21629504da6f5bd0214822e02f389867051d9a223c8ca5452c8ca2d8b78'


def green(grid, page, panel):
    """分别以误差 1 和 4 反算三通道，正向投影只查像素支撑完全落在所读格内的区域。"""
    x0, y0, size, first, last, count = (
        (57, 551, (763, 599), 133, 284, 1475) if panel == 'a' else
        (54, 550, (751, 593), 130, 266, 1399))
    image, = [im.image for im in page.images if im.image.size == size]
    raw = np.asarray(image.convert('RGB'), float)
    columns = np.arange(120, 301)
    rows = np.arange(y0-540, y0+6)
    heights = np.arange(734)
    native = np.empty((len(heights), len(columns), 3), np.uint8)
    for tol in (1, 4):
        for k in range(0, len(columns), 32):
            block = columns[k:k+32]
            xs = np.arange(block[0]-18, block[-1]+19)
            u = np.arange(int(block[0]*grid.SX)-6, int(block[-1]*grid.SX)+7)
            for channel in range(3):
                observed = raw[rows[:, None], x0+u, channel]
                lo, hi, h = grid.decode(observed, rows+554-y0, u, xs, tol)
                use = (h >= 0) & (h <= 733)
                assert np.array_equal(h[use], heights)
                values = lo[use, 18:-18]
                assert np.array_equal(values, hi[use, 18:-18])
                part = native[:, k:k+len(block), channel]
                if tol == 1:
                    part[:] = values
                else:
                    assert np.array_equal(part, values)
    u = np.arange(int(columns[0]*grid.SX)-2, int(columns[-1]*grid.SX)+3)
    wx = grid.area(u, grid.BX, grid.SX, columns)
    wy = grid.area(rows, y0+grid.BY, grid.SY, -heights)
    ok_x = wx.sum(1) > 1-1e-10
    ok_y = wy.sum(1) > 1-1e-10
    original = raw[rows[ok_y, None], x0+u[ok_x]]
    rendered = np.stack([255*wy[ok_y]@native[:, :, k]@wx[ok_x].T for k in range(3)], axis=2)
    err = float(abs(rendered-original).max())
    assert err < 1
    y, j = np.where((native == [0, 1, 0]).all(axis=2))
    x = columns[j]
    assert (x.min(), x.max(), len(x)) == (first, last, count)
    bands = []
    for i in range(first, last+1):
        r = y[x == i]
        assert len(r) and np.all(np.diff(r) == 1)
        bands.append((int(r[0]), int(r[-1])))
    print(f'图 7({panel}) 列 {first} 至 {last}，共 {count} 绿格。'
          f'回投 {original.size//3} 个像素，三通道最大误差 {err:.9f}。')
    print('前四列', bands[:4])
    return first, bands


def midpoints(bands):
    """折线经过两相邻列正中间时的必要高度范围。"""
    return [(max(b, d)-1, min(e, f)+1)
            for (b, e), (d, f) in zip(bands, bands[1:])]


def first_gap(bands):
    """若第一段至少跨 3 列，前三个半整数处须是等差数列，且向前外推半步为整数。"""
    m = midpoints(bands)[:3]
    lo, hi = m[0][0]+m[2][0], 2*m[1][1]
    lo2, hi2 = 2*m[1][0], m[0][1]+m[2][1]
    if lo <= hi:
        assert lo2 == hi2
        a, b = m[0][1], m[1][0]
        assert (3*a-b) % 2 == 1
    print('前三个半列区间', m, '故等距步长 d < 3 格。')


def short_check(bands):
    """图 7(b) 只需前十个等距节点。表列值不参与判定。"""
    bounds = midpoints(bands)
    start = Q(7, 5)
    # 坐标 x_j = floor(a+jd)。对所有关于 a 的半开区间取交集，得到每对 i<j 对 d 的严格不等式。
    # 用纯整数比较分数。每个串的步长区间与 [7/5,3) 有非空交集，才继续看纵坐标。
    paths = []
    for jumps in product((1, 2, 3), repeat=9):
        x = [0]
        for jump in jumps:
            x.append(x[-1]+jump)
        low, high = start, Q(3)
        for j in range(1, 10):
            low = max(low, max(Q(x[j]-x[i]-1, j-i) for i in range(j)))
            high = min(high, min(Q(x[j]-x[i]+1, j-i) for i in range(j)))
            if low >= high:
                break
        else:
            paths.append(x)
    assert len(paths) == 168

    @lru_cache(None)
    def allowed(i, j, y):
        values = set()
        for z in range(bands[j][0], bands[j][1]+1):
            m = 2*(j-i)
            for r in range(i, j):
                k = 2*(r-i)+1
                lo, hi = bounds[r]
                if not m*lo <= (m-k)*y+k*z <= m*hi:
                    break
            else:
                values.add(z)
        return values

    counts = [0]*10
    for path in sorted(paths):
        values = set(range(bands[0][0], bands[0][1]+1))
        counts[0] += 1
        for k, (i, j) in enumerate(zip(path, path[1:]), 1):
            values = set().union(*(allowed(i, j, y) for y in values))
            if not values:
                break
            counts[k] += 1
    assert counts == [168, 116, 44, 11, 11, 9, 3, 1, 1, 0]
    print('检查 7/5 ≤ d < 3，枚举 3 的 9 次方种列差，余下列号串', len(paths))
    print('检查到各节点时仍相容的完整列号串', counts)
    return start


def verify(panel, first, bands, table):
    first_gap(bands)
    dmax = Q(3) if panel == 'a' else short_check(bands)
    floor, span, scale = ((Q(1,2), Q(9,2), Q(4)) if panel == 'a' else
                          (Q(1), Q(5), Q(7,2)))
    dx, dy = span/931, scale/733
    w = len(bands)*dx
    c = w/2
    q = [max(0, b-2) for b, _ in bands]
    q[0] = q[-1] = 0
    cost = sum(max(0, e-b+2) for (_, e), (b, _) in zip(bands, bands[1:]))
    err = dx**2*dy*cost/3
    area = dx*dy*sum(q)
    moment = dx*dy*sum((floor+dx*(i+Q(1,2)))*height
                       for i, height in enumerate(q, first))-err
    assert floor+first*dx+c > dmax*dx
    continuous = moment-c*(1-area)
    discrete = (moment+c*area)*Q(1000,1001)-c-dmax*dx/2
    print('列数、下界行高和、逐列下降项和', len(q), sum(q), cost)
    for label, value in [('单格宽',dx),('半宽', c),('面积下界',area),
                         ('一阶矩扣减',err), ('一阶矩下界',moment),
                         ('连续对称单峰核下界',continuous),
                         ('等距取点对称单峰核下界',discrete)]:
        print(f'{label} {value} 约 {float(value):.12f}')
    print(f'均值表值 {float(table):.3f}，放宽上沿 {float(table)+.0005:.4f}。')
    assert moment >= continuous >= discrete > table+Q(1,2000)
    print(f'等距界超出表值上沿 {float(discrete-table-Q(1,2000)):.10f} 毫秒。')


    # 附加灵敏度检验。只用前三个分界给出的 d < 3。高斯核时容许横坐标改为四舍五入。
    z = 2*Q(31415,10000)**2*Q(25,64)
    assert sum(z**k/factorial(k) for k in range(19)) > 2200
    qmax = Q(1,2200)
    drift = Q(4,10**5)
    assert 2*qmax/(1-qmax) < Q(1,1000)
    assert 4*Q(3142,1000)*Q(15,931)*Q(25,64)*qmax/(1-qmax)**2 < drift
    c0 = c+3*dx
    assert floor+(first-Q(1,2))*dx+c0 > 3*dx
    for offset in [Q(0), Q(1,2)]:
        bound = (moment+area*(c0-offset*dx)-drift)*Q(1000,1001)-c0
        print(f'高斯核额外检验，横坐标加 {offset} 后向下取整，'
              f'均值下界 {bound} 约 {float(bound):.12f}。')
        assert bound > table+Q(1,2000)


def main(root):
    sys.path.insert(0, str(root/'支持材料'/'复算附件'/'程序'/'时延同源'))
    import grid
    src, = (root/'论文与专利').glob('文献4_*.pdf')
    assert sha256(src.read_bytes()).hexdigest() == SHA
    doc = grid.source(src)
    table = re.findall(r'(?<![\d.])(\d+\.\d{3})\s*ms\b', doc.pages[8].extract_text())
    assert table[8:10] == ['1.268', '1.859']
    for k, panel in enumerate(('a', 'b')):
        first, bands = green(grid, doc.pages[8+k], panel)
        verify(panel, first, bands, Q(table[8+k]))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
