"""[4] 图 6(c,d)、图 7(c,d) 四处笔画的同一构造，非实测。复核不需要求解器。
用法 python3 -B 四图重画.py 项目根目录
"""
from collections import Counter
from decimal import Decimal as D, localcontext
from fractions import Fraction as Q
from pathlib import Path
import sys
import math
import numpy as np

from 密度上界 import read
from verify_cm import cm, compare_image

HERE = Path(__file__).resolve().parent
PI = D("3.1415926535897932384626433832795028841971694")


def knots(samples, unit, shift, span, x0, dx):
    """直接卷积。全部输入等权，用 38 位十进制分组求和，另将 12000 个数逐一代入。"""
    with localcontext() as ctx:
        ctx.prec = 38
        def dec(q):
            return D(q.numerator) / q.denominator
        width = dec(dx * Q(span, 931) * Q(231, 100))
        weights = [(D(t) / unit, n) for t, n in Counter(samples).items()]
        normalizer = D(733) / (3 * 12000 * width * (2*PI).sqrt())
        raw, xy = [], []
        for j in range(100):
            x = x0 + j*dx
            t = D(shift) + dec(x * Q(span, 931))
            h = normalizer * sum(n * (-((t-u)/width)**2 / 2).exp() for u, n in weights)
            raw.append(float(h))
            xy.append((math.floor(x), math.ceil(h)))
    times = np.asarray(samples, float) / unit
    grid = shift + (float(x0) + np.arange(100)*float(dx))*span/931
    vals = np.exp(-0.5*((grid[:, None]-times)/float(width))**2).sum(1)*float(normalizer)
    assert np.max(np.abs(vals - raw)) < 1e-8
    margin = min(abs(z-round(z)) for z in raw)
    print('带宽、纵坐标距最近整数的最小距离', float(width), margin)
    assert margin > .016
    return xy


def stroke(xy):
    """相邻节点至多相隔一列。逐行靠近哪端就取哪列，恰好居中统一取较高端。"""
    ink = set(xy)
    for (x, y), (u, v) in zip(xy, xy[1:]):
        assert x <= u <= x+1
        for h in range(min(y, v)+1, max(y, v)):
            col = x if (abs(h-y), -y) < (abs(h-v), -v) else u
            ink.add((col, h))
    return ink


def times(q, distinct):
    # 任意精度整数。第二次给第 j 项的共同整数加上 j/10^6。
    scale = 10**6 if distinct else 1
    unit = 10**9 * scale
    z = [n*scale + (j if distinct else 0) for j, n in enumerate(q, 1)]
    if distinct:
        assert len(set(z)) == len(q)
    c = [1484000000*scale + 15*n for n in z]
    m = [12304000000*scale + 23*n for n in z]
    ic = [i for i, t in enumerate(c) if t >= 1270000000*scale][:12000]
    im = [i for i, t in enumerate(m) if t >= 11920000000*scale][:12000]
    assert len(ic) == len(im) == 12000 and len(set(ic) & set(im)) == 11634
    print('共同整数的不同取值、两组共用项', len(set(z)), len(set(ic) & set(im)))
    return unit, ([c[i] for i in ic], [m[i] for i in im]), (ic, im)


def run(root):
    q = [int(s) for s in (HERE / '四图同源构造_非实测.csv').read_text(encoding='utf-8-sig').splitlines()[1:]]
    assert len(q) == 12366
    scatter = cm(root / '论文与专利')
    axes = [(1, 9, Q(93, 4), Q(16, 17)), (0, 14, Q(157577, 200), Q(1939, 2000))]
    target = [read(root, 'c'), read(root, 'd')]
    assert list(map(len, target)) == [1396, 889]
    old, reference = [], []
    for distinct in (False, True):
        unit, records, accepted = times(q, distinct)
        if not distinct:
            selected = accepted
        assert accepted == selected
        for j, (shift, span, x0, dx) in enumerate(axes):
            rec = records[j]
            print('CM'[j], '不同值、均值', len(set(rec)), sum(rec)/(12000*unit))
            h = np.array([math.ceil(Q((x-shift*unit)*733, span*unit)) for x in rec])
            compare_image(scatter[j], h)
            assert scatter[j].ink.sum() == [40363, 31943][j]
            if not distinct:
                old.append(h)
                xy = knots(rec, unit, shift, span, x0, dx)
                reference.append(xy)
            else:
                assert np.array_equal(h, old[j])
                # 互异版本用双精度全量求和。另有不涉及浮点数的扰动上界，见说明。
                width = float(dx * Q(span, 931) * Q(231, 100))
                t = np.asarray(rec, dtype=float)/unit
                xy = []
                for i in range(100):
                    x = x0+i*dx
                    y = float(shift + x*Q(span,931))
                    z = np.exp(-.5*((t-y)/width)**2).mean()*733/(3*width*math.sqrt(2*math.pi))
                    xy.append((math.floor(x), math.ceil(z)))
                assert xy == reference[j]
            ink = stroke(xy)
            print('密度色格、增漏', len(ink), len(ink ^ target[j]))
            assert ink == target[j]
    print('每个构造通过的四处色格', sum(len(z) for z in target) + sum(int(b.ink.sum()) for b in scatter))


if __name__ == '__main__':
    run(Path(sys.argv[1]))
