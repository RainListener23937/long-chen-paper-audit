"""独立于构造和正态假设，检验以表值为中心、共同起伏、低端筛选与两个均值能否并存。
python be_means.py 论文目录 输出目录
"""

import csv
import sys
from pathlib import Path
from fractions import Fraction as F
from grid import POS, XS, DIAM, np, counts, binary_erosion
from verify_be import be
from grid import images
from left_edge import edge, START


def forced(band):
    # 不预设高度上下限，别的颜色和黑轴都允许遮挡。
    may = binary_erosion(band.code != 7, DIAM) & ((XS >= 0) & (XS <= 931))[None, :]
    single = band.ink & (counts(may) == 1)
    need = (counts(single) > 0) & may
    return need, single


def evidence(band, only, condition):
    necessary, single = only
    hits = []
    for i, j in zip(*np.where(necessary)):
        x, h = int(XS[j]), int(band.h[i])
        if not condition(x, h):
            continue
        # 所有使用的中心都离读取窗口边缘足够远。
        assert 5 <= i < len(band.h) - 5
        v, w = np.where(single[i - 2 : i + 3, j - 2 : j + 3] & DIAM)
        hits.append([x, h, int(XS[j + w[0] - 2]), int(band.h[i + v[0] - 2])])
    return sorted(hits)


def main(src, out):
    b, e = be(src)
    bf, ef = forced(b), forced(e)
    mbl, mbh = F("1.2645"), F("1.2655")
    mel, meh = F("8.6465"), F("8.6475")
    cap = F(7, 5)
    raw = images(src)

    def left(p, color):
        h, lo, hi, _ = edge(raw[p], p, 2.0)
        visible = set(h[(lo[:, START] == color) & (hi[:, START] == color)])
        white = set(h[lo[:, START] == 7])
        return visible, white

    vb, wb = left(1, 1)
    ve, we = left(3, 6)
    # 各组既有低于中心的点，也有高于中心且必须跨组保留的点。
    assert {20, 49, 68} <= vb and {438, 458, 465} <= ve
    assert 1 + F(20 * 5, 733) < mbl and F(438 * 14, 733) < mel
    assert 1 + F(48 * 5, 733) > mbh and F(457 * 14, 733) > meh
    # 已知中心落在哪一个高度区间。沿该区间、倍率范围、中心舍入范围同时取最坏端点。
    from math import ceil

    def to_b(k, low, high):
        t1 = F(14 * (k - 1), 733) - meh
        t2 = F(14 * k, 733) - mel
        left = ceil((mbl - 1 + (t1 / high if high else 0)) * 733 / 5)
        right = ceil((mbh - 1 + t2 / low) * 733 / 5)
        assert set(range(left, right + 1)) <= wb
        print("E 高度", k, "必落 B 白格", left, right)

    def to_e(h, low, high):
        left = ceil((mel + low * (1 + F(5 * (h - 1), 733) - mbh)) * 733 / 14)
        right = ceil((meh + high * (1 + F(5 * h, 733) - mbl)) * 733 / 14)
        assert set(range(left, right + 1)) <= we
        print("B 高度", h, "必落 E 白格", left, right)

    to_b(465, cap, 2)
    to_b(458, 2, None)
    to_e(68, cap, 15)
    to_e(49, 15, 30)
    assert mel + 30 * (1 + F(5 * 67, 733) - mbh) > 14
    boundary = mel - cap * (mbh - 1)
    assert F(433 * 14, 733) < boundary
    extra = evidence(e, ef, lambda x, h: h <= 433)
    n = len(extra)
    assert n == 221
    first_tail = 12000 - n + 1
    assert POS[first_tail - 1] == 913 and np.searchsorted(POS, 914) + 1 == 11781
    tail = evidence(b, bf, lambda x, h: x >= 914)
    a = sum(row[1] for row in extra)
    d = sum(row[1] for row in tail)
    assert (a, len(tail), d) == (95173, 45, 2308)
    coef = F(5 * (d - len(tail)), 733) - n * (mbh - 1)
    assert coef < 0
    minimum = n * mel - F(14 * a, 733) + coef * cap
    maximum = 12000 * ((meh - mel) + cap * (mbh - mbl))
    assert minimum > F("32.57") > maximum == F("28.8")
    out.mkdir(exist_ok=True, parents=True)
    with (out / "第三对均值约束.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["用途", "组", "中心列", "中心高度", "独占色格列", "独占色格高度"])
        for kind, tag, rows in [
            ("低点", "E", extra),
            ("末尾", "B", tail),
        ]:
            w.writerows([[kind, tag, *r] for r in rows])
    print("倍率上界、临界值", float(cap), float(boundary))
    print("E必有低点及高度和、B末段必有点及高度和", n, a, len(tail), d)
    print("差值下界和舍入容许上界", minimum, float(minimum), maximum, float(maximum))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
