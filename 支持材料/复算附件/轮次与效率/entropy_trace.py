"""两幅熵图的末段约束和平台检验。判别式的证明、取值口径见《熵图.md》。"""
import argparse
import functools
import hashlib
import math
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
from PIL import Image
from review import emit, read_rasters, runs


SUN4 = "baae9372ea814967857543d262ad9f81b03ab700647c8eaf5d0cd5511c3b172a"
GRID = 1000
SCALE = 10**22
TERMS = 24


@functools.lru_cache(None)
def reduced_log(x):
    # 精确有理输入 1 <= x <= 2。u = (x-1)/(x+1) 属于 [0, 1/3]。
    # ln x = 2 * sum_{j>=0} u^(2j+1)/(2j+1)。
    assert 1 <= x <= 2
    u = (x-1)/(x+1)
    a, b = u.numerator, u.denominator
    aa, bb = a*a, b*b
    v = 0
    for j in range(TERMS):
        v += (2*SCALE*a)//(b*(2*j+1))
        a, b = a*aa, b*bb
    # 每项下取整，余项经 SCALE 放大后小于 1。
    assert 2*SCALE*Q(1, 3)**(2*TERMS+1)/(2*TERMS+1)/(1-Q(1, 9)) < 1
    return Q(v, SCALE), Q(v+TERMS+1, SCALE)


@functools.lru_cache(None)
def logarithm(x):
    k = 0
    x = Q(x)
    assert x > 0
    while x < 1:
        x *= 2
        k -= 1
    while x > 2:
        x /= 2
        k += 1
    low, high = reduced_log(x)
    times = [k*v for v in reduced_log(Q(2))]
    return low+min(times), high+max(times)


@functools.lru_cache(None)
def convex(x):
    x = Q(x)
    assert x >= 0
    if not x:
        return Q(1), Q(1)
    low, high = logarithm(x)
    return max(Q(0), x*low-x+1), x*high-x+1


def check_tail(n, bits, H1, c):
    # 把 q 所在区间全部包住。每个区间都取不利端点，绝不以抽样网格点代替区间。
    unit_lo, unit_hi = logarithm(2) if bits else (Q(1), Q(1))
    lnlo, lnhi = logarithm(n)
    D = lnlo - H1*unit_hi
    assert D > 0
    intervals = []
    for j in range(GRID):
        a, b = Q(j, GRID), Q(j+1, GRID)
        if b*(n+c) < c:
            continue
        r = max(Q(1), c*(1-b)/b)
        correction = convex(1+a*(r-1))[0]-convex(1-b)[1]*convex(r)[1]
        lower = convex(1-a)[0]*D+max(Q(0), correction)/n
        intervals.append((lower, a, b))
    minimum, start, stop = min(intervals)
    return (lnhi-minimum)/unit_lo, start, stop, len(intervals)


def compare_old(path, out):
    # 用支持材料中已经保存的原图裁片独立读取 2007 年旧图，无需联网。
    if hashlib.sha256(path.read_bytes()).hexdigest() != SUN4:
        raise ValueError("请指定项目原有的 latex/figs/sun4.png")
    image = np.asarray(Image.open(path).convert("L"))
    keys = "0 0.03 0.04 0.14 0.15 2 4 6 8 10 10.1 10.2 10.3 10.4 10.5 10.6 10.7".split()
    points = [(113, 423), (161, 422), (210, 119), (259, 30), (306, 31), (352, 31),
              (400, 32), (447, 32), (495, 33), (542, 37), (590, 90), (635, 123),
              (683, 166), (728, 269), (776, 329), (821, 430), (870, 430)]
    raw, old = [], {}
    for cutoff in (120, 147, 160, 180):
        pairs = []
        for x in range(124, 860):
            y = 423+(x-113)*8/757
            start = int(y)-2
            pts = np.flatnonzero(image[start:start+6, x] < cutoff)+start
            if 1 <= len(pts) <= 2 and abs(pts.mean()-y) <= 2:
                pairs.append((x, pts.mean()))
        fit = np.polyfit(*np.array(pairs).T, 1)
        base = np.polyval(fit, 113)
        top = np.flatnonzero(image[:30, 121] < cutoff).mean()
        for offset in (-1, 0, 1):
            for time, (xx, y) in zip(keys, points):
                x = xx+offset
                region = image[y-8:y+9, x-4:x+5]
                ll, rr = max(runs((region < cutoff).sum(1) >= 3), key=lambda pair:pair[1]-pair[0])
                center = (ll+rr)/2+y-8
                val = float(4*(np.polyval(fit, x)-center)/(base-top))
                raw.append((cutoff, offset, time, x, center, float(base), float(top), val))
                if cutoff == 160 and offset == 0:
                    old[Q(time)] = val
                if time == "10":
                    assert val >= 3.80
                elif time == "10.1":
                    assert val <= 3.38
                elif time == "10.5":
                    assert val > .9
    emit(out/"2007图4读图.csv", "灰度阈值 平移 横轴 检查列 纵坐标 零刻线起点 四刻线 熵bit", raw)
    return old


def compare_counts(H, old, out):
    result = []
    for year, sequence, n in [(2007, old, 15), (2014, H, 9)]:
        for time, obs in sequence.items():
            value = float(obs)
            factor = (math.log(2) if year == 2007 else 1)
            nearest = min(range(1, n+1), key=lambda k: abs(math.log(k)/factor-value))
            result.append((year, float(time), value, math.exp(value*factor), nearest,
                           abs(math.log(nearest)/factor-value)))
    emit(out/"有效节点数.csv", "年份 时标 原图熵 有效节点数 按熵最近的整数 均分熵与读数相差原图单位", result)


def plateau(H, out):
    # 保守使用 exp(-0.55)>0.576，允许表内时刻之间任意增熵的双机等量迁移。
    labels = [Q(z) for z in ["0.15", "2", "4", "6", "8", "9.6", "9.8"]]
    assert len({H[t] for t in labels}) == 1
    assert Q("2.165") <= H[labels[0]] <= Q("2.175")
    assert H[Q("10.2")] < Q(".55")
    p, r = Q(".206"), Q(".576")
    assert -p*logarithm(p)[0]-(1-p)*logarithm((1-p)/8)[0] < Q("2.16")
    assert logarithm(r)[1] < -Q(".55")
    assert logarithm(8)[1] < Q("2.16")
    last = Q("9.8")
    mu_last = Q(".4")/(1-p/r)
    rows = []
    for lo, hi in [(Q("2.16"), Q("2.18")), (Q("2.165"), Q("2.175"))]:
        for t0, t1 in zip(labels, labels[1:]):
            mu_end = mu_last+last-t1
            q = mu_end/(mu_end+t1-t0)
            prior_floor = logarithm(9)[0]-hi
            later_cap = logarithm(9)[1]-lo
            required = prior_floor**2 > q**3*later_cap**2
            rows.append((lo, hi, float(t0), float(t1), mu_end, q, prior_floor,
                         float(q)**1.5*float(later_cap), int(required)))
    emit(out/"平台分段.csv", "平台下沿 平台上沿 起始 终止 终止时平均剩余工作上限 q上界 起点散度下限 不迁移时起点散度上限 排除不迁移", rows)


def trajectory(H, old, out):
    assert H[Q("9.8")] >= Q("2.1675") and H[Q("10")] <= Q("1.89")
    assert old[Q("10")] >= 3.8 and old[Q("10.1")] <= 3.38 and old[Q("10.5")] > .9
    results = []
    for year, n, t0, t1, end, lower, upper in [
            (2014, 9, "9.8", "10", "10.2", "2.1675", "1.89"),
            (2014, 9, "9.8", "10", "10.3", "2.1675", "1.89"),
            (2014, 9, "9.8", "10", "10.36", "2.16", "1.89"),
            (2014, 9, "9.8", "10", "10.4", "2.16", "1.89"),
            (2007, 15, "10", "10.1", "10.5", "3.80", "3.38"),
            (2007, 15, "10", "10.1", "10.6", "3.80", "3.38"),
            (2007, 15, "10", "10.1", "10.7", "3.80", "3.38")]:
        c = (Q(end)-Q(t1))/(Q(t1)-Q(t0))
        cap, start, stop, count = check_tail(n, year == 2007, Q(upper), c)
        print(year, t0, t1, end, "起点熵上限", f"{float(cap):.9f}", "与读图下沿", lower)
        results.append((year, n, t0, t1, end, lower, upper, c, count, start, stop, cap, int(cap < Q(lower))))
    emit(out/"末段持续时间.csv", "年份 节点数 前一时刻 后一时刻 假定至少算到 起始熵下沿 第二点熵上沿 c 区间数 最弱区间起 最弱区间止 起始熵理论上界 排除", results)
    # 独立反例。允许在全部工作结束后继续补零，前四个点就可在一纵像素内同时容纳。
    x = np.array([.405, .40144090, .30799841, .30799841, .30799841, .30799841, .25981338, .2, .2])
    demo = []
    for stamp in ["9.8", "10", "10.1", "10.2", "10.3", "10.4"]:
        obs = float(H[Q(stamp)])
        y = np.maximum(0, x-float(Q(stamp)-Q("9.8")))
        if y.sum():
            prob = y[y>0]/y.sum()
            model = -float(np.dot(prob, np.log(prob)))
        else:
            model = 0.
        assert abs(model-obs) < 2.5/1291
        demo.append((stamp, obs, model, abs(model-obs), *[float(z) for z in y]))
    emit(out/"补零反例.csv", "时标 观测熵 反例熵 绝对差 " + " ".join(f"余量{j+1}" for j in range(9)), demo)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="文献 3 PDF 或论文目录")
    parser.add_argument("sun4", type=Path, help="已保存的 2007 年图 4，项目 latex/figs/sun4.png")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data, _ = read_rasters(args.source, args.out)
    H = data[3]
    old = compare_old(args.sun4, args.out)
    compare_counts(H, old, args.out)
    plateau(H, args.out)
    trajectory(H, old, args.out)


if __name__ == "__main__":
    main()
