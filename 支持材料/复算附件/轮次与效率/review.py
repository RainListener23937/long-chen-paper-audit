"""复核 Entropy 2014 图 1–5 中的均值和熵轨迹。使用方式见同目录说明。"""
from __future__ import annotations
from fractions import Fraction as Q
from decimal import Decimal as D, getcontext
from pathlib import Path
import argparse
import itertools
import hashlib
import math
import csv
import numpy as np
from pypdf import PdfReader


DIGEST = "b66b6ac564103feabcda0af20971af35331bd34ca8907344997c7530773abe9b"
NAMES = ("TTVBLB", "GABLB", "MEMBLB")
TASKS = (20, 40, 60, 80, 100, 200)
ERRORS = [(0, 0), (1, Q(1, 1000)), (2, Q(2, 1000)), (5, Q(1, 100)), (10, Q(2, 100))]
PERMS = list(itertools.permutations(range(3)))
getcontext().prec = 75


def format_cell(item):
    if isinstance(item, (float, Q)):
        return f"{float(item):.9f}"
    return str(item)


def emit(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header.split())
        for row in rows:
            writer.writerow([format_cell(item) for item in row])


def runs(mask):
    idx = np.flatnonzero(mask)
    return [(int(i[0]), int(i[-1])) for i in
            np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(i)]


def read_rasters(source, out):
    # 沿用同一版论文逐图的纵轴标定，逐行检查方块宽度、红圆直径和柱顶的五行描边。
    if source.is_dir():
        files = list(source.glob("文献3*.pdf"))
        if len(files) != 1:
            raise ValueError("请传入文献 3 的 PDF 或只含一份该文献的论文文件夹")
        source = files[0]
    if hashlib.sha256(source.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("文献版本与本脚本的读图坐标不符")
    pdf = PdfReader(source)
    objects = []
    for pno in (15, 16, 17):
        page = pdf.pages[pno-1]
        for key, ref in page["/Resources"]["/XObject"].items():
            obj = ref.get_object()
            assert obj["/Subtype"] == "/Image"
            assert set(obj) == {"/BitsPerComponent", "/ColorSpace", "/Filter", "/Height",
                                "/Subtype", "/Type", "/Width"}
            objects.append((pno, int(key[3:]), obj["/Width"], obj["/Height"], obj["/Filter"],
                            obj["/BitsPerComponent"], obj["/ColorSpace"][0]))
    emit(out/"原图对象.csv", "PDF页序 图块Im 宽 高 滤镜 分量位数 色彩空间", sorted(objects))
    tiles = {int(image.name.split(".")[0][2:]): np.asarray(image.image.convert("RGB"))
             for page in pdf.pages[14:17] for image in page.images}
    assert sorted(tiles) == list(range(1, 29))
    bars = {4: {}, 5: {}}
    data = {1: {}, 2: {}, 3: {}}
    rows = []
    for f, (start, final, x0, y0, top) in enumerate((
            (1, 5, 236, 1794, 72), (6, 11, 235, 1379, 88),
            (12, 16, 261, 1379, 88), (17, 22, 323, 1862, 138),
            (23, 28, 275, 1830, 106)), 1):
        image = np.vstack([tiles[j] for j in range(start, final + 1)])
        black = image.max(axis=2) < 50
        red = (image[:, :, 0] > 200) & (image[:, :, 1:].max(axis=2) < 30)
        blue = (image[:, :, 2] > 200) & (image[:, :, :2].max(axis=2) < 30)
        assert runs(black[:, x0])[0][0] + 3 == top
        assert (y0 - 3, y0 + 3) in runs(black[:, x0 + 28])
        if f in (4, 5):
            for j, n in enumerate(TASKS):
                group = []
                for k, xstart in enumerate((414, 516, 619) if f == 4 else (365, 466, 569)):
                    x = xstart + 388 * j
                    y = runs(black[:y0-7, x])[-1][0]
                    assert black[y:y+5, x-8:x+9].all() and not black[y-1, x-8:x+9].any()
                    assert (black, red, blue)[k][y+5, x-8:x+9].all()
                    value = Q(y0-y-2, y0-top) * (1200 if f == 4 else 1)
                    group.append(value)
                    rows.append((f, n, NAMES[k], x, y, y+2, value, "ms" if f == 4 else "比例"))
                bars[f][n] = tuple(group)
        elif f == 3:
            labels = "0 0.03 0.04 0.14 0.15 2 4 6 8 9.6 9.8 10 10.1 10.2 10.3 10.4".split()
            for k, time in enumerate(labels):
                x = 261 + round(2659 * k / 15)
                sx = x + (9 if k == 0 else -9 if k == 15 else 0)
                left, right = runs(black[:y0-3, sx])[-1]
                if left == 1360:
                    center = Q(y0)
                else:
                    assert right-left == 37
                    center = Q(left+right, 2)
                entropy = (y0-center)*Q(5, 2*(y0-top))
                data[3][Q(time)] = entropy
                rows.append((f, time, "H", sx, left, center, entropy, "nat"))
        else:
            xx = ([236, 461, 686, 911, 1136, 1361, 1586, 1811, 2036, 2262, 2487]
                  if f == 1 else [235, 575, 916, 1257, 1598, 1939, 2280, 2621, 2962, 3304])
            nodes = ([1] if f == 1 else []) + list(range(2, 21, 2))
            for n, x in zip(nodes, xx):
                left, right = runs(red[:, x])[-1]
                assert right-left == 42
                center = Q(left+right, 2)
                sx = x+18 if n <= 2 else x-6 if n == 20 else x
                if n <= 2:
                    pieces = [(l, r) for l, r in runs(black[:, sx])
                              if center-20 <= l <= r <= center+20]
                    assert len(pieces) == 2 and pieces[-1][1]-pieces[0][0] == 37
                    square = Q(pieces[0][0]+pieces[-1][1], 2)
                else:
                    visible = runs(black[:y0-8, sx])[-1]
                    square = Q(visible[1])-Q(37, 2)
                    assert f != 2 or visible[1]-visible[0] == 37
                data[f][n] = {}
                for label, point, px in (("MEMBLB", square, sx), ("TTVBLB", center, x)):
                    value = (y0-point)*Q(160 if f == 1 else 1, (y0-top)*(1 if f == 1 else 2))
                    if f == 2:
                        value += Q(2, 5)
                    data[f][n][label] = value
                    rows.append((f, n, label, px, point-(Q(37, 2) if label == "MEMBLB" else 21),
                                 point, value, "ms" if f == 1 else "比例"))
    emit(out/"逐点读图.csv", "图 横轴 序列 检查列 标记或描边上沿 纵坐标 读数 单位", rows)
    return data, bars


def grouped(T, E, perm, dt, de):
    bounds = [(t-dt, t+dt, E[j]-de, E[j]+de) for t, j in zip(T, perm)]
    assert all(0 < lo <= hi and 0 < a <= b < 1 for lo, hi, a, b in bounds)
    U = min(hi*b for lo, hi, a, b in bounds)
    q = max([Q(1)] + [1/(1-a)-U/(lo-U) for lo, hi, a, b in bounds if lo*a > U])
    peak = max([Q(0)] + [(lo-U)/(1-a) for lo, hi, a, b in bounds if lo*a > U])
    spread = max([Q(1)] + [(lo-U)/(U*(1-a)) for lo, hi, a, b in bounds
                         if lo*a > U and a*(2*lo-U) >= lo])
    return bounds, U, q, peak, spread


def dec(x):
    return D(x.numerator)/D(x.denominator)


def witness(U, q, bound):
    # 给定本组统一的 U 和各算法相同的轮数 q，先定目标均值，再解一个单调方程。
    lo, hi, a, b = bound
    if lo*a <= U:
        T = max(lo, U/b)
        E = U/T
        assert lo <= T <= hi and a <= E <= b
        z = peak = dec(T)
    else:
        T, E = lo, a
        assert q >= 1/(1-E)-U/(T-U)
        l, r = dec(U), dec(T)
        for _ in range(220):
            z = (l+r)/2
            peak = q*dec(T)-(q-1)*z
            if dec(U)*((q-1)/z+1/peak)/q >= dec(E):
                l = z
            else:
                r = z
    assert dec(U) <= z and z <= peak + D("1e-60")
    assert abs(((q-1)*z+peak)/q-dec(T)) <= D("1e-60")
    assert abs(dec(U)*((q-1)/z+1/peak)/q-dec(E)) <= D("1e-60")
    return tuple(f"{x:.15f}" for x in [dec(U), z, peak, dec(T), dec(E)])


def audit_bars(bars, out):
    rows, inverse, examples, paired, variation = [], [], [], [], []
    for dt, de in ERRORS:
        for perm in PERMS:
            code = "".join("TGM"[j] for j in perm)
            group = {}
            for n in TASKS:
                T, E = bars[4][n], bars[5][n]
                bounds, U, q, peak, spread = grouped(T, E, perm, dt, de)
                group[n] = bounds, U, q
                rows.append((dt, de, code, n, U, q, math.ceil(q), peak, spread))
                if perm != PERMS[0]:
                    continue
                for h, l in itertools.permutations(range(3), 2):
                    # 同轮内各算法共用 u_i，但不同轮可以改变。
                    a, b = 1-E[h]+de, 1-E[l]-de
                    k = (T[l]+dt)/(T[h]-dt)
                    ratio = (1-k+math.sqrt((1-k)**2+4*a*k*b))/(2*a)
                    if ratio > 1:
                        paired.append((dt, de, n, NAMES[h], NAMES[l], ratio))
                if n in (100, 200):
                    t, e = T[2]-dt, E[2]-de
                    for s in [1, 1.1, 1.25, 1.5, 2]:
                        c = 4*math.sqrt(s)/(1+math.sqrt(s))**2
                        limit = float(U)/c
                        if limit < t:
                            variation.append((dt, de, n, s, limit, (float(t)-limit)/float(1-e),
                                              1/float(1-e)-s*limit/(float(t)-limit)))
            required = math.ceil(max(entry[2] for entry in group.values()))
            inverse.append((dt, de, code, *[math.ceil(group[n][2]) for n in TASKS], required))
            if perm in PERMS[:2] and dt in (0, 10):
                for n, (bounds, U, _) in group.items():
                    for j in range(3):
                        examples.append((dt, de, code, n, NAMES[j], NAMES[perm[j]], required,
                                         *witness(U, required, bounds[j])))
    emit(out/"图4和5逐档.csv", "时间误差 效率误差 效率标签排列 任务数 U上限 轮数实界 最低整轮数 单次时间下界ms 至少一算法单轮最长最短比下界", rows)
    emit(out/"图4和5轮数.csv", "时间误差 效率误差 效率标签排列 20 40 60 80 100 200 同轮数最小值", inverse)
    emit(out/"图4和5可行构造.csv", "时间误差 效率误差 效率标签排列 任务数 时间柱 效率柱 轮数q 共同u 前q减1轮各耗时 末轮耗时 时间均值 效率均值", examples)
    emit(out/"图4和5基准逐轮可变.csv", "时间误差 效率误差 任务数 算法H 算法L 相对均值最大双向倍数下界", paired)
    emit(out/"图4和5基准浮动.csv", "时间误差 效率误差 任务数 基准极差倍数上限 基准均值上限 单次时间下界ms 轮数实界", variation)
    for dt, de in ERRORS:
        subset = [r for r in inverse if r[0] == dt]
        weak = max(min(x[j] for x in subset) for j in range(3, 9))
        print(f"图 4、5  误差 ±{dt} ms 与 ±{float(de):.3f}  原标签、统一改签和逐档改签的最低轮数",
              subset[0][-1], min(x[-1] for x in subset), weak)


def audit_lines(data, out):
    groups = []
    for dt, de in [(Q(1, 2), Q(2, 1000)), (Q(1), Q(1, 100)), (Q(2), Q(2, 100))]:
        for n in range(2, 21, 2):
            for algorithm in ("MEMBLB", "TTVBLB"):
                t = data[1][n][algorithm]+dt
                e = data[2][n][algorithm]+de
                mu = data[1][1][algorithm]-dt
                for m in (n, n-1):
                    U = m*t*e
                    v = max(1, mu/U)
                    groups.append((dt, de, n, algorithm, m, mu, t, e, U,
                                   math.sqrt(v-1), (math.sqrt(v)+math.sqrt(v-1))**4,
                                   (t-mu)/(1-e) if m == 1 else ""))
    emit(out/"图1和2串行基准.csv", "时间误差 效率误差 节点数 算法 处理器数 串行均值下沿 时间上沿 效率上沿 固定串行上限 变异系数下界 串行最大最小比下界 单次最短时间上限", groups)


def one_worker(data, out):
    # 若处理器仅计一台工作节点，串行 S_i 和双节点时间 X_i 满足 S_i <= X_i。
    # 限制条件为 1 < k, 0 < e < 1/k 且 k+e <= 2。配套说明给出紧界推导。
    rows = []
    for dt, de in [(Q(1, 2), Q(2, 1000)), (Q(1), Q(1, 100)), (Q(2), Q(2, 100))]:
        for alg in ("MEMBLB", "TTVBLB"):
            s = data[1][1][alg]-dt
            t = data[1][2][alg]+dt
            e = data[2][2][alg]+de
            k = t/s
            assert 1 < k and 0 < e < 1/k and k+e <= 2
            a = float(e)/(1+math.sqrt(1-k*e))
            R = float((1-e)/(k-1))/a**2
            p = (float(e)-a)/(1-a)
            L = float(s)/(R*p+1-p)
            high = R*L
            assert 0 < p < 1 and 0 < a < e
            assert abs((1-p)*L+p*high-s) < 1e-10
            assert abs((1-p)*(L/a)+p*high-t) < 1e-10
            assert abs((1-p)*a+p-e) < 1e-10
            rows.append((dt, de, alg, s, t, e, k, R, 1-p, L, L/a, high))
            assert s >= 126 and t <= 140 and e <= Q(451, 1000)
    # 用无需读图小数的外扩区间，验证大于 70 的直接证明。
    K, e0, h = Q(10, 9), Q(451, 1000), Q(71, 5)
    assert 4*h > (K+h*e0)**2
    assert h < 70 and 70*(1-K) > h*(e0-1)
    emit(out/"图1和2单工作节点.csv",
         "时间误差 效率误差 算法 串行下沿 双节点上沿 效率上沿 k 串行极值比紧界 低组权重 低组串行 低组双节点 高组串行及双节点", rows)


def scheduling(bars, out):
    # 沿用原图例。优先计算不依赖节点数、只需所有轮次共用 u 的界。
    groups, pairs = [], []
    for dt, de in ERRORS:
        for n in TASKS:
            T, E = bars[4][n], bars[5][n]
            bounds, U, _, _, _ = grouped(T, E, PERMS[0], dt, de)
            t, _, e, _ = bounds[2]
            small = U/e
            large = (t-U)/(1-e)
            min_ratio = large/small
            mean_extra = t-U-2*small*(1-e)
            max_extra = large-2*small
            # 仅把计算节点计入，并行效率的分母与实际工作节点数相同。
            strict_extra = t-U-(U+small)*(1-e)
            variance = (t-U)*(t*e-U)/(1-e)
            assert variance > 0
            assert min_ratio > 2 and mean_extra > 0
            assert max_extra*(1-e) == mean_extra
            groups.append((dt, de, n, t, e, U, small, large, min_ratio,
                           mean_extra, max_extra, strict_extra, strict_extra/(1-e),
                           math.sqrt(variance), math.sqrt(variance)/float(t)))
            # 允许配对重抽任务。这时各轮的单项最长耗时可以不同。
            if n == 200:
                _, tg, _, eg = bounds[1]
                difference = t-tg
                A, B = 1-eg, Q(9, 4)*(1-e)
                assert difference > 0 and A > B
                K = (A+difference/U)/B
                assert K > 1
                assert Q(9, 4)*(2*e-1) > 2*eg-1
                pairs.append((dt, de, n, difference, A, B, K))
    emit(out/"固定清单.csv",
         "时间误差 效率误差 任务数 MEM时间下沿 MEM效率下沿 u上界 MEM最短上界 MEM最长下界 最长最短比保守下界 "
         "额外时间均值下界 额外时间最大值减两倍最小值下界 只计工作节点均值下界 只计工作节点最大值下界 时间标准差下界 时间变异系数下界", groups)
    emit(out/"逐轮换清单.csv",
         "时间误差 效率误差 任务数 MEM减GA时间下限 GA效率亏损下限 MEM效率亏损的9比4倍上限 "
         "总工作量最大最小倍数下界", pairs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="文献 3 PDF 文件或论文目录")
    parser.add_argument("out", type=Path, help="复核结果目录")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data, bars = read_rasters(args.source, args.out)
    audit_lines(data, args.out)
    one_worker(data, args.out)
    scheduling(bars, args.out)
    audit_bars(bars, args.out)
    return data, bars, args.out


if __name__ == "__main__":
    main()
