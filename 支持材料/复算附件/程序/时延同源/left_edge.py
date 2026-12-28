"""文献 [4]。图 7 每组单独拟合，图 6 仅看左轴附近，遍历 20 组的全部 190 对。
运行  python left_edge.py 论文目录 图7形状复核.csv 输出目录
不读取高点、构造证书、残差名次或表列均值。对遮挡不预设绘图先后。
"""

import csv
from itertools import combinations
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import binary_erosion, binary_dilation
from grid import X0, Y0, DIAM, NAMES, POS, images, decode

# 读取 -2 到 2 列色格的 13 格菱形，可能中心在 0 至 4 列。
# 局部检验只需 -2 到 6 列网格。另对过关组合检查至第 50 列，记录首次失配。
XS = np.arange(-5, 72)
START = int(np.where(XS == -2)[0][0])
EPS = 1e-10


def edge(img, p, tolerance):
    rows = np.arange(Y0[p] - 536, Y0[p] + 3)
    cols = np.arange(-2, 47)
    rgb = img[rows[:, None], X0[p] + cols]
    read = []
    for channel in range(3):
        lo, hi, h = decode(rgb[:, :, channel], rows + 554 - Y0[p], cols, XS, tolerance)
        read.append([lo, hi])
    lower, upper = sum((1 << j) * np.asarray(t) for j, t in enumerate(read))
    # 图例覆盖 x=11..230，h=592..723，框内白色和图例点不能用来推断数据。
    assert (upper[(h >= 592) & (h <= 723), np.where(XS == 11)[0][0]] == 0).all()
    for y in (592, 723):
        assert (upper[h == y][:, (XS >= 11) & (XS <= 54)] == 0).all()
    hidden = (XS[None, :] >= 11) & (h[:, None] >= 592) & (h[:, None] <= 723)
    lower[hidden], upper[hidden] = 0, 7
    # 遮挡、轴线和未确定色格全部视为可放点。只有确定白色才排除。
    possible = binary_erosion(lower != 7, DIAM, border_value=1)
    possible[:, XS < 0] = False
    return h, lower, upper, possible


@dataclass
class Band:
    name: str
    h: np.ndarray
    white: np.ndarray
    ink: np.ndarray
    center: np.ndarray
    z: np.ndarray
    width: float
    cutoff: float


def band(i, grids, params):
    p = i // 5
    h, lower, upper, possible = grids[p]
    color = (1, 4, 2, 6, 5)[i % 5]
    b, w = (0.5, 1.0, 1.0, 0.0)[p], (4.0, 5.0, 9.0, 14.0)[p]
    mu, s, c = params[i]
    ink = (lower == color) & (upper == color)
    return Band(
        NAMES[i],
        h,
        lower[:, START] == 7,
        ink,
        possible,
        (b + w * h / 733 - mu) / s,
        w / 733 / s,
        (c - mu) / s,
    )


def check(s, l, pad=0.0, end=2):
    # s 截点较高，l 截点较低。pad 可把每一侧的 z 区间向两端等量放宽。
    # 仅将 l 中整格高于 s 截点的点当作必须共用，排除时再向外让出舍入尾差。
    assert s.cutoff >= l.cutoff
    visible = s.ink[:, START]
    needed = l.ink[:, START] & (l.z - l.width - pad >= s.cutoff + EPS)
    z = l.z[needed]
    overlap = (s.z[:, None] + EPS + 2 * pad > z - l.width) & (
        z + EPS + 2 * pad > s.z[:, None] - s.width
    )
    outside = (z - l.width - 2 * pad <= s.z[0] - s.width + EPS) | (
        z + 2 * pad >= s.z[-1] - EPS
    )
    blank = ~((overlap & ~s.white[:, None]).any(0) | outside)
    need = l.h[needed][blank]
    no_ink = [
        "%d→%s" % (k, "/".join(map(str, s.h[overlap[:, n]])))
        for n, k in zip(np.flatnonzero(blank), need)
    ]
    # l 的不同高度必为不同记录。最多几条能同时解释 s 已看见的不同高度？
    adj = overlap[visible]
    n = int(adj[linear_sum_assignment(-adj.astype(int))].sum())
    least = int(visible.sum() + needed.sum() - n)
    # 第三项独立检查。对 l 的每一格，找一个可画下它、且可能对应到 s 的中心。
    # 中心列 y 不超过 end+2，故 s 只需在 0 至 y 列中寻找。允许不同格反复用同一候选。
    ly, lx = np.where(l.center & (XS <= end + 2)[None, :])
    up = l.z[ly]
    pairs = (s.z[:, None] + EPS + 2 * pad > up - l.width) & (
        up + EPS + 2 * pad > s.z[:, None] - s.width
    )
    always = (
        (up - l.width - pad < s.cutoff + EPS)
        | (up - l.width - 2 * pad <= s.z[0] - s.width + EPS)
        | (up + 2 * pad >= s.z[-1] - EPS)
    )
    reachable = np.maximum.accumulate(s.center, axis=1)
    allow = always | (pairs & reachable[:, lx]).any(0)
    valid = np.zeros_like(l.center)
    valid[ly, lx] = allow
    bad = l.ink & ~binary_dilation(valid, DIAM)
    y, x = np.where(bad[:, START : START + end + 3])
    details = []
    for q in np.lexsort((y, x)):
        a, b = y[q], x[q] + START
        if end > 2 and details:
            break
        which = np.where((np.abs(ly - a) + np.abs(lx - b)) <= 2)[0]
        witness = [
            "(%d,%d)→0至%d列的%s"
            % (XS[lx[z]], l.h[ly[z]], XS[lx[z]], "/".join(map(str, s.h[pairs[:, z]])))
            for z in which
        ]
        details.append("(%d,%d) %s" % (XS[b], l.h[a], "  ".join(witness)))
    return [
        s.name,
        l.name,
        int(visible.sum()),
        int(needed.sum()),
        n,
        least,
        len(no_ink),
        " ".join(no_ink),
        len(x),
        " | ".join(details),
        int(not no_ink and least <= 12 and not len(x)),
    ]


def run(src, fit, out, tol=2.0):
    assert np.count_nonzero(POS == 0) == 12 and np.count_nonzero(POS <= 4) == 64
    grids = [edge(im, p, tol) for p, im in enumerate(images(src))]
    with Path(fit).open(encoding="utf-8-sig") as f:
        r = list(csv.reader(f))[1:]
    assert len(r) == 200
    out.mkdir(parents=True, exist_ok=True)
    forward = []
    with (
        (out / "左端五列.csv").open("w", encoding="utf-8-sig", newline="") as f,
        (out / "左端五列汇总.csv").open("w", encoding="utf-8-sig", newline="") as g,
    ):
        w, v = csv.writer(f), csv.writer(g)
        w.writerow(
            "取线 色差 标准化每侧放宽 S L S左尖高度数 L共用高度数 最大重合 S所需至少 左尖白格冲突数 L高度和S候选 五列不相容色格数 L色格及中心与S候选 通过".split()
        )
        v.writerow(
            "取线 色差 标准化每侧放宽 组合数 无左尖白格冲突 再满足容量 另查五列后剩余 组合".split()
        )
        for j in range(0, 200, 20):
            rows = r[j : j + 20]
            assert [row[2] for row in rows] == NAMES
            params = np.array([row[3:6] for row in rows], float)
            bands = [band(i, grids, params) for i in range(20)]
            if j == 0:
                with (out / "左尖读数.csv").open(
                    "w", encoding="utf-8-sig", newline=""
                ) as h:
                    ww = csv.writer(h)
                    ww.writerow(
                        [
                            "配置",
                            "可见左尖高",
                            "标准化截点",
                            "左尖非白或未确定高度（0至732）",
                        ]
                    )
                    for b in bands:
                        ww.writerow(
                            [
                                b.name,
                                " ".join(map(str, b.h[b.ink[:, START]])),
                                b.cutoff,
                                " ".join(
                                    map(
                                        str, b.h[(~b.white) & (b.h >= 0) & (b.h <= 732)]
                                    )
                                ),
                            ]
                        )
            for pad in [0.0, 0.01, 0.025, 0.05] if j == 0 else [0.0]:
                # 只在进入下一关时检查对应细节。初筛未通过的五列细节不另存。
                a, b, c = 0, 0, []
                key = rows[0][:2] + [pad]
                for s, l in combinations(sorted(bands, key=lambda q: -q.cutoff), 2):
                    line = check(s, l, pad)
                    if not line[6]:
                        a += 1
                        if line[5] <= 12:
                            b += 1
                            if line[-1]:
                                c.append(s.name + "+" + l.name)
                                more = check(s, l, pad, 50)
                                forward.append(key + [s.name, l.name, more[8], more[9]])
                    if line[6] or line[5] > 12:
                        line[8:10] = ["", ""]
                    w.writerow(key + line)
                result = key + [190, a, b, len(c), " ".join(c)]
                print(*result[:7], *c[:7])
                v.writerow(result)
    with (out / "左端外推.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow("取线 色差 标准化每侧放宽 S L 延至50列冲突格数 首处不相容".split())
        w.writerows(forward)


if __name__ == "__main__":
    run(
        sys.argv[1],
        sys.argv[2],
        Path(sys.argv[3]),
        float(sys.argv[4]) if len(sys.argv) > 4 else 2.0,
    )
