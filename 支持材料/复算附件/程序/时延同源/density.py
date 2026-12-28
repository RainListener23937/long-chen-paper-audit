"""先只读图 7 的密度曲线，再打开表 1 和两份位置表。按组检查左截断正态加对称平滑的假设。
用法  python density.py 论文目录 复算值目录 输出目录
"""

from grid import source, NAMES
from scipy.special import ndtr
from scipy.optimize import least_squares
from pathlib import Path
import numpy as np
import re, csv, sys

colors = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 0, 1]], bool)
origins = [(57.2, 551.2), (54.2, 550.2), (55.2, 550.2), (54.2, 550.2)]
limits = [(0.5, 5, 4), (1, 6, 3.5), (1, 10, 3), (0, 14, 3)]


def curve(a, p, k, threshold, mode):
    col = colors[k]
    width, height = 682.9, 537.4
    x0, y0 = origins[p]
    xmin, xmax, ymax = limits[p]
    Y, X = np.mgrid[: a.shape[0], : a.shape[1]]
    xt = xmin + (X[0] - x0) * (xmax - xmin) / width
    high = a[:, :, col].min(axis=2)
    low = a[:, :, ~col].max(axis=2)
    alpha = high - low
    mask = (alpha > threshold) & (high > 245) & ~((X > 565) & (Y < 120))
    if k == 1:
        mask &= X < [270, 300, 320, 350][p]
    if k == 4:
        mask &= X > 360
    if k == 3:
        mask &= X > 260
    xp = np.where(mask.sum(axis=0) > 0)[0]
    yy = []
    for j in xp:
        centers = Y[mask[:, j], j]
        v = (
            np.average(centers, weights=alpha[mask[:, j], j])
            if mode == "weighted"
            else np.median(centers)
        )
        yy.append(max(0, (y0 - v) * ymax / height))
    return xt[xp], np.array(yy)


def phi(u):
    return np.exp(-(u**2) / 2) / np.sqrt(2 * np.pi)


def model(x, mu, sg, cut, bw):
    # 截断后的正态密度与标准差 bw 的零均值正态密度卷积。
    s = np.hypot(sg, bw)
    return (
        phi((x - mu) / s)
        / s
        * ndtr((mu - cut + sg**2 / s**2 * (x - mu)) * s / (bw * sg))
        / ndtr((mu - cut) / sg)
    )


def fit(x, v):
    t = np.linspace(x.min(), x.max(), 2001)
    y = np.interp(t, x, v)
    cen = np.average(t, weights=y)
    sd = np.sqrt(np.average((t - cen) ** 2, weights=y))

    def fun(p):
        return model(t, *p) - y

    bounds = ([cen - 0.35, 0.035, x.min() - 0.2, 0.003], [cen + 0.15, 0.55, cen - 0.001, 0.15])
    seeds = [
        [cen - 0.02, sd * 1.13, x.min() + 0.055, 0.022],
        [cen - 0.06, sd * 1.26, x.min() + 0.075, 0.03],
        [cen, sd, x.min() + 0.03, 0.038],
    ]
    result = min([least_squares(fun, p, bounds=bounds) for p in seeds], key=lambda s: s.cost)
    mu, sg, c, bw = result.x
    z = (mu - c) / sg
    rms = np.sqrt(np.mean(result.fun**2))
    return np.array([mu, sg, c, bw, cen, mu + sg * phi(z) / ndtr(z), rms, np.trapezoid(y, t)])


def compare(u, base, i, j):
    p = base / "逐点核对" / "图6高点配对.csv" if i == 0 else base / "时延同源" / "第二对104点.csv"
    rows = list(csv.reader(p.open(encoding="utf-8-sig")))[1:]
    h, k = np.array([[int(r[1]), int(r[6 if i == 0 else 3])] for r in rows if r[3]]).T
    lo, span = (0.5, 4.0) if i == 0 else (1.0, 9.0)
    ratio = u[j, 1] / u[i, 1]
    pred = (u[j, 0] + ratio * (lo + span * (h - 0.5) / 733 - u[i, 0])) * 733 / 14 + 0.5
    err = abs(pred - k)
    return [
        ratio,
        len(err),
        max(err),
        int((err <= 1.0).sum()),
        int((err < (1 + ratio * span / 14) / 2).sum()),
    ]


def main(path, base, out):
    doc = source(path)
    panels = [np.asarray(im.image.convert("RGB"), float) for p in [8, 9] for im in doc.pages[p].images]
    assert [im.shape[:2] for im in panels] == [(599, 763), (593, 751), (596, 757), (597, 755)]
    scans = []
    for mode in ("weighted", "median"):
        for threshold in (15, 5, 30, 45, 60):
            u = np.array(
                [fit(*curve(panels[i // 5], i // 5, i % 5, threshold, mode)) for i in range(20)]
            )
            scans.append((mode, threshold, u))
    table = (
        np.array(re.findall(r"(?<![\d.])(\d+\.\d{3})\s*ms\b", doc.pages[8].extract_text())[:20], float)
        .reshape(5, 4)
        .T.ravel()
    )
    with (out / "图7形状复核.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            "读法 色差 曲线 拟合中心 标准差 左端 平滑宽度 曲线积分均值 模型截断后均值 拟合均方根误差 面积 表值 拟合中心减表值".split()
        )
        for mode, th, u in scans:
            for i, row in enumerate(u):
                w.writerow(
                    [mode, th, NAMES[i], *np.round(row, 9), table[i], round(row[0] - table[i], 9)]
                )
    with (out / "图7预测散点高度.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow("读法 色差 组别 倍率 点对数 最大绝对误差 一格内 个别量化区间相交数".split())
        for mode, th, u in scans:
            checks = [compare(u, base, i, j) for i, j in ((0, 17), (10, 19))]
            for name, z in zip(("AD", "CM"), checks):
                w.writerow([mode, th, name, *z])
            print(
                mode,
                th,
                "中心距表值不超0.007",
                int((abs(u[:, 0] - table) <= 0.007).sum()),
                "A/D、C/M",
                np.round(checks, 5).tolist(),
            )


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
