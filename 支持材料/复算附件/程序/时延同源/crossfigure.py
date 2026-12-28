"""不读配对表、不用散点定倍率，按图 7 各自拟合的密度预测图 6 横纵位置。
python crossfigure.py 论文目录 图7形状复核.csv 输出目录
"""

from controls_cm import top, images, pick, NAMES
from scipy.special import ndtr
from scipy.optimize import linear_sum_assignment
from itertools import permutations
from pathlib import Path
import csv, numpy as np, sys


def compare(traces, src, out):
    rows = list(csv.reader(src.open(encoding="utf-8-sig")))[1:]
    assert len(rows) == 200
    widths = [2, 4, 6, 8, 10]
    n = 100
    L = [top(q, 250, 890, n) for q in traces]
    R = [top(q, 255, 921, n) for q in traces]
    with (out / "图7预测横纵位置.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        wr = csv.writer(fp)
        wr.writerow(
            [
                "读法",
                "门限",
                "序列1",
                "序列2",
                "入选数1",
                "入选数2",
                "保留率1",
                "保留率2",
                "位置倍率",
                "时延倍率",
                *[f"容差{w}列" for w in widths],
            ]
        )
        for t in range(0, len(rows), 20):
            assert [r[2] for r in rows[t : t + 20]] == NAMES
            pars = np.array([r[3:6] for r in rows[t : t + 20]], float)
            origin = np.repeat([0.5, 1.0, 1.0, 0.0], 5)
            step = np.repeat([4.0, 5.0, 9.0, 14.0], 5) / 733
            p = ndtr((pars[:, 0] - pars[:, 2]) / pars[:, 1])
            result = []
            for i, j in permutations(range(20), 2):
                x, h = L[i].T
                y, k = R[j].T
                z1 = (origin[i] + step[i] * (h - 0.5) - pars[i, 0]) / pars[i, 1]
                z2 = (origin[j] + step[j] * (k - 0.5) - pars[j, 0]) / pars[j, 1]
                a = np.abs(x[:, None] / p[i] * p[j] - y)
                b = (
                    np.abs(z1[:, None] - z2[None, :])
                    / (step[i] / pars[i, 1] + step[j] / pars[j, 1])
                    * 2
                )
                scores = []
                for width in widths:
                    ok = (b < 1) & (a <= width)
                    s, e = linear_sum_assignment(~ok)
                    scores.append(int(ok[s, e].sum()))
                result.append([i, j, *scores])
                wr.writerow(
                    [
                        *rows[t][:2],
                        NAMES[i],
                        NAMES[j],
                        len(x),
                        len(y),
                        p[i],
                        p[j],
                        p[j] / p[i],
                        pars[j, 1] / pars[i, 1],
                        *scores,
                    ]
                )
            w = np.array(result)
            own = w[(w[:, 0] == 10) & (w[:, 1] == 19)][0, 2:]
            best = np.max(w[~np.isin(w[:, 0] * 20 + w[:, 1], [219, 390]), 2:], axis=0)
            print(
                rows[t][:2],
                "C 到 M",
                own.tolist(),
                "其他 189 对两个方向的最高值",
                best.tolist(),
                "预测位置倍率",
                round(p[19] / p[10], 7),
            )
            assert own[2] == 103 and best[2] <= 41


if __name__ == "__main__":
    traces = [q for i, img in enumerate(images(sys.argv[1])) for q in pick(img, i)]
    out = Path(sys.argv[3])
    out.mkdir(exist_ok=True, parents=True)
    compare(traces, Path(sys.argv[2]), out)
