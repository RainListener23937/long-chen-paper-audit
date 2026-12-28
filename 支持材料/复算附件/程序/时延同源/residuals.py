"""按图 7 每条曲线自己的拟合结果扣除轮廓，比较 20 条曲线的 190 对残差。
python residuals.py 论文目录 图7形状复核.csv 输出目录 [绘图坐标.tex]
"""

from density import np, curve, source, model, ndtr, NAMES, csv, sys, Path
from itertools import combinations

PAIRS = [(0, 17), (5, 18), (10, 19)]


def calc(paths, src, out, tex=None):
    panels = [
        np.asarray(im.image.convert("RGB"), float)
        for p in [8, 9]
        for im in source(paths).pages[p].images
    ]
    r = list(csv.reader(src.open(encoding="utf-8-sig")))[1:]
    assert len(r) == 200
    z = np.linspace(0.0, 3.0, 601)
    with (out / "图7残差排序.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow("读法 色差 起点 终点 名次 组1 组2 残差相关".split())
        for ix in range(0, 200, 20):
            mode, th = r[ix][:2]
            rr = []
            for i, t in enumerate(r[ix : ix + 20]):
                assert t[:3] == [mode, th, NAMES[i]]
                mu, s, c, b = map(float, t[3:7])
                x, y = curve(panels[i // 5], i // 5, i % 5, int(th), mode)
                xp = mu + s * z
                assert xp.min() >= x.min() and xp.max() <= x.max()
                y0 = np.interp(xp, x, y)
                fitted = model(xp, mu, s, c, b)
                rr.append((y0 - fitted) * s * ndtr((mu - c) / s))
            R = np.array(rr)
            for cut in [3.0, 2.5, 2.0]:
                corr = np.corrcoef(R[:, z <= cut])
                pairs = sorted(combinations(range(20), 2), key=lambda uv: -corr[uv])
                for rank, (i, j) in enumerate(pairs, 1):
                    w.writerow([mode, th, 0, cut, rank, NAMES[i], NAMES[j], corr[i, j]])
                ranks = [pairs.index(pair) + 1 for pair in PAIRS]
                if cut == 3.0:
                    print(
                        mode,
                        th,
                        "AD、BE、CM 名次",
                        ranks,
                        "相关",
                        [round(float(corr[p]), 6) for p in PAIRS],
                        "前三之外最高",
                        round(float(corr[pairs[3]]), 6),
                    )
                    if mode == "weighted":
                        assert sorted(ranks) == [1, 2, 3]
                if ix == 0 and cut == 3.0:
                    print(
                        "残差范围",
                        R[[0, 17, 5, 18, 10, 19]].min(1),
                        R[[0, 17, 5, 18, 10, 19]].max(1),
                    )
                    with (out / "图7残差.csv").open("w", encoding="utf-8-sig", newline="") as fh:
                        table = csv.writer(fh)
                        table.writerow(["z", *NAMES])
                        table.writerows(np.column_stack((z, R.T)))
                    if tex:
                        with tex.open("w") as fh:
                            fh.write(
                                "% 图7单独拟合。绘图纵坐标等于残差乘 100。数值列另见图7残差.csv。"
                                + "\n"
                            )
                            for idx, name in zip([0, 17, 5, 18, 10, 19], "ADBECM"):
                                # 用分段线性近似减小路径，最大绝对误差小于 0.00003。
                                current = R[idx]
                                keep = {0, len(z) - 1}

                                def reduce_path(i, j):
                                    if j - i <= 1:
                                        return
                                    diff = abs(
                                        np.linspace(current[i], current[j], j - i + 1)
                                        - current[i : j + 1]
                                    )
                                    if max(diff) <= 0.00003:
                                        return
                                    k = i + int(diff.argmax())
                                    keep.add(k)
                                    reduce_path(i, k)
                                    reduce_path(k, j)

                                reduce_path(0, len(z) - 1)
                                pts = " -- ".join(
                                    f"({z[u]:.3f},{current[u] * 100:.5f})" for u in sorted(keep)
                                )
                                fh.write("\\def\\trace" + name + "{" + pts + "}\n")


if __name__ == "__main__":
    out = Path(sys.argv[3])
    out.mkdir(exist_ok=True, parents=True)
    calc(sys.argv[1], Path(sys.argv[2]), out, Path(sys.argv[4]) if len(sys.argv) > 4 else None)
