"""以原图强制笔画为输入计算C/M 与 B/E 的最少额外项。无需任何构造文件或求解器。
python cutcheck.py 论文目录 输出目录
"""

from verify_cm import cm
from grid import np, sys, Path, POS, DIAM, XS, counts, binary_erosion
from scipy.special import ndtr
import csv


from verify_be import be


def lower_bound(bands, out, tag="CM"):
    if tag == "CM":
        w, delta, mu, q, theta, floor2, limit = 9000, 484, 12304, 23, 214, 11920, 627
        name = "第二对最少增项.csv"
    else:
        assert tag == "BE"
        w, delta, mu, q, theta, floor2, limit = 5000, 265, 8647, 20, 175, 8150, 440
        name = "第三对最少增项.csv"
    before = []
    c, m = bands
    # 只拒绝明确白格。即使被其他颜色完全挡住，也允许 C 有中心。
    valid_c = binary_erosion(c.code != 7, DIAM)[:, 5:-5]
    # M 的图例和坐标轴遮挡区可以藏点，不以峰值预限最高中心。
    hidden = getattr(m, "legend", np.zeros_like(XS, bool)) | (XS == 0) | (XS == 931)
    valid_m = binary_erosion(m.ink | hidden[None, :], DIAM)
    valid_m &= ((XS >= 0) & (XS <= 931))[None, :]
    valid_m &= m.h[:, None] * 14000 >= floor2 * 733
    single = m.ink & (counts(valid_m) == 1)
    required = (valid_m & (counts(single) > 0))[:, 5:-5]
    assert not (m.ink & (counts(valid_m) == 0)).any()

    # 两格 z 区间的上端分别为 A/(150*733) 和 B/(10q*733)。
    A = c.h[:, None] * w - delta * 733
    B = m.h[None, :] * 14000 - mu * 733
    assert not (A == -theta * 733).any() and not (15 * B == -theta * q * 733).any()
    shared = (
        (q * A > 15 * (B - 14000))
        & (15 * B > q * (A - w))
        & (A > -theta * 733)
        & (15 * B > -theta * 733 * q)
    )
    must_only = 15 * B.ravel() < -theta * 733 * q
    must_share = 15 * (B.ravel() - 14000) >= -theta * 733 * q
    assert (m.h[must_only].max(), m.h[must_share].min()) == (limit, limit + 2)
    # 对给定 M 高度，C 中至少有一个容许的中心的所有列号。
    possible = (shared.T.astype(int) @ valid_c) > 0
    first = np.searchsorted(POS, np.arange(932), side="left") + 1
    last = np.searchsorted(POS, np.arange(932), side="right")
    bound = 0
    with (out / name).open("w", encoding="utf-8-sig", newline="") as fp:
        wr = csv.writer(fp)
        wr.writerow(
            "M列 该列首序号 该列末序号 必有高度 只进M的必有点数 进入本列前下界 最强约束M高 对应最晚C列 该C列末序号 由共用项所得界 整列结束后下界".replace(
                "M", tag[1]
            )
            .replace("C", tag[0])
            .split()
        )
        for y in range(932):
            prev = bound
            before.append(prev)
            separate = int(required[must_only, y].sum())
            candidate = 0
            reason = ["", "", ""]
            for j in np.flatnonzero(required[:, y] & must_share):
                # M 第 n 项与 C 第 i 项共用，i 不超过 n−prev。
                ok = np.flatnonzero(possible[j] & (first <= last[y] - prev))
                assert len(ok) > 0
                x = ok[-1]
                val = int(first[y] - last[x])
                if val > candidate:
                    candidate = val
                    reason = [int(m.h[j]), int(x), int(last[x])]
            bound = max(prev + separate, candidate)
            wr.writerow(
                [
                    y,
                    first[y],
                    last[y],
                    " ".join(map(str, m.h[required[:, y]])),
                    separate,
                    prev,
                    *reason,
                    candidate,
                    bound,
                ]
            )
            if y in (232, 410, 599, 741, 845, 910, 914, 918, 923, 928, 931):
                print(
                    tag[1] + " 列、此前下界、本列独有、共用限制、累计下界",
                    y,
                    prev,
                    separate,
                    reason,
                    candidate,
                    bound,
                )
    print("必要的独有点数，含顺序限制后的下界", required[must_only].sum(), bound)
    if tag == "CM":
        assert bound == 366
        return
    assert bound == 1331
    # B 第 825 列的两个中心必有且只能对应 E 的第 930 列。
    # 即使允许 B 的标记被其他颜色完全遮挡，仍有以下位置限制。
    green = np.pad(valid_c, ((0, 0), (5, 5)))
    forced_c = (counts(c.ink & (counts(green) == 1)) > 0) & green
    for h in (66, 80):
        i = h - c.h[0]
        assert forced_c[i, 825 + 5]
        good = (shared[i].astype(int) @ valid_m[:, 5:-5]) > 0
        cols = np.where(good & (last - np.array(before) >= first[825]))[0]
        print("B中心 825", h, "E可匹配列", cols, "高度候选", m.h[shared[i]])
        assert cols.tolist() == [930]
    assert last[825] == 10646 and first[930] == 11988
    assert required[433 - m.h[0], 930] and must_only[433 - m.h[0]]
    assert (last - np.array(before))[:928].max() == 10632
    # 若 B 第 825 列已出现独有项，那么独有数至少 1355。否则该列全为共有项。
    # E 第 930、931 列只有 13 项，至少两项配给 B 第 825 列，另有独有点 433。
    nmax = last[825] + (12001 - first[930]) - 2 - 1
    print("B前缀至多共享", nmax, "故下界", 12000 - nmax)
    assert 12000 - nmax == 1344


def scale(out):
    with (out / "截取比例.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        wr = csv.writer(fp)
        wr.writerow(
            "组别 保留率1 保留率2 远端序号比 12000项中独有数期望 独有数标准差 构造最小独有数".split()
        )
        for tag, mu, sigma, c, mn in [
            ("AD", [1.052, 4.753], [0.15, 0.18], [0.9, 4.57], 13),
            ("BE", [1.265, 8.647], [0.15, 0.20], [1.09, 8.15], 1344),
            ("CM", [1.484, 12.304], [0.15, 0.23], [1.27, 11.92], 366),
        ]:
            p, q = ndtr((np.asarray(mu) - c) / sigma)
            # 这些是先假设独立标准正态时的模型量。最少增项与真实数量不可等同。
            row = [tag, p, q, q / p, 12000 * (1 - p / q), np.sqrt(12000 * (1 - p / q) * p / q), mn]
            wr.writerow(row)
            print("截取比例推得的期望与构造下界", tag, *(round(float(x), 8) for x in row[1:]))


if __name__ == "__main__":
    out = Path(sys.argv[2])
    out.mkdir(exist_ok=True, parents=True)
    lower_bound(cm(sys.argv[1]), out)
    lower_bound(be(sys.argv[1]), out, "BE")
    scale(out)
