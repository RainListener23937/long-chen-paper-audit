"""只凭原论文和一列整数验证同源构造，不调用求解器。数列是刻意拟合的数学见证，不是原始测量。
用法  python verify.py [论文目录或文献4文件] [构造证书_非实测.csv]
"""

from grid import *
from fractions import Fraction as Q
from decimal import Decimal
import re


def verify(bands, path=CERT, check_table=True):
    v = np.loadtxt(path, dtype="int64", skiprows=1, encoding="utf-8-sig")
    assert v.shape == (12013,) and v.min() == 1799 and v.max() < 5000
    # 下列时延单位为万分之一毫秒。5v 和 6v + 34906 之间没有取整误差。
    ia = np.flatnonzero(5 * v >= 9000)[:12000]
    id_ = np.flatnonzero(6 * v + 34906 >= 45700)[:12000]
    ta = 5 * v[ia]
    td = 6 * v[id_] + 34906
    common, ii, jj = np.intersect1d(ia, id_, return_indices=True)
    assert len(ia) == len(id_) == 12000 and len(common) == 11987
    assert (5 * (td[jj] - 47530) == 6 * (ta[ii] - 10520)).all()
    print(
        "人工构造，非实测。共有项、两组独有项",
        len(common),
        len(ia) - len(common),
        len(id_) - len(common),
    )
    print("共用项横向相差 0、1、2 格的次数", np.bincount(POS[jj] - POS[ii]))
    print("只进 D 的项所在列", POS[~np.isin(id_, ia)])
    means = [Decimal(int(t.sum())) / Decimal(120000000) for t in (ta, td)]
    print("人为配出的两组均值（毫秒）", *means)
    if check_table:
        assert [round(m, 3) for m in means] == [Decimal("1.052"), Decimal("4.753")]
    # 以 ceil 投影高度，整数算术可完全避开浮点边界。
    ha = ((ta - 5000) * 733 + 39999) // 40000
    hd = (td * 733 + 139999) // 140000
    for title, b, h in zip("AD", bands, (ha, hd)):
        ctr, n, px, err = b.redraw(h)
        print(f"{title} 不同中心 {ctr}，可见目标色格 {n}，比较像素 {px}，最大色差 {err:.8f}")
    return v


def forced(b, x, h):
    ok = np.pad(b.possible, ((0, 0), (5, 5)))
    sole = b.ink & (counts(ok) == 1)
    return bool(ok[h - b.h[0], x + 5] & (counts(sole)[h - b.h[0], x + 5] > 0))


def limits(a, d):
    """三个局部给出的必要倍率。允许 A 到 D 同列或向右一、二格。
    假定两组引用表列数作为变换原点，两端截取方式如正文，共用段内只向 D 增项。
    """
    assert forced(d, 291, 283) and forced(a, 229, 172)
    assert a.ink[165 - a.h[0], 685 + 5]
    high_a = max(a.h[np.any(a.possible[:, 289:292], axis=1)])
    high_d = max(d.h[np.any(d.possible[:, 229:232], axis=1)])
    assert (high_a, high_d) == (199, 273)

    def lim(u, v):
        return Q(int(14000 * v - 4753 * 733), int(4000 * u - 552 * 733))

    m0, m1 = lim(199, 282), lim(171, 273)
    # 让 (685,165) 的每个候选来源逐一尝试全部可行 D 高度。
    options = []
    for dx, dy in DIAMOND:
        x, h = 685 + dx, 165 + dy
        if not a.possible[h - a.h[0], x]:
            continue
        for k in d.h[d.possible[:, x : x + 3].any(1)]:
            if 14000 * k <= 4753 * 733:
                continue
            lower, upper = lim(h, k - 1), lim(h - 1, k)
            if lower < m1 and upper > m0:
                options.append((x, h, int(k), lower, upper))
    assert len(options) == 1 and options[0][:3] == (684, 166, 272)
    m2 = options[0][3]
    print("由 D(291,283)、A(229,172) 给出开区间", float(m0), float(m1))
    print("由 A 墨格 (685,165) 仅余中心、D 高度", options[0][:3])
    print(
        "倍率进一步限制",
        float(m2),
        float(m1),
        "保留两位小数时的候选",
        [k / 100 for k in range(100, 130) if m2 < Q(k, 100) < m1],
    )
    # D 最右绿色最外格只能来自 x=931，A 的最后 13 项都不可能对应该高度。
    assert d.ink[268 - d.h[0], 933 + 5] and forced(d, 931, 268)
    assert POS[-14] == 929 and (POS[-13:] >= 930).all()
    low, high = [
        ((Q(14 * k, 733) - Q(34906, 10000)) * Q(5, 6) - Q(1, 2)) * Q(733, 4) for k in (267, 268)
    ]
    assert 154 < low < 155 and 156 < high < 157
    assert (a.colors[155 - a.h[0] : 158 - a.h[0], 932 + 5 : 934 + 5] == 7).all()
    print("最后一个 D 对应的连续 A 高度", float(low), float(high), "可能整数 155、156、157")
    print("A 第 932、933 列的三行全白，故两组各 12000 项、只向 D 插入时至少差 13 项。")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "论文与专利"
    table = re.findall(r"(?<![\d.])(\d+\.\d{3})\s*ms\b", source(path).pages[8].extract_text())[:20]
    assert len(table) == 20 and table[0] == "1.052" and table[11] == "4.753"
    b = both(path)
    verify(b, Path(sys.argv[2]) if len(sys.argv) > 2 else CERT)
    limits(*b)
