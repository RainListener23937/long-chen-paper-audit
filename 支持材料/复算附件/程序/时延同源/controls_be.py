"""B、E 横向错位对照，采用必有中心对容许中心。只测中心是否有位置。
python controls_be.py 论文目录 输出目录
"""

from verify_be import *
import csv


def calc(bands, out):
    b, e = bands
    # B 与 E 的区间是否能对应同一 z。在交集非空时允许候选点反复充当对应。
    A = 5000 * b.h[:, None] - 265 * 733
    B = 14000 * e.h[None, :] - 8647 * 733
    good = (
        (20 * A > 15 * (B - 14000))
        & (15 * B > 20 * (A - 5000))
        & (A > -175 * 733)
        & (15 * B > -175 * 20 * 733)
    )
    forward = good.astype(int) @ e.possible > 0
    back = good.T.astype(int) @ b.possible > 0
    # 两方向在各自目标图的第10至921列循环；只查所有容许的目标列都在内部的出发点。
    ai, x = np.where(b.forced)
    di, y = np.where(e.forced & (e.h[:, None] >= 442))
    # 预留 4 列余量。选中的同一批点在整个循环中都不变。
    ba = (x >= 14) & (x <= 810)
    da = (y >= 20) & (y <= 921)
    ai, x, di, y = ai[ba], x[ba], di[da], y[da]
    print("两方向必有中心", len(x), len(y))
    with (out / "第三对错位.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow("容许E横差 循环错开目标图列数 B到E无候选 E到B无候选 B到E总数 E到B总数".split())
        for width in [3, 4]:
            pairs = []
            for first, xx, ii, permit in [(True, x, ai, forward), (False, y, di, back)]:
                t = (xx * 1128) // 1000 if first else (xx * 1000) // 1128
                r, j = np.where(
                    np.abs(
                        (1128 * xx[:, None] - 1000 * (t[:, None] + np.arange(-4, 6)))
                        if first
                        else (1000 * xx[:, None] - 1128 * (t[:, None] + np.arange(-4, 6)))
                    )
                    <= width * 1000
                )
                pos = t[r] + j - 4
                assert min(pos) >= 10 and max(pos) <= 921
                counts0 = []
                for shift in range(-455, 457):
                    eligible = permit[ii[r], (pos + shift - 10) % 912 + 10]
                    seen = np.bincount(r[eligible], minlength=len(xx))
                    counts0.append(int(np.sum(seen == 0)))
                pairs.append(np.array(counts0))
            s = np.arange(-455, 457)
            for v, u, o in zip(s, *pairs):
                w.writerow([width, v, u, o, len(x), len(y)])
            for v in pairs:
                print(
                    "横向允许",
                    width,
                    "原位缺数",
                    v[455],
                    "零缺格位移",
                    s[v == 0],
                    "错开不少于10列的最少缺格",
                    v[abs(s) >= 10].min(),
                    "中位数",
                    np.median(v[abs(s) >= 10]),
                )
    high(b, e, good, out)


from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.sparse import csr_matrix


def sweep(x, y, eligible):
    r, c = np.where(eligible)
    # 有理数端点分母至多 810，保留八位小数不会改变先后或相等关系。
    L = np.rint((y[c] - 3) * 1e8 / x[r]).astype(np.int64)
    U = np.rint((y[c] + 3) * 1e8 / x[r]).astype(np.int64)
    a = np.sort(L)
    b = np.sort(U)
    cnt = np.arange(1, len(a) + 1) - np.searchsorted(b, a, side="left")
    cnt[:-1][a[1:] == a[:-1]] = 0
    best = 0
    pos = None
    for t in np.argsort(-cnt):
        if cnt[t] <= best:
            break
        ok = (L <= a[t]) & (U >= a[t])
        ii = r[ok]
        jj = c[ok]
        if min(np.unique(ii).size, np.unique(jj).size) <= best:
            continue
        mat = csr_matrix((np.ones(len(ii), int), (ii, jj)), shape=(len(x), len(y)))
        score = (maximum_bipartite_matching(mat, perm_type="column") != -1).sum()
        if score > best:
            best = score
            pos = a[t] / 1e8
    return best, pos


def high(b, e, good, out):
    ai, x = np.where(b.forced)
    pick = (x >= 10) & (x <= 810)
    ai, x = ai[pick], x[pick]
    h0 = np.sort(b.h[ai])[-50]
    ai, x = ai[b.h[ai] >= h0], x[b.h[ai] >= h0]
    di, y = np.where(e.forced)
    take = (y >= 10) & (y <= 921)
    di, y = di[take], y[take]
    allow = good[ai[:, None], di]
    keep = allow.any(0)
    y, di, allow = y[keep], di[keep], allow[:, keep]
    ok = allow & (np.abs(1128 * x[:, None] - 1000 * y) <= 3000)
    # 匹配数优先。其余相同时先求最小横差。
    cost = np.abs(1128 * x[:, None] - 1000 * y).astype(np.int64)
    cost[~ok] = 10**8
    u, v = linear_sum_assignment(cost)
    print(
        "前50含并列，高度下限",
        h0,
        "高点数",
        len(x),
        "E可连边点数",
        len(y),
        "命中",
        int(ok[u, v].sum()),
    )
    assert len(u) == len(x) == 51 and ok[u, v].all()
    print(
        "最大列差",
        cost[u, v].max() / 1000,
        "横序逆转数",
        np.sum((x[u, None] < x[u][None, :]) & (y[v, None] > y[v][None, :])),
    )
    with (out / "第三对高点.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow("B列 B高 E列 E高 列偏差".split())
        for i, j in sorted(zip(u, v), key=lambda l: (x[l[0]], ai[l[0]])):
            w.writerow([x[i], b.h[ai[i]], y[j], e.h[di[j]], (1000 * y[j] - 1128 * x[i]) / 1000])
    with (out / "第三对高点错位.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow("E整体错开列数 固定倍率命中数 可任取倍率命中数 示例倍率约值".split())
        res = []
        for shift in range(-455, 457):
            yy = (y - 10 + shift) % 912 + 10
            links = allow & (np.abs(1128 * x[:, None] - 1000 * yy) <= 3000)
            a1, b1 = linear_sum_assignment(~links)
            count = int(links[a1, b1].sum())
            best, s = sweep(x, yy, allow)
            w.writerow([shift, count, best, s])
            res.append([shift, count, best])
        res = np.array(res)
        for i in [1, 2, 3, 4, 5, 6, 7, 10]:
            print(
                "至少错开", i, "固定、可选位置倍率时最高命中", res[abs(res[:, 0]) >= i, 1:].max(0)
            )


if __name__ == "__main__":
    out = Path(sys.argv[2])
    out.mkdir(exist_ok=True, parents=True)
    calc(be(sys.argv[1]), out)
