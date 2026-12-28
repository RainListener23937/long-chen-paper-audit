"""第二对。只由最高点定横向倍率与纵向高度差，再将相同检验扩展到其余 189 对。
python controls_cm.py 论文目录 输出目录
"""

from controls import pick, images, NAMES
import numpy as np, sys, csv
from pathlib import Path
from itertools import permutations
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.sparse import csr_matrix


def top(data, l, r, n):
    x, h = data.T
    o = (x >= l) & (x <= r)
    if o.sum() < n:
        return np.empty((0, 2), int)
    lo = np.sort(h[o])[-n]
    return data[o & (h >= lo)]


def match(P, Q):
    x, h = P.T
    y, k = Q.T
    # ×1e8 后相邻不同横比端点至少差 31，保序。纵差整数平移分组
    col = np.rint(1e8 * (2 * y[None, :] - 3) / (2 * x[:, None])).astype(np.int64).ravel()
    end = np.rint(1e8 * (2 * y[None, :] + 3) / (2 * x[:, None])).astype(np.int64).ravel()
    offset = (k[None, :] - h[:, None]).ravel()
    g = np.r_[offset, offset - 1] * 1000000000
    l = np.tile(col, 2) + g
    u = np.tile(end, 2) + g
    order = np.argsort(l)
    A = l[order]
    B = np.sort(u)
    count = np.arange(1, len(A) + 1) - np.searchsorted(B, A, side="left")
    # 同一偏移下匹配数只可能在某条边刚出现时上升。重复左端点只取最后一个。
    count[:-1][A[1:] == A[:-1]] = 0
    best = 0
    param = None
    iters = 0
    for t in np.argsort(-count):
        if count[t] <= best:
            break
        iters += 1
        idx = order[t]
        raw = A[t]
        # 保留两端相等的边，取出现时刻的最大匹配。
        active = np.flatnonzero((l <= raw) & (u >= raw)) % len(offset)
        ii = active // len(y)
        jj = active % len(y)
        if min(len(np.unique(ii)), len(np.unique(jj))) <= best:
            continue
        M = csr_matrix((np.ones(len(ii), int), (ii, jj)), shape=(len(x), len(y)))
        row = maximum_bipartite_matching(M, perm_type="column")
        sc = np.count_nonzero(row != -1)
        if sc > best:
            best = sc
            param = (g[idx] // 1000000000, (raw - g[idx]) / 1e8)
    return best, param, iters, count.max()


def fixed(T, out):
    # 用两组最高的一个点作为锚，不由其余点拟合倍率。
    P, Q = top(T[10], 250, 890, 100), top(T[19], 255, 921, 100)
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    Q = Q[np.lexsort((Q[:, 1], Q[:, 0]))]
    x, h = P.T
    y, k = Q.T
    a, b = x[h.argmax()], y[k.argmax()]
    shift = k.max() - h.max()
    err = np.abs(y[None, :] * a - x[:, None] * b)
    gap = k[None, :] - h[:, None]
    ok = (err * 2 <= a * 3) & ((gap == shift) | (gap == shift + 1))
    u, v = linear_sum_assignment(~ok)
    assert np.array_equal(u, np.arange(len(x)))
    hit = ok[u, v]
    assert (a, b, shift) == (833, 860, 604)
    assert np.sum(hit) == 103 and len(set(v[hit])) == 103
    for i in np.where(hit)[0]:
        assert np.all(y[v[hit & (x > x[i])]] >= y[v[i]])
    p16 = top(T[10], 250, 890, 16)
    q16 = top(T[19], 255, 921, 16)
    assert np.all(hit[h >= p16[:, 1].min()]) and np.all(k[v[h >= p16[:, 1].min()]] >= q16[:, 1].min())
    print(
        "最高点",
        a,
        h.max(),
        b,
        k.max(),
        "入选",
        len(P),
        len(Q),
        "配对",
        hit.sum(),
        "高度差",
        np.unique(gap[u[hit], v[hit]], return_counts=True),
        "未配",
        P[~hit],
    )
    print(
        "16点最大列差",
        abs(y[v][h >= 76] - 1.0327 * x[h >= 76]).max(),
        "前 100 名含并列，103 对最大列差",
        err[u[hit], v[hit]].max() / a,
    )
    with (out / "第二对104点.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow("C列 C高 M列 M高 列差 高度差 离预测列 是否在前16位".split())
        for i, t in zip(u, v):
            dest = (
                [
                    int(y[t]),
                    int(k[t]),
                    int(y[t] - x[i]),
                    int(k[t] - h[i]),
                    round((y[t] * a - x[i] * b) / a, 8),
                ]
                if hit[i]
                else ["", "", "", "", ""]
            )
            w.writerow([x[i], h[i], *dest, int(h[i] >= 76)])
    p16 = p16[np.argsort(p16[:, 0])]
    q16 = q16[np.argsort(q16[:, 0])]
    l, u = (p16[:, 1] - 1) * 9 / 733 + 1, p16[:, 1] * 9 / 733 + 1
    v, w = (q16[:, 1] - 1) * 14 / 733, q16[:, 1] * 14 / 733
    print(
        "固定 23/15 及 12.304，16 个高点容许的 C 参考中心区间",
        max(l + (12.304 - w) * 15 / 23),
        min(u + (12.304 - v) * 15 / 23),
    )
    print("16 对限制的横比区间", max((q16[:, 0] - 1) / p16[:, 0]), min((q16[:, 0] + 1) / p16[:, 0]))


def allpairs(T, out):
    with (out / "第二对横向倍率穷举.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow("前几位 组1 组2 含并列组1 含并列组2 最高配对数 最佳高度差下端 示例倍率".split())
        for n in [16, 100]:
            scores = []
            for i, j in permutations(range(20), 2):
                p, q = top(T[i], 250, 890, n), top(T[j], 255, 921, n)
                m, par, it, upper = match(p, q)
                if {i, j} != {10, 19}:
                    scores.append(m)
                w.writerow([n, NAMES[i], NAMES[j], len(p), len(q), m, *par])
            print("前", n, "其余双向组合", len(scores), "最高", max(scores))


if __name__ == "__main__":
    path, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    traces = [q for i, img in enumerate(images(path)) for q in pick(img, i)]
    fixed(traces, out)
    allpairs(traces, out)
