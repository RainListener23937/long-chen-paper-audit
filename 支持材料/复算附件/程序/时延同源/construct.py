"""重新搜索一份可行证书。用法  python construct.py 论文目录 新证书.csv
自由度包括 D 额外取值的位置、重叠点的数量、同格内顺序、上下限内的高度。
输入的 13 个列号是一组可行选择。不同整数规划版本可能给出另一解。
"""

from collections import defaultdict, Counter
from scipy.sparse import csr_matrix, vstack
from scipy.optimize import milp, Bounds, LinearConstraint
from verify import *

EXTRA = [55, 78, 144, 250, 317, 409, 562, 594, 664, 724, 768, 810, 884]


def quotas():
    # 从 D 去掉列出的 13 项后，与 A 的前 11987 项保序对齐。
    rest = np.repeat(np.arange(932), np.bincount(POS) - np.bincount(EXTRA, minlength=932))
    shared = Counter(zip(POS[: len(rest)], rest))
    shared.update((-1, j) for j in EXTRA)
    shared.update((i, -1) for i in POS[len(rest) :])
    return shared


def pairs(a, d):
    # 整数 u 的一个单位为 0.0005 毫秒。一个格对可以有多个 u 取值。
    z = np.arange(1799, 5001)
    h = ((5 * z - 5000) * 733 + 39999) // 40000
    k = ((6 * z + 34906) * 733 + 139999) // 140000
    interval = {}
    for n, r, s in zip(z, h, k):
        for key in [(-1, s)] if n == 1799 else [(r, s), (r, -1)]:
            if key not in interval:
                interval[key] = [n, n]
            interval[key][1] = n
    rows = []
    for (r, s), (lo, hi) in sorted(interval.items()):
        if min(r, s) < 0:
            continue
        if r > a.h[-1] or s > d.h[-1]:
            continue
        for lag in (0, 1, 2):
            jj = np.flatnonzero(a.possible[r - a.h[0], : 932 - lag] & d.possible[s - d.h[0], lag:])
            rows.extend((x, r, x + lag, s, lo, hi) for x in jj)
    rows.extend((-1, -1, x, 240, 1799, 1799) for x in np.flatnonzero(d.possible[240 - d.h[0]]))
    for i, x in zip(*np.nonzero(a.possible[:, 929:])):
        rows.append((x + 929, a.h[i], -1, -1, *interval[a.h[i], -1]))
    return np.array(rows, int)


def cover(rows, b, k):
    # 行对应原图中必需的颜色格，列对应候选点对。
    idx = np.full(b.ink.shape, -1, int)
    idx[b.ink] = np.arange(b.ink.sum())
    j = np.flatnonzero(rows[:, k] >= 0)
    y = rows[j, k + 1] - b.h[0]
    x = rows[j, k] + 5
    r, c = [], []
    for dy, dx in DIAMOND:
        ii = idx[y + dy, x + dx]
        use = ii >= 0
        r.append(ii[use])
        c.append(j[use])
    r, c = np.concatenate(r), np.concatenate(c)
    return csr_matrix((np.ones(len(r)), (r, c)), shape=(b.ink.sum(), len(rows)))


def search(bands):
    q = quotas()
    keys = list(q)
    key_id = {k: i for i, k in enumerate(keys)}
    v = pairs(*bands)
    j = np.array([key_id.get((x, y), -1) for x, y in v[:, [0, 2]]])
    v, j = v[j >= 0], j[j >= 0]
    pool = defaultdict(list)
    for i, key in enumerate(j):
        pool[key].append(i)
    n = np.array(list(q.values()))
    F = vstack([cover(v, bands[0], 0), cover(v, bands[1], 2)], format="csr")
    C = csr_matrix((np.ones(len(j)), (j, np.arange(len(j)))), shape=(len(q), len(j)))
    assert np.all(np.diff(C.indptr) > 0) and np.all(np.diff(F.indptr) > 0)
    keep = np.diff(C.indptr) > n
    H = vstack([F, C[keep]], format="csr")
    lower = np.r_[np.ones(F.shape[0]), np.zeros(keep.sum())]
    upper = np.r_[np.full(F.shape[0], np.inf), n[keep]]
    res = milp(
        np.zeros(len(j)),
        bounds=Bounds(0, 1),
        integrality=1,
        constraints=LinearConstraint(H, lower, upper),
    )
    assert res.success, res.message
    picked = np.rint(res.x).astype(int)
    assert (H @ picked >= lower).all() and (H @ picked <= upper).all()
    # 留下一个能够覆盖整幅图的子集，释放可以放置重复点的名额。
    picked[C.indices[C.indptr[:-1][(C @ picked) < n]]] = 1
    F = F.tocsc()
    ink = F @ picked
    for i in np.nonzero(picked)[0]:
        ii = F.indices[F.indptr[i] : F.indptr[i + 1]]
        if (ink[ii] >= 2).all():
            ink[ii] -= 1
            picked[i] = 0
    assert (C @ picked <= n).all() and (F @ picked >= 1).all()
    fixed, free = [], []
    for key in sorted(q):
        p = pool[key_id[key]]
        must = [i for i in p if picked[i]]
        fixed.extend([i] for i in must)
        free.extend([p] * (q[key] - len(must)))
    return v, fixed + free


def fill(v, choices):
    # A 的目标和刻意由表值设定。每个名额在本列可选范围内按剩余可调总量分配。
    lo, hi = v[:, 4], v[:, 5]
    L = np.array([min(lo[j]) for j in choices])
    H = np.array([max(hi[j]) for j in choices])
    need = 2104 * 12000 + 1799 * len(EXTRA) - L.sum()
    room = (H - L).sum()
    row, t = [], []
    for i in np.argsort(H - L, kind="stable")[::-1]:
        j = choices[i]
        target = L[i] + need * (H[i] - L[i]) / max(1, room)
        opt = np.clip(round(target), lo[j], hi[j])
        best = np.argmin(abs(opt - target))
        row.append(j[best])
        t.append(opt[best])
        need -= opt[best] - L[i]
        room -= H[i] - L[i]
    row, t = np.array(row), np.array(t)
    for i in np.argsort(hi[row] - lo[row])[::-1]:
        if need == 0:
            break
        val = np.clip(t[i] + need, lo[row[i]], hi[row[i]])
        need -= val - t[i]
        t[i] = val
    assert need == 0
    s = v[row]
    return t[np.lexsort((t, s[:, 0] + 1, np.where(s[:, 2] < 0, 999, s[:, 2])))]


if __name__ == "__main__":
    bands = both(sys.argv[1])
    target = Path(sys.argv[2])
    assert target.resolve() != CERT.resolve(), "请另存，以保留报告所核的证书"
    z = fill(*search(bands))
    np.savetxt(target, z, fmt="%d", comments="", header="人工构造_每单位0.0005毫秒_非实测")
    verify(bands, target)
