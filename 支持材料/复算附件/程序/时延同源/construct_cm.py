"""第二对的可行性构造。python construct_cm.py 论文目录 新证书.csv
核对随附证书用 verify_cm.py 即可。搜索另需 OR-Tools。求解多解问题时核对可行性，
不要求不同求解器版本、并行调度得到同一个整数向量。
"""

from verify_cm import *
from construct import cover
from scipy.sparse import vstack
from scipy.special import ndtri
from collections import defaultdict
from ortools.sat.python import cp_model
from ortools.graph.python import min_cost_flow
import time


def prepare(band):
    return band.h, band.possible, band.ink


# 以共同的标准化量 s/10000 为自变量，列出每一对纵坐标的允许区间。
def lattice2(mc=1484000):
    z = np.arange(-16695, 43000)
    tc = mc + 15 * z
    tm = 12304000 + 23 * z
    H = ((tc - 1000000) * 733 + 8999999) // 9000000
    J = (tm * 733 + 13999999) // 14000000
    ints = {}
    for t, r, s in zip(z, H, J):
        for key in [(-1, s)] if mc + 15 * t < 1270000 else [(r, s), (r, -1)]:
            if key not in ints:
                ints[key] = [t, t]
            ints[key][1] = t
    return ints


def flowrows(inp, slack=2, mc=1484000, scale=1.0327):
    h, a, A, k, d, D = inp
    H = np.arange(932)
    tau = H[:, None] * scale
    L, R = np.where((abs(tau - H[None, :]) <= slack) & (H[None, :] >= H[:, None]))
    rows = []
    for (u, v), (mn, mx) in sorted(lattice2(mc).items()):
        if u > 89 or v > 693:
            continue
        if u == -1:
            right = np.where(d[v - k[0]])[0]
            left = right * 0 - 1
        elif v == -1:
            left = np.where(a[u - h[0]] & (H * scale >= 931 - slack))[0]
            right = left * 0 - 1
        else:
            use = a[u - h[0], L] & d[v - k[0], R]
            left = L[use]
            right = R[use]
        if len(left):
            rows.append(
                np.stack(
                    [left, left * 0 + u, right, right * 0 + v, left * 0 + mn, left * 0 + mx], 1
                )
            )
    return np.concatenate(rows)


def problem(bands, slack=2, mc=1484000, scale=1.0327):
    inp = (*prepare(bands[0]), *prepare(bands[1]))
    h, a, A, k, d, D = inp
    V = flowrows(inp, slack, mc, scale)
    R = cover(V, SimpleNamespace(h=h, ink=A), 0)
    M = cover(V, SimpleNamespace(h=k, ink=D), 2)
    B = vstack([R, M], format="csr")
    E, id0 = np.unique(V[:, [0, 2]], axis=0, return_inverse=True)
    print(
        "V",
        V.shape,
        "B",
        B.shape,
        B.nnz,
        "miss",
        np.sum(np.diff(B.indptr) == 0),
        "E",
        E.shape,
        "n1",
        sum(np.diff(B.indptr) == 1),
        flush=True,
    )
    return V, B, E, id0.flatten()


def solve2(bands, make_problem=problem, extra_count=366, tail_count=None):
    # 每列对应的名额必须恰好用完。任意两个非空列对不能出现先后顺序颠倒。
    t = time.time()
    V, B, E, id0 = make_problem(bands)
    M = cp_model.CpModel()
    ink = [M.new_bool_var("") for _ in range(len(V))]
    for i in range(B.shape[0]):
        js = B.indices[B.indptr[i] : B.indptr[i + 1]]
        M.add_bool_or(ink[j] for j in js)
    print("ink", time.time() - t, flush=True)
    fs = [M.new_int_var(0, 13, "") for _ in E]
    us = [M.new_bool_var("") for _ in E]
    edges = defaultdict(list)
    ac = defaultdict(list)
    dc = defaultdict(list)
    at = defaultdict(list)
    for j, e in enumerate(id0):
        edges[e].append(j)
    for i, (x, y) in enumerate(E):
        M.add(fs[i] <= 13 * us[i])
        M.add(fs[i] >= us[i])
        M.add(sum(ink[j] for j in edges[i]) <= fs[i])
        if x >= 0:
            ac[x].append(i)
            at[x].append((y if y >= 0 else 932, i))
        if y >= 0:
            dc[y].append(i)
    for i, num in enumerate(np.bincount(POS)):
        M.add(sum(fs[j] for j in ac[i]) == int(num))
        M.add(sum(fs[j] for j in dc[i]) == int(num))
    for x in range(932):
        for y, i in at[x]:
            for x2 in range(x + 1, min(x + 8, 932)):
                for y2, j in at[x2]:
                    if y2 < y:
                        M.add_bool_or([us[i].Not(), us[j].Not()])
    print("flow", time.time() - t, flush=True)
    # 用 cutcheck.py 从原图另行证明的必要下界。检验它能否达到。
    if extra_count is not None and extra_count > 0:
        M.add(sum(fs[j] for j, e in enumerate(E) if e[0] < 0) == extra_count)
    elif tail_count is not None:
        tail = np.bincount(POS[12000 - tail_count :], minlength=932)
        for j, (x, y) in enumerate(E):
            if y < 0:
                M.add(fs[j] == int(tail[x]))
    S = cp_model.CpSolver()
    # 第二对用两个工作线程找任一可行解。重搜可能产生另一个同样成立的构造。
    S.parameters.num_workers = 2 if tail_count is None else 1
    S.parameters.random_seed = 77
    S.parameters.linearization_level = 0
    S.parameters.log_search_progress = False
    res = S.solve(M)
    print("solution", S.status_name(res), time.time() - t)
    if res in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        q = np.array([S.value(v) for v in ink])
        n = np.array([S.value(v) for v in fs])
        for j, cap in enumerate(n):
            ix = edges[j]
            q[ix[0]] += cap - q[ix].sum()
        return V, B, E, id0, n, (q > 0).astype(int)
    raise RuntimeError(S.status_name(res))


def compact(bands, make_problem=problem, extra_count=366, tail_count=None):
    # 移去不影响覆盖的冗余点。完整计数稍后由运输问题补足。
    V, B, E, id0, n, z = solve2(bands, make_problem, extra_count, tail_count)
    U = B @ z
    C = B.tocsc()
    for i in np.flatnonzero(z):
        idx = C.indices[C.indptr[i] : C.indptr[i + 1]]
        if np.all(U[idx] > 1):
            z[i] = 0
            U[idx] -= 1
    print("compact", z.sum(), "slots", n.sum())
    return V, B, E, id0, n, z


def choose(V, idx, E, n, z, kind, lower=(-0.214 / 0.15, -0.384 / 0.23)):
    # 给一类所有位置匹配标准正态理论分位点，概率空间最短运输。
    sel = {"paired": (E[:, 0] >= 0) & (E[:, 1] >= 0), "conly": E[:, 1] < 0, "monly": E[:, 0] < 0}[
        kind
    ]
    sel &= n > 0
    existing = np.where(sel[idx])[0]
    N = int(n[sel].sum())
    active = V[existing, 4:]
    unique, inv = np.unique(active, axis=0, return_inverse=True)
    L = len(unique)
    b1, b2 = ndtr(lower)
    l, h = (b2, b1) if kind == "monly" else (b1, 1)
    q = ndtri(l + (h - l) * (np.arange(N) + 0.5) / N)
    k = np.searchsorted(unique[:, 1], q * 10000, side="left").clip(0, L - 1)
    initial = np.bincount(inv, weights=z[existing], minlength=L).astype(int)
    supply = n - np.bincount(idx, weights=z, minlength=len(n)).astype(int)
    supply[~sel] = 0
    delta = initial - np.bincount(k, minlength=L)
    # 先分配每条边上的剩余量，再用排序数轴的两向流惩罚分布偏差。
    net = min_cost_flow.SimpleMinCostFlow()
    u, v = idx[existing] + L, inv
    net.add_arcs_with_capacity_and_unit_cost(
        u, v, np.full(len(u), N, dtype=int), np.zeros(len(u), int)
    )
    t = np.arange(L - 1)
    for source, target in [(t, t + 1), (t + 1, t)]:
        net.add_arcs_with_capacity_and_unit_cost(
            source, target, np.full(len(t), N), np.ones(len(t), int)
        )
    net.set_nodes_supplies(np.arange(len(supply) + L), np.r_[delta, supply])
    status = net.solve()
    assert status == net.OPTIMAL
    reps = z[existing] + net.flows(np.arange(len(u)))
    jj = np.repeat(existing, reps)
    order = np.argsort(V[jj, 4], kind="stable")
    jj = jj[order]
    assert len(jj) == N
    zvals = np.clip(np.rint(10000 * q).astype(int), V[jj, 4], V[jj, 5])
    upper = np.max(abs((ndtr(zvals / 10000) - l) / (h - l) - ((np.arange(N) + 0.5) / N))) + 0.5 / N
    print(
        kind,
        "N",
        N,
        "intervals",
        L,
        "max D",
        upper,
        "mean",
        np.mean(zvals) / 1e4,
        "resid q",
        np.mean(abs(q - zvals / 10000)),
    )
    return np.column_stack((V[jj, :4], zvals, zvals))


def witness(R):
    x, h, y, k, mi, ma = R.T
    idx = np.lexsort((k, h, x, np.where(y < 0, 932, y)))
    x, h, y, k, mi, ma = R[idx].T
    assert np.array_equal(x[x >= 0], POS) and np.array_equal(y[y >= 0], POS)
    return (mi + ma) // 2


if __name__ == "__main__":
    bands = cm(sys.argv[1])
    out = Path(sys.argv[2])
    assert out.resolve() != CFILE.resolve(), "请另存构造"
    V, B, E, id0, n, z = compact(bands)
    rows = np.concatenate([choose(V, id0, E, n, z, kind) for kind in ["paired", "conly", "monly"]])
    ts = witness(rows)
    np.savetxt(out, ts, fmt="%d", comments="", header="数学构造_标准化数值乘10000_非实测")
    verify_cm(bands, out)
