"""复建第三对。python construct_be.py 论文目录 新证书.csv
按中心露出情况估计每列的近似位置，只为缩小搜索范围。最终逐格核对不使用这一近似。
"""

from construct_cm import compact, choose, witness, vstack, cover
from verify_be import *
from scipy.ndimage import gaussian_filter1d


def gridpair(m1=1265, m2=8647, s1=150, s2=200, c1=1090, c2=8150):
    s = np.arange(-30000, 49001)
    ta = m1 * 10000 + s1 * s
    td = m2 * 10000 + s2 * s
    h = ((ta - 10000000) * 733 + 49999999) // 50000000
    k = (td * 733 + 139999999) // 140000000
    aset = ta >= c1 * 10000
    dset = td >= c2 * 10000
    mat = np.stack([np.where(aset, h, -1), k], 1)[dset]
    keys, ix, count = np.unique(mat, return_index=True, return_counts=True, axis=0)
    return np.c_[keys, s[dset][ix], s[dset][ix + count - 1]]


def pair(g, a, d):
    p = np.zeros((len(a.h), len(d.h)), bool)
    e = np.zeros(len(d.h), bool)
    for h, k, v, w in g:
        if h < 0:
            e[k - d.h[0]] = True
        else:
            p[h - a.h[0], k - d.h[0]] = True
    return p, e


def route(a, d, p, e, s=1.128):
    x, y = np.where((abs(np.arange(932)[:, None] * s - np.arange(932)[None, :]) <= 12))
    F = (p.astype(int) @ d.possible) > 0
    G = (p.T.astype(int) @ a.possible) > 0
    am = a.forced
    dm = d.forced & ~e[:, None]
    L = F.mean(1)
    K = G.mean(1)
    ww = 1 / np.maximum(L, 0.001) ** 0.7
    zz = 1 / np.maximum(K, 0.001) ** 0.7
    c = ((am[:, x] & F[:, y]) * ww[:, None]).sum(0)
    b = ((dm[:, y] & G[:, x]) * zz[:, None]).sum(0)
    ss = np.zeros((932, 932))
    ss[x, y] = c + b
    ss = np.minimum(ss, 15.0)
    # 按横轴前后各 10 列平滑局部得分，再平滑各列位移。
    out = []
    for i in range(932):
        if s * i > 931:
            out.append(out[-1] + 1.128)
            continue
        q = np.arange(max(0, i - 10), min(932, i + 11))
        u = (q[:, None] * s + np.arange(-9, 10)[None, :]).round().astype(int)
        a0 = ss[q[:, None], u.clip(0, 931)]
        a0[(u < 0) | (u > 931)] = 0
        off = gaussian_filter1d(a0.sum(0), 0.82)
        out.append(i * s + off.argmax() - 9)
    T = np.array(out)
    J = gaussian_filter1d(T - np.arange(932) * s, 6) + np.arange(932) * s
    return J, ss


def be_rows(bands, v=2):
    a, d = bands
    g = gridpair()
    p, e = pair(g, a, d)
    X, ss = route(a, d, p, e)
    X[790:] = np.arange(790, 932) * 1.128 - 1.2
    x, y = np.where(
        (np.abs(np.arange(932)[None, :] - X[:, None]) <= v)
        & (np.arange(932)[None, :] >= np.arange(932)[:, None])
    )
    rows = []

    def add(x, h, y, k, l, u):
        if len(x):
            rows.append(np.stack([x, x * 0 + h, y, y * 0 + k, x * 0 + l, x * 0 + u], 1))

    for h, k, l, u in g:
        if h < 0:
            j = np.where(d.possible[k - d.h[0]])[0]
            add(j * 0 - 1, -1, j, k, l, u)
        else:
            ok = a.possible[h - a.h[0], x] & d.possible[k - d.h[0], y]
            add(x[ok], h, y[ok], k, l, u)
    # 末尾 B 另行保留；只需逐个 B 格的标准化数区间。
    for h in np.unique(g[g[:, 0] >= 0, 0]):
        sub = g[g[:, 0] == h]
        j = np.where(a.possible[h - a.h[0]] & (X >= 931 - v))[0]
        add(j, h, j * 0 - 1, -1, sub[:, 2].min(), sub[:, 3].max())
    return np.concatenate(rows)


def be_problem(bands):
    V = be_rows(bands, 2)
    B = vstack([cover(V, bands[0], 0), cover(V, bands[1], 2)], format="csr")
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
        flush=True,
    )
    return V, B, E, id0.flatten()


if __name__ == "__main__":
    bands = be(sys.argv[1])
    out = Path(sys.argv[2])
    assert out.resolve() != BFILE.resolve(), "请另存构造"
    V, B, E, id0, n, z = compact(bands, be_problem, extra_count=None, tail_count=1344)
    rows = np.concatenate(
        [
            choose(V, id0, E, n, z, kind, lower=(-0.175 / 0.15, -0.497 / 0.2))
            for kind in ["paired", "conly", "monly"]
        ]
    )
    ts = witness(rows)
    np.savetxt(out, ts, fmt="%d", comments="", header="数学构造_标准化数值乘10000_非实测")
    verify_be(sys.argv[1], bands, out)
