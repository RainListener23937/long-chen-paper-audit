"""复核 CN109783235A 申请公布稿的两机迁移与分派。所有负载都是构造值。"""

from fractions import Fraction as F
from itertools import combinations, product
from math import ceil, floor, log


def h(x, y):
    return sum(p / (x + y) * log((x + y) / p) for p in (x, y) if p > 0)


def batch(pair, gate, n=50):
    """按第 4 步试放大小为 6 的请求，所有候选均须在实际容量内。"""
    count = 0
    for _ in range(n):
        a, b = pair
        assert h(a, b) >= gate
        trials = [(a + 6, b), (a, b + 6)]
        assert all(max(x) * 0.6 <= 100 for x in trials)
        legal = [x for x in trials if h(*x) > h(a, b)]
        if not count:
            print("首项前", pair, "当前熵与两个候选熵", h(a, b), *(h(*x) for x in trials))
        if not legal:
            break
        assert len(legal) == 1
        pair = legal[0]
        assert abs(pair[0] - pair[1]) == 3
        count += 1
    print("成功分派", count, "最终负载", pair, "熵", h(*pair), "资源最高百分点", max(pair) * 0.6)
    return count, pair


def single_resource():
    # 三项资源每单位分别占 0.2、0.4、0.6 个百分点，三列归一化后相同。
    print("一、迁 3 还是迁 4")
    print("给 B 加 2、B 上的 4 完成", h(7, 4), h(7, 6), h(7, 2))
    assert h(9, 4) < h(7, 4) < h(7, 6) and h(7, 2) < 0.60 < h(7, 4)
    assert h(4, 5) > h(3, 6) > 0.60 and h(0, 9) == 0
    assert batch((4, 5), 0.60) == (0, (4, 5))
    assert batch((3, 6), 0.60) == (50, (153, 156))
    # 两个不同的整数动作均要严格跨过均值并增熵，暴力找最小总量。
    feasible = [
        (u + v + w, u, v, w)
        for u, v, w in product(range(1, 9), repeat=3)
        if u + v + w <= 9 and (v + w - u) / 2 < v < w < v + w - u
    ]
    assert feasible == [(9, 2, 3, 4)]
    print("最小总量、接收方负载、两个迁移选项", feasible[0])

    print("二、迁移和分派的先后")
    print("h(5/16)", h(5, 11))
    assert h(4, 1) < h(5, 11) < 0.64 < h(2, 3)
    assert batch((2, 3), 0.64) == (0, (2, 3))
    # [0089] 先按 [0091] 分派，整批分完再检查迁移门限。
    assert h(4, 7) > 0.64
    assert batch((4, 1), 0) == (50, (154, 151))


A = tuple(map(F, (4, 90, 99)))
B = tuple(map(F, (1, 80, 97)))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def scale(c, u):
    return tuple(c * x for x in u)


def move(u, t):
    # u=-A 表示从 A 给 B，u=B 表示从 B 给 A。
    return add(A, scale(t, u)), add(B, scale(-t, u))


def summary(a, b, old=None):
    assert min(a + b) >= 0 and max(a + b) <= 100
    f = [1 - h(x, y) / log(2) for x, y in zip(a, b)]
    assert sum(f) > 0
    w = old if old is not None else [x / sum(f) for x in f]
    pa, pb = [sum(wi * xi for wi, xi in zip(w, u)) for u in (a, b)]
    return w, pa / (pa + pb), h(pa, pb)


def directions():
    print("三、三项资源的负载差与熵")
    w0, p0, h0 = summary(A, B)
    assert p0 > 0.5 and h0 < 0.58
    neg = scale(-1, A)
    for label, u, t in [
        ("初始", B, 0),
        ("A 给 B", neg, F(1, 100)),
        ("B 给 A", B, F(1, 100)),
        ("互换", add(neg, B), F(1, 100)),
        ("B 磁盘满", neg, F(1, 33)),
        ("A 磁盘满", B, F(1, 97)),
    ]:
        a, b = move(u, t)
        w, p, H = summary(a, b)
        _, p_old, H_old = summary(a, b, w0)
        gap = add(a, scale(-1, b))
        print(
            label,
            "各列差",
            tuple(map(float, gap)),
            "重算权重",
            w,
            "原权 A 占比",
            p_old,
            "原权熵",
            H_old,
            "新权熵",
            H,
        )
        if label == "A 给 B":
            assert H < h0 < 0.58 < H_old and all(abs(x) < y for x, y in zip(gap, (3, 10, 2)))
        if label == "B 给 A":
            assert H_old < h0 < 0.58 < H and all(x > y for x, y in zip(gap, (3, 10, 2)))
        if label == "互换":
            assert min(H, H_old) > 0.58
    certify()


def cycle():
    print("四、每轮试算后是否重定权重")
    jobs = {
        "u": (14, 10, 9),
        "v": (4, 11, 7),
        "t": (3, 5, 4),
        "w": (13, 6, 9),
        "z": (5, 11, 10),
        "e": (4, 8, 2),
    }

    def totals(names):
        return tuple(sum(jobs[key][i] for key in names) for i in range(3))

    def score(pair, old=None):
        return summary(*map(totals, pair), old)

    X = ("uvt", "wz")
    Y = ("uv", "wzt")
    gate = 0.687
    assert score(("uvt", "wze"))[2] > gate
    choices = {X: [], Y: []}
    for start, source in ((X, 0), (Y, 1)):
        w, p, H = score(start)
        print(start, "权重", w, "A 占比", p, "系统熵", H)
        assert H < gate and (p > 0.5) == (source == 0)
        group = start[source]
        fixed, new = [], []
        for k in range(1, len(group) + 1):
            for sel in combinations(group, k):
                pair = list(start)
                pair[source] = "".join(j for j in group if j not in sel)
                pair[1 - source] += "".join(sel)
                choices[start].append((sel, tuple(pair)))
                _, p1, h1 = score(pair, w)
                _, p2, h2 = score(pair)
                print("迁出", "".join(sel), "本轮权重", h1, "迁后权重", h2)
                if h1 > H:
                    fixed.append(sel)
                if h2 > H:
                    new.append(sel)
                if sel == ("t",):
                    assert all((p - 0.5) * (r - 0.5) < 0 for r in (p1, p2))
        assert fixed == [("t",)] and new == ([("t",)] if start == X else [])
    # 在 Y 中对换 v 和 z
    pair = ("uz", "wvt")
    print("对换后", list(map(totals, pair)), score(pair)[2])
    assert score(pair)[2] > gate
    check_cycle(totals, (X, Y), choices)


# 有理数区间。g(z) = ln 2 - h((1+z)/2,(1-z)/2)，g' = atanh(z)。
# 各取前 28 项，尾和绝对值不超过首个舍去项除以 1-z^2。端点向外取整。
M = 10**18
N = 28


def scalar(x):
    return F(x), F(x)


def enclose(a, b):
    assert a <= b
    return F(floor(M * a), M), F(ceil(M * b), M)


def total(*args):
    return enclose(sum(x for x, y in args), sum(y for x, y in args))


def times(a, b):
    vals = [x * y for x in a for y in b]
    return enclose(min(vals), max(vals))


def mul(c, a):
    return times(scalar(c), a)


def g(z):
    assert type(z) is F and abs(z) < 1
    r = sum(z ** (2 * k) / (2 * k * (2 * k - 1)) for k in range(1, N + 1))
    tail = z ** (2 * N + 2) / ((2 * N + 2) * (2 * N + 1) * (1 - z * z))
    return enclose(r, r + tail)


def gp(z):
    assert type(z) is F and 0 <= z < 1
    r = sum(z ** (2 * k + 1) / (2 * k + 1) for k in range(N))
    return enclose(r, r + z ** (2 * N + 1) / ((2 * N + 1) * (1 - z * z)))


def trial_bounds(total_fn, state, target):
    """每个请求每项资源允许固定偏差 ±0.05 个百分点，state 供定权，target 供取用量。"""
    log2 = mul(2, gp(F(1, 3)))

    def G(z):
        return log2 if z == 1 else g(F(z))

    def absolute(a, b):
        assert a <= b
        return (0 if a <= 0 <= b else min(abs(a), abs(b))), max(abs(a), abs(b))

    def box(names):
        error = F(len(names), 20)
        return [(x - error, x + error) for x in total_fn(names)]

    weights = []
    for (a, b), (c, d) in zip(*map(box, state)):
        left, right = absolute((a - d) / (a + d), (b - c) / (b + c))
        weights.append((G(left)[0], G(right)[1]))
    assert min(x for x, y in weights) > 0
    scores = []
    U, V = map(box, target)
    # 固定权重后，(A-B)/(A+B) 随 A 增而增、随 B 增而减。
    # 只变一个权重时它是一次分式，故在区间端点取极值。
    for weights_at_corner in product(*weights):
        for side in (0, 1):
            a = sum(x[side] * w for x, w in zip(U, weights_at_corner))
            b = sum(y[1 - side] * w for y, w in zip(V, weights_at_corner))
            scores.append((a - b) / (a + b))
    low, high = min(scores), max(scores)
    lo, hi = absolute(low, high)
    return log2[0] - G(hi)[1], log2[1] - G(lo)[0], low, high


def check_cycle(total_fn, states, possible_moves):
    X, Y = states
    gate = F(687, 1000)

    def display(label, interval):
        lbound, ubound = interval[:2]
        print(label, f"[{floor(lbound * 10**7) / 10**7:.7f}, {ceil(ubound * 10**7) / 10**7:.7f}]")

    print("每个分量独立允许固定偏差 ±0.05 个百分点")
    before = ("uvt", "wze")
    swap = ("uz", "wvt")
    for label, pos in [("旧任务完成前", before), ("双向互换", swap)]:
        result = trial_bounds(total_fn, pos, pos)
        display(label, result)
        assert result[0] > gate
    x = trial_bounds(total_fn, X, X)
    y = trial_bounds(total_fn, Y, Y)
    assert x[2] > 0 and y[3] < 0 and x[1] < y[0] < y[1] < gate
    for name, pos, actual in [("X", X, x), ("Y", Y, y)]:
        display(name, actual)
        others = []
        assert len(possible_moves[pos]) == 7
        for jobs, target in possible_moves[pos]:
            trial = trial_bounds(total_fn, pos, target)
            updated = trial_bounds(total_fn, target, target)
            if jobs == ("t",):
                assert target == (Y if pos == X else X)
                display(name + " 试迁 t", trial)
                assert trial[0] > gate
                assert (
                    (trial[3] < 0 and updated[3] < 0)
                    if pos == X
                    else (trial[2] > 0 and updated[2] > 0)
                )
            else:
                others.extend([trial[1], updated[1]])
        assert max(others) < actual[0]
        print(name, "其他候选上界", ceil(max(others) * 10**7) / 10**7)


def certify():
    T = add(A, B)
    neg = scale(-1, A)

    def z(u, t):
        a, b = move(u, t)
        return tuple((ai - bi) / s for ai, bi, s in zip(a, b, T))

    z0 = z(neg, F(0))
    n = total(*(mul(t * r, g(r)) for t, r in zip(T, z0)))
    d = total(*(mul(t, g(r)) for t, r in zip(T, z0)))
    assert d[0] > 0
    Z = times(n, (1 / d[1], 1 / d[0]))
    assert F(".46") < Z[0] and Z[1] < F(".47")

    def diff(r):
        return total(scalar(r), mul(-1, Z))

    # z_j(t) 仿射，检查两端即可。容量界来自磁盘，保留用量等于 100 的情形。
    for u, target, limit in ((neg, B, F(1, 33)), (B, A, F(1, 97))):
        assert min((100 - x) / abs(y) for x, y in zip(target, u)) == limit
        for t in (F(0), limit):
            cpu, mem, disk = z(u, t)
            assert F(".55") < cpu < F(".61")
            assert 0 < mem < F(".07") and abs(disk) < F(".07")
        c0, c1, c2 = [4 * x * x / s for x, s in zip(u, T)]
        assert c0 <= F("12.8") and c1 > 150 and c2 > 192
    # 对 z>=0，atanh(z)<=z/(1-z^2)。对负 z，二阶括号 <= -Z。
    assert (3 * F(".61") - F(".46")) / (1 - F(".61") ** 2) < F("2.2")
    assert 3 * F(".07") - F(".46") == -F(".25")
    bound = F("2.2") * F("12.8") - F(".25") * (150 + 192)
    assert bound < -57
    # 系统熵权的第一项保持 >0.96。g(x) 夹在 x^2/2 与 x^2/[2(1-x^2)]。
    lo = F(".55") ** 2 / 2
    hi = F(".07") ** 2 / (2 * (1 - F(".07") ** 2))
    assert lo / (lo + 2 * hi) > F(".96")
    assert F(".96") * (3 - F(8, 33)) - F(".04") * 4 > 0
    # P_A 的右端值为正，P_B 的左端导数为负。严格凹性分别决定整段符号。
    end = z(neg, F(1, 33))
    pa = total(*(mul(s, times(g(r), diff(r))) for s, r in zip(T, end)))
    pb = total(*(mul(2 * b, total(g(r), times(gp(r), diff(r)))) for b, r in zip(B, z0)))
    assert pa[0] > F(".0189") and pb[1] < F("-3.92")
    for name, (lower, h1) in [("Z0", Z), ("P_A(1/33)", pa), ("P_B'(0)", pb)]:
        print(name, f"[{floor(lower * 10**10) / 10**10:.10f}, {ceil(h1 * 10**10) / 10**10:.10f}]")
    print("全段 P 的二阶导数 <", float(bound), "。以各自初态为基准，高向低全降熵，低向高全升熵。")


if __name__ == "__main__":
    single_resource()
    directions()
    cycle()
