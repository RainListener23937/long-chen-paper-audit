"""同一篇文献 20 条带的所有两两组合，以及 A、D 的整圈移位。
用法  python controls.py 论文目录 输出目录
"""

from grid import *
from itertools import combinations
import csv


def pick(img, p, tol=2.0):
    # 密集区按红、蓝、绿的顺序作图。青、品红两组另取没有图例的区域。
    base = [(330, 518), (365, 541), (388, 542), (320, 505)]
    top = [(22, 329), (16, 323), (20, 315), (22, 281)]
    for j in (0, 3, 4):
        left, right = base[p] if j == 0 else top[p]
        if j == 3:
            left = 140
        rows = np.arange(left, right)
        cols = np.arange(182 if j == 4 else 2, 682)
        x = np.arange(-3, 935)
        data = img[rows[:, None], X0[p] + cols]
        r, g, b = data.transpose(2, 0, 1)
        ticks = np.linspace(554, 16.5, [9, 11, 10, 8][p])
        yy = rows - Y0[p] + 554
        near = np.min(abs(yy[:, None] - ticks), axis=1) <= 3
        omit = near[:, None] & ((cols < 9) | (cols > 673))[None, :]

        def sep(w):
            return decode(w, yy, cols, x, tol, omit)

        if j == 0:
            white = (r + g + b - 255) / 2
            lower, upper, h = sep(white)
            red, blue, green = sep(r - white), sep(b - white), sep(g - white)
            bands = [(0, red[0], ~lower), (1, blue[0], ~(lower | red[0])), (2, green[0], green[1])]
        elif j == 3:
            ri, rp, h = sep(255 - r)
            wi = sep(r + g - 255)[0]
            bands = [(3, ri, ~wi)]
        else:
            lo, hi, h = sep(255 - g)
            bands = [(4, lo, hi)]
        for k, must, can in bands:
            ok = counts(can) == len(DIAMOND)
            n = counts(ok)
            forced = (counts(must & (n == 1)) > 0) & ok
            safe = (
                (x[None, :] >= (255 if k == 4 else 10))
                & (x[None, :] <= 921)
                & (h[:, None] >= h[10])
                & (h[:, None] <= h[-11])
            )
            assert not (must & (n == 0) & safe).any()
            iy, ix = np.nonzero(forced & safe)
            yield np.column_stack((x[ix], h[iy]))


def peaks(data, start, k):
    a = np.full(922 - start, -1, int)
    part = data[data[:, 0] >= start]
    np.maximum.at(a, part[:, 0] - start, part[:, 1])
    return np.nonzero(a >= np.sort(a)[-k])[0]


def match(a, b, n, gap):
    # 仅跳过完全没有连边的移位。对每个偏移求二分图最大匹配，每列只用一次。
    best, at, zero = 0, [], 0
    for s in np.unique((b[None, :, None] - a[:, None, None] - np.arange(gap + 1)) % n):
        links = [np.where((b - x - s) % n <= gap)[0] for x in a]
        owner = {}

        def augment(i, seen):
            for j in links[i]:
                if j in seen:
                    continue
                seen.add(j)
                if j not in owner or augment(owner[j], seen):
                    owner[j] = i
                    return True
            return False

        m = sum(augment(i, set()) for i in range(len(a)))
        if s == 0:
            zero = m
        if m > best:
            best, at = m, [s]
        elif m == best:
            at.append(s)
    return best, at, zero


def ranksets(traces, out):
    with (out / "190对高点位置.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "组1 组2 取前几列 向右最多几列 有效列数 含并列组1 含并列组2 原位命中 全移位最高 达到最高的位移数 首个最佳位移 组1列号 组2列号".split()
        )
        for k, gap in [(3, 1), (3, 2), (10, 1), (10, 2)]:
            scores, ad = [], None
            for i, j in combinations(range(20), 2):
                start = 255 if 4 in (i % 5, j % 5) else 10
                a, b = [peaks(traces[m], start, k) for m in [i, j]]
                m, pos, zero = match(a, b, 922 - start, gap)
                if (i, j) == (0, 17):
                    ad = (m, zero, len(a), len(b))
                else:
                    scores.append(m)
                w.writerow(
                    [
                        NAMES[i],
                        NAMES[j],
                        k,
                        gap,
                        922 - start,
                        len(a),
                        len(b),
                        zero,
                        m,
                        len(pos),
                        pos[0],
                        *[" ".join(map(str, z + start)) for z in [a, b]],
                    ]
                )
            print(
                "前",
                k,
                "容许向右",
                gap,
                "A/D 最高、原位、两组列数",
                ad,
                "其余 189 对最高",
                max(scores),
                "频数",
                np.bincount(scores),
            )


def displaced(bands, traces, out):
    a, d = bands
    am, dm = a.possible[:, 10:-10], d.possible[:, 10:-10]
    red, green = a.ink[:, 15:-15], d.ink[:, 15:-15]
    # 先在连续时间轴判断两段量化区间是否相交，不以证书的离散取值为限。
    u = a.h[:, None]
    v = d.h[None, :]

    def mapped(z):
        return 24000 * z + 20453 * 733

    ok = (mapped(u - 1) < 70000 * v) & (mapped(u) > 70000 * (v - 1))
    A, D = np.zeros_like(am), np.zeros_like(dm)
    for i, j in zip(*np.nonzero(ok)):
        A[i] |= dm[j]
        D[j] |= am[i]
    x1, h1 = traces[0].T
    x2, h2 = traces[17].T
    print("两组有效目标色格", red[:, 4:-4].sum(), green[:, 4:-4].sum())
    with (out / "整图错位.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow("向右最多几列 位移 A中心缺 D中心缺 合计中心缺 A墨格缺 D墨格缺 合计墨格缺".split())
        for gap in (1, 2):
            AA = np.logical_or.reduce([np.roll(A, -k, 1) for k in range(gap + 1)])
            DD = np.logical_or.reduce([np.roll(D, k, 1) for k in range(gap + 1)])
            if gap == 1:
                bad = ~DD[h2 - d.h[0], x2 - 10]
                print("放开 D 独有项前，反查缺失", list(zip(x2[bad].tolist(), h2[bad].tolist())))
            DD[d.h == 240] = True
            result = []
            for s in range(-455, 457):
                ma = am & np.roll(AA, -s, 1)
                md = dm & np.roll(DD, s, 1)
                n1 = np.count_nonzero(~ma[h1 - a.h[0], x1 - 10])
                n2 = np.count_nonzero(~md[h2 - d.h[0], x2 - 10])
                r = np.count_nonzero((red & ~binary_dilation(ma, DIAM))[:, 4:-4])
                g = np.count_nonzero((green & ~binary_dilation(md, DIAM))[:, 4:-4])
                result.append([gap, s, n1, n2, n1 + n2, r, g, r + g])
            w.writerows(result)
            res = np.array(result)
            print(
                "容许向右",
                gap,
                "零缺口位移",
                res[res[:, -1] == 0, 1],
                "剔除 0 及正负一后的最少未解释墨格",
                res[abs(res[:, 1]) > 1, -1].min(),
            )


if __name__ == "__main__":
    path, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    traces = [q for i, img in enumerate(images(path)) for q in pick(img, i)]
    print("20 组必有中心数", *[len(t) for t in traces])
    ranksets(traces, out)
    displaced(both(path), traces, out)
