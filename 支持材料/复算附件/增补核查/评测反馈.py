"""CN109783106B 第 8–11 页。每次删、插、换各计 1，保留每条最优路径的操作计数。"""

from collections import Counter
from decimal import ROUND_DOWN, ROUND_HALF_UP, ROUND_UP, Decimal
from itertools import permutations, product
from math import comb
from string import ascii_lowercase


def distance(a, b, zero):
    # A 为学生输出，B 为预设输出。zero=True 使用 [0070]–[0073]，否则首行、首列累加。
    # 每格为 (代价, 所有最优的 (删除数, 插入数, 替换数))。零边界不计操作。
    row = [(0, {(0, 0, 0)}) if zero else (j, {(0, j, 0)}) for j in range(len(b) + 1)]
    for i, x in enumerate(a, 1):
        prev = row
        row = [(0, {(0, 0, 0)}) if zero else (i, {(i, 0, 0)})]
        for j, y in enumerate(b, 1):
            if x == y:
                row.append(prev[j - 1])
                continue
            choices = (prev[j], row[j - 1], prev[j - 1])
            low = min(d for d, _ in choices)
            paths = {
                tuple(n + (k == op) for k, n in enumerate(path))
                for op, (d, counts) in enumerate(choices)
                if d == low
                for path in counts
            }
            row.append((low + 1, paths))
    return row[-1]


def missing_suffix():
    # 穷举全部六种次序。按 [0085]、[0086]、[0087] 的先后顺序判断。
    for suffix in permutations("abc"):
        target = "ab" + "".join(suffix)
        d, paths = distance("ab", target, True)
        assert distance("ab", target, False) == (3, {(0, 3, 0)})
        result = {
            "0085" if d == delete else "0086" if d == insert else "0087"
            for delete, insert, _ in paths
        }
        print("ab", target, d, sorted(paths), sorted(result))
    assert distance("ab", "abacb", True) == (1, {(1, 0, 0), (0, 1, 0), (0, 0, 1)})
    for i in range(3):
        print(
            "ab 和 abba 的第", i, "行", [distance("ab"[:i], "abba"[:j], True)[0] for j in range(5)]
        )
    for k in range(2, 101):
        target = "a" + "b" * k + "a"
        assert distance("ab", target, True) == (1, {(1, 0, 0)})
        assert distance("ab", target, False) == (k, {(0, k, 0)})
    print("ab 与 a b^k a，k=2 至 100，原式均删 1，累加边界均插 k")
    for r in (1, 2, 5, 25, 100):
        a = "abc" * r
        assert distance(a, a + "ab", True) == (1, {(1, 0, 0)})
        assert distance(a, a + "ab", False) == (2, {(0, 2, 0)})
    print("学生前 300 字符全对，只少最后两个字符，仍计删 1")


def summary(a, b):
    # 对每格保留 (最小编辑次数, 所有最优路中最多的插入次数)。
    # 若同价，特意挑插入最多的一条，给“少输出”提示最有利的机会。
    prev = [(0, 0)] * (len(b) + 1)
    for char in a:
        curr = [(0, 0)]
        for j, other in enumerate(b, 1):
            if char == other:
                curr.append(prev[j - 1])
            else:
                d, k = prev[j]
                e, left_count = curr[j - 1]
                f, m = prev[j - 1]
                best = min(d, e, f)
                num = max(
                    k if d == best else 0, left_count + 1 if e == best else 0, m if f == best else 0
                )
                curr.append((1 + best, num))
        prev = curr
    return prev[-1]


def exhaustive():
    counts = Counter()
    for chars in product(ascii_lowercase, repeat=4):
        counts[summary("ab", "ab" + "".join(chars))] += 1
    return counts


def compressed():
    # 用 distance 函数的全部最优计数集合独立查对。a、b 以外的字母和学生的两个字符都不等，
    # 故每个 x 可代表 24 种选择，各位置相互独立。
    counts = Counter()
    conditions = Counter()
    no_common_subsequence = 0
    for suffix in map("".join, product("abx", repeat=4)):
        weight = 24 ** suffix.count("x")
        target = "ab" + suffix
        d, paths = distance("ab", target, True)
        k = max(p[1] for p in paths)
        # 对照手算的三组互斥条件。x 代表任意不同于 a、b 的字母。
        u, v, w, z = suffix
        zero = w + z == "ab"
        one = not zero and v == "a" and "b" in w + z
        two = u == "a" and z == "x" and ((w == "b" and v != "a") or (w == "x" and v == "b"))
        assert (d == k) == (zero or one or two)
        assert not (zero or one or two) or d == int(one) + 2 * int(two)
        # 零距离先触发 [0085]。其余情形只有后缀为 ab 加其他字母时必定触发 [0086]。
        assert (d > 0 and all(p[1] == d for p in paths)) == (v + w + z == "abx")
        counts[d, k] += weight
        assert d <= 2
        assert all(4 + delete - insert >= 2 and 4 + delete > d for delete, insert, _ in paths)
        assert distance("ab", target, False) == (4, {(0, 4, 0)})
        if d == 0:
            label = "零距离"
        elif all(p[0] == d for p in paths):
            label = "所有最优路只删"
        elif all(p[1] == d for p in paths):
            label = "所有最优路只插"
        elif k == d:
            label = "有纯插入路但存在并列"
        else:
            label = "没有纯插入路，也非全部只删"
        conditions[label] += weight
        # ab 是某个后缀的子序列，则必须在四字母续串中先找到 a 再找到 b。
        if "b" not in suffix.partition("a")[2]:
            no_common_subsequence += weight
            assert d > k
    assert no_common_subsequence == 25**4 + 4 * 25**3
    print("四字母续串不含保序子序列 ab", no_common_subsequence)
    assert conditions["所有最优路只删"] == 16874
    assert conditions["所有最优路只插"] == 26 * 24
    assert conditions["有纯插入路但存在并列"] == 1852
    for label, value in sorted(conditions.items()):
        print(label, value)
    return counts


def suffix_counts():
    counts = exhaustive()
    assert counts == compressed() and sum(counts.values()) == 26**4
    print("距离 d、插入数最大值、标准串数")
    for k, n in sorted(counts.items()):
        print(*k, n)
    excluded = sum(n for (d, k), n in counts.items() if d > k)
    assert excluded == 453824
    print("任何最优路都达不到 [0086] 的等式", excluded)
    assert excluded + counts[0, 0] == 26**4 - 624 - 1852 == 454500
    print("计入先命中 [0085] 的零距离", excluded + counts[0, 0])
    print("若沿边界补齐操作，插入数至少 4，距离至多 2，全部排除")
    m = 100
    assert comb(2 * m, m) * 10**81 < 26**m
    print(
        "固定 100 个前缀字母，全部 200 字母续串中可满足少输出条件的比例至多",
        comb(2 * m, m) / 26**m,
    )


def feedback():
    for zero in (True, False):
        print("置零边界" if zero else "累加边界")
        # [0081]、[0087]。共同前缀后的字符集合不交，能匹配的最多就是整个前缀。
        b = "a" * 99 + "y"
        for k in (1, 60, 98):
            a = "a" * 99 + "x" * k
            d, paths = distance(a, b, zero)
            assert d == k and all(sub > 0 for _, _, sub in paths)
            print("学生与标准长度", len(a), len(b), "匹配 99，R =", d / len(b))
        # [0103]–[0104]。保留原字符串，十个输入均无十倍或十分之一关系。
        for digit in range(10):
            a = f"1.{digit}"
            b = "1.26"
            d, counts = distance(a, b, zero)
            n = min(len(a) - d, len(b) - d)
            assert d in (1, 2) and n in (1, 2) and a[:n] == b[:n]
            assert (d == 1) == (digit in (2, 6))
            assert counts == {(0, 1, d - 1)}
            if digit in (3, 9):
                assert a[: len(b) - d] == b[: len(b) - d] == "1."
            print(a, b, "距离", d, "所比较前缀", a[:n], b[:n], "删插换", sorted(counts))
    values = [
        Decimal("1.26").quantize(Decimal("0.1"), rounding=mode)
        for mode in (ROUND_DOWN, ROUND_HALF_UP, ROUND_UP)
    ]
    print("取至十分位，截断、四舍五入、向上取整", *values)
    assert Decimal("1.3") in values and Decimal("1.9") not in values


if __name__ == "__main__":
    missing_suffix()
    suffix_counts()
    feedback()
