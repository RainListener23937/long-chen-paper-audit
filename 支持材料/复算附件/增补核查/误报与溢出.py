"""在项目根目录运行。取 CMNT 第 361 页图 3 原嵌图，按图框和论文的两种公式核对。"""

from fractions import Fraction as F
from hashlib import sha256
from math import comb, exp, factorial, log
from pathlib import Path

from pypdf import PdfReader


def chart():
    (path,) = Path("论文与专利").glob("增补_*_CMNT_*.pdf")
    assert (
        sha256(path.read_bytes()).hexdigest()
        == "77ff2e3f47022fc76127ea7d02aa0cf04228b072f9fe8d96b52e54d188eb796e"
    )
    (item,) = PdfReader(path).pages[3].images
    image = item.image.convert("RGB")
    assert image.size == (806, 553)
    pixels = image.load()

    # 图框的四边均有连续的灰线，坐标从左上角的 (0,0) 算起。
    for x in (105, 729):
        assert sum(sum(pixels[x, y]) < 3 * 235 for y in range(18, 512)) >= 490
    for y in (19, 510):
        assert sum(sum(pixels[x, y]) < 3 * 235 for x in range(104, 730)) >= 620

    print("r   图示上界  独立模型最大值  公式位置(x,y)  3×3内最大红绿差")
    for r in range(5, 16):
        upper = F(24, 2**r)
        p24 = 1 - (1 - F(1, 2**r)) ** 24
        x = 104.5 + (4 * (r + 2) / 3 - 8) * (729 - 104.5) / 16
        y = 510.5 - 492 * float(upper) / 0.8
        red = max(
            pixels[i, j][0] - pixels[i, j][1]
            for i in range(round(x) - 1, round(x) + 2)
            for j in range(round(y) - 1, round(y) + 2)
        )
        assert red >= 12 and p24 < upper
        print(f"{r:2}  {float(upper):.7f}  {float(p24):.7f}   {x:6.2f},{y:6.2f}   {red}")
        if r == 5:
            assert (upper - p24) * 615 > 133
        # 蓝线沿用第 361 页连续最优 k 的近似。相对排序的分界仍在 r=7。
        blue = 2 ** (-(r + 2) * log(2) / 3)
        assert (1 - exp(-float(upper)) > blue) if r < 7 else (upper < blue)
        if r in (9, 10, 15):
            print("蓝线减红线", blue - float(upper))
    print(
        "第 362 页 c=9，连续最优近似和 k=6 独立模型极限",
        2 ** (-9 * log(2)),
        (1 - exp(-6 / 9)) ** 6,
    )


def capacity():
    # 图 3 首个红线较低的点。规模为反例自行选取，不是文献的试验记录。
    m = 24 * 2**16
    r = 7
    size = (m // 24) * 2**r
    assert 4 * (m // 24) * 8 * (r + 2) == 4 * 3 * m == 18_874_368
    # 一个指定位置恰收 5 项的概率乘以位置数，用 Bernoulli 不等式向下取界。
    lower = F(comb(m, 5), size**4) * (1 - F(m - 5, size))
    assert lower > 13
    ordinary = F(3 * m, factorial(16)) * F(2, 3) ** 16
    assert ordinary < F(35, 10**11)
    print(f"m={m} S={size}  S·Pr(恰五项) ≥ {float(lower):.8f}")
    print("d-Left 至少一组需要第五次计数的概率下界", 1 - exp(-13))
    print("普通计数布隆过滤器任意计数器溢出的概率上界", float(ordinary))

    m = 49152
    for r in (5, 6, 7):
        size = (m // 24) * 2**r
        lower = F(comb(m, 5), size**4) * (1 - F(m - 5, size))
        print("m=", m, "r=", r, "至少一个编号收到五项或更多的概率下界", 1 - exp(-float(lower)))


if __name__ == "__main__":
    chart()
    capacity()
