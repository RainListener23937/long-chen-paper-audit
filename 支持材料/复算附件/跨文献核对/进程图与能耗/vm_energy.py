"""复核文献 [7] 图 4 第二组、阈值口径及六机反例。用法见说明。"""

import argparse
import io
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from PIL import Image
from pypdf import PdfReader


def paper(path):
    if path.is_file():
        return path
    for folder in (path, path / '论文与专利'):
        hits = list(folder.glob("文献7_*.pdf"))
        if len(hits) == 1:
            return hits[0]
    raise FileNotFoundError("请传入文献 7 的 PDF 或其所在论文目录。")


def read_rows(im, threshold):
    # 图 4 内部从 0 计数，避开边框、斜线起点和图例。
    a = im.load()
    ticks = tuple(y for y in range(28, 259) if max(a[50, y], a[51, y]) < threshold)
    tops = []
    for start in (141, 172):
        heights = [
            next(y for y in range(20, 256) if a[x, y] < threshold)
            for x in range(start, start + 24)
        ]
        assert min(heights) == max(heights)
        tops.append(heights[0])
    return ticks, tuple(tops)


def fig4(file):
    r = PdfReader(file)
    image = r.pages[4]["/Resources"]["/XObject"]["/Im1"].get_object()
    assert str(image["/Filter"]) == "/DCTDecode"
    im = Image.open(io.BytesIO(image.get_data())).convert("L")
    assert im.size == (397, 302)
    found = {read_rows(im, t) for t in range(64, 225)}
    assert len(found) == 1
    ticks, tops = found.pop()
    assert ticks == (32, 77, 121, 166, 210, 255) and tops == (64, 75)
    print("图 4 主刻度行", ticks, "第二组两柱顶", tops)
    span = ticks[-1] - ticks[0]
    gap = tops[1] - tops[0]
    for u in (0, 1, 2):
        low = Fraction(250*(gap - 2*u), span + 2*u)
        high = Fraction(250*(gap + 2*u), span - 2*u)
        print(f"每个端点 ±{u} 像素，能耗差 {float(low):.6f} 至 {float(high):.6f} kJ")
    assert low == Fraction(1750, 227) and low > Fraction(770, 100)


def order_example():
    # 两类指令计数，能耗单价分别为 2 和 1，通信量为 0。
    hosts = [[(40, 0)], [(0, 55), (0, 15)]]
    loads = [sum(a+b for a, b in host) for host in hosts]
    estimates = [sum(2*a+b for a, b in host) for host in hosts]
    assert estimates == [80, 70] and loads[0] < 60 < loads[1]
    print("预测能耗", estimates, "指令总数", loads)
    amount = sum(hosts[1][-1])
    moved = [loads[0]+amount, loads[1]-amount]
    assert moved == [55, 55]
    print("移动 15 后指令总数", moved)


def minimum_peak(jobs, machines):
    # 依次放入各虚拟机。机器等价，仅保留排序后的负载向量，去掉置换重复。
    states = {(0,)*machines}
    for item in jobs:
        new = set()
        for s in states:
            for i in range(machines):
                q = list(s)
                q[i] += item
                new.add(tuple(sorted(q)))
        states = new
    return min(s[-1] for s in states)


def six_example():
    hosts = [(12, 10)] + [(8, 7)]*5
    jobs = [v for row in hosts for v in row]
    start = list(map(sum, hosts))
    assert sum(start) == 97 and max(start) == 22
    print("初始", start, "合计", sum(start))
    # 允许任意来源，不检查源机、服务协议等其他条件。列出全部非空子集及不同目的机。
    after = [
        start[j] + sum(part)
        for i, row in enumerate(hosts) for j in range(6) if i != j
        for k in range(1, len(row)+1) for part in combinations(row, k)
    ]
    assert len(after) == 90 and min(after) == 22
    print("放宽来源后", len(after), "种搬法，目的机最低负载", min(after))
    swapped = [(8, 10), (12, 7)] + hosts[2:]
    assert sorted(v for row in swapped for v in row) == sorted(jobs)
    result = list(map(sum, swapped))
    best = minimum_peak(jobs, len(hosts))
    print("交换后", result, "全部分配的最小峰值", best)
    assert max(result) == best == 19 < 20 < min(after)


def number_and_peak():
    # 同一组虚拟机，公式如照前文机器数求和，前六个编号的和不具置换不变性。
    items = [1]*6 + [100]
    first = sum(items[:6])
    items[0], items[-1] = items[-1], items[0]
    assert (first, sum(items[:6]), sum(items)) == (6, 105, 106)
    print("改编号前、改编号后、全量", first, sum(items[:6]), sum(items))
    for a in (15, 108, 1080, 10800):
        T = a+13
        old = [(a,)*6] + [(2,)*7]*5
        new = [(a,)+(2,)*5] + [(a,)+(2,)*6]*5
        assert sorted(sum(old, ())) == sorted(sum(new, ()))
        assert min(sum(host)+a for host in old[1:]) > T
        assert 6*a > T > 14 and max(map(sum, new)) == a+12 < T
        assert 2*a > a+12 and 35 > 6*5
        print("大项", a, "阈值", T, "原峰值", 6*a, "最优", a+12,
              "比值", Fraction(6*a, a+12))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="文献 7 的 PDF、论文目录或项目根目录")
    fig4(paper(parser.parse_args().path))
    order_example()
    six_example()
    number_and_peak()
