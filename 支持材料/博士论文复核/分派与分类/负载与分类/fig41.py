"""读入博士论文扫描件，核对图 4-1 的邻居人数、类别和横纵坐标扰动。"""

from argparse import ArgumentParser
from io import BytesIO
from itertools import product
from math import dist, sqrt
from pathlib import Path
from PIL import Image
from pypdf import PdfReader


def paper(p):
    if p.is_file():
        return p
    for folder in (p, p / '论文与专利'):
        matches = list(folder.glob("文献1_*.pdf"))
        if len(matches) == 1:
            return matches[0]
    raise FileNotFoundError("请传入文献 1 的 PDF 或论文目录。")


def original(path):
    page = PdfReader(path).pages[51]
    objects = list(page['/Resources']['/XObject'].get_object().values())
    assert len(objects) == 1
    raw = objects[0].get_object()
    assert str(raw['/Filter']) == '/DCTDecode'
    im = Image.open(BytesIO(raw.get_data())).convert('RGB')
    assert im.size == (1440, 2036)
    return im


# 人工看原图识别形状。坐标仅用来匹配蓝色连通块，所有距离均从连通块中心重新计算。
CIRCLES = [(535, 1230), (552, 1352), (602, 1317), (622, 1230), (638, 1352),
           (665, 1298), (673, 1387), (709, 1299), (744, 1317), (507, 1442),
           (666, 1459), (697, 1194)]
TRIANGLES = [(448, 1294), (562, 1165), (582, 1294), (586, 1343), (602, 1432),
             (618, 1358), (646, 1284), (662, 1333), (717, 1354)]
ANCHORS = {**dict.fromkeys(CIRCLES, "圆"), **dict.fromkeys(TRIANGLES, "三角")}
QUERY = (622, 1308)
RINGS = [(1306.5, 29.5), (1313.5, 56.5), (1316.5, 91.5)]


def center(im):
    gray = im.convert("L").load()
    x = min(range(619, 626), key=lambda u: sum(gray[u, y] for y in range(1302, 1315)))
    y = min(range(1305, 1312), key=lambda v: sum(gray[u, v] for u in range(612, 632)))
    assert (x, y) == QUERY
    # 横坐标 623 上的近竖直直径。外圈顶端与上方圆点交叠，选择最外侧墨线。
    ink = [v for v in range(1215, 1416) if gray[623, v] < 140]
    edges = [(min(v for v in ink if abs(v-(h-r)) <= 2),
              max(v for v in ink if abs(v-(h+r)) <= 2)) for h, r in RINGS]
    assert edges == [(1277, 1336), (1257, 1370), (1225, 1408)]
    print("十字交点", QUERY, "三个圆的纵向端点估读", edges)


def regions(pixels, th):
    mask = {(x, y) for x, y, diff in pixels if diff > th}
    found = {}
    while mask:
        queue = [mask.pop()]
        points = []
        while queue:
            u, v = queue.pop()
            points.append((u, v))
            for pt in product(range(u-1,u+2), range(v-1,v+2)):
                if pt in mask:
                    mask.remove(pt)
                    queue.append(pt)
        n = len(points)
        if n < 8:
            continue
        x, y = (sum(v)/n for v in zip(*points))
        key = min(ANCHORS, key=lambda z: dist((x, y), z))
        assert dist((x, y), key) < 2 and key not in found
        found[key] = (x, y)
    assert set(found) == set(ANCHORS)
    return found


def votes(keys):
    c = sum(ANCHORS[k] == "圆" for k in keys)
    return c, len(keys)-c


def margin(near, far, eps):
    # 对给定的两个样本，距离平方之差对测试点是仿射的。测试点取坐标框端点即可。
    # 固定端点后，各样本每个坐标均可独立向有利于次序翻转的方向变化。
    return sum(min(max(0, abs(b-u)-eps)**2 - (abs(a-u)+eps)**2
                   for u in (t-eps, t+eps)) for a, b, t in zip(near, far, QUERY))


def verify(im):
    center(im)
    a = im.load()
    colors = [(x, y, a[x, y][2] - a[x, y][0]) for x in range(427, 772)
              for y in range(1130, 1470) if a[x, y][2] - a[x, y][0] > 40]
    gaps = {8: [], 12: []}
    radii = []
    for th in range(40, 76):
        pts = regions(colors, th)
        ordered = sorted(pts, key=lambda k: dist(pts[k], QUERY))
        radii.append([dist(pts[k], QUERY) for k in ordered])
        rings = [[k for k, p in pts.items() if dist(p, (622, h)) < r] for h, r in RINGS]
        assert [votes(s) for s in rings] == [(1, 0), (3, 5), (7, 5)]
        assert [votes(ordered[:k]) for k in (1, 8, 10, 12)] == [(1,0),(3,5),(5,5),(7,5)]
        for cut in gaps:
            gaps[cut].append(min(margin(pts[u], pts[v], 3)
                                 for u in ordered[:cut] for v in ordered[cut:]))
        if th == 50:
            print("蓝减红 > 50 的连通块中心，按距离排序")
            for i, k in enumerate(ordered, 1):
                x, y = pts[k]
                print(f"{i:2d} {ANCHORS[k]}  x={x:6.2f}  y={y:7.2f}  距离={dist(QUERY,(x,y)):6.2f}")
    print("逐一核对 36 个色差阈值，三个圈的圆、三角标记数均为 (1,0)、(3,5)、(7,5)")
    for i in (8,9,10,12,13):
        ds = [items[i-1] for items in radii]
        print(f"第 {i} 近标记距离 {min(ds):.4f} 至 {max(ds):.4f}")
    for i in gaps:
        assert min(gaps[i]) > 0
        print(f"每坐标 ±3 像素，前 {i} 点与余下各点的最小距离平方差 {min(gaps[i]):.3f}")
    assert max(r[7] for r in radii) + 12*sqrt(2) < min(r[8] for r in radii)
    assert max(r[9] for r in radii) + 12*sqrt(2) < min(r[12] for r in radii)
    print("前 8 有 3 圆、5 三角，第 9 至 12 均为圆，故取最近 10 点时各 5 票。")


def paper_tissue():
    cases = [
        ("四行例题", [(7,7),(7,4),(3,4),(1,4)], "坏坏好好"),
        ("表 4-1", [(15,13),(12,8),(5,7),(7,5),(9,12),(4,5),(1,3)], "坏坏好好坏好好"),
        ("表 4-2", [(15,13),(12,8),(5,7),(7,5),(9,12),(4,5),(1,2)], "坏坏好好坏好好"),
    ]
    for name, points, labels in cases:
        values = [(x-3)**2 + (y-7)**2 for x,y in points]
        idx = sorted(range(len(points)), key=values.__getitem__)
        print(name, "平方距离", values, "最近三项", ''.join(labels[i] for i in idx[:3]))
        if name != "四行例题":
            assert all(labels[i] == '好' for i in idx if values[i] <= values[idx[2]])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--crop", type=Path, help="可选。将图 4-1 原图区域无缩放写到 PNG。")
    args = parser.parse_args()
    scan = original(paper(args.path))
    if args.crop:
        scan.crop((407,1124,1042,1484)).save(args.crop, format="PNG")
    verify(scan)
    paper_tissue()
