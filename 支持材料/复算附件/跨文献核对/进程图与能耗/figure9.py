"""文献 [9] 图 2、图 3 与 2008 年 IBM 文章图 1。直接比较两个 PDF 的内嵌图。
逐字节核对图面不依赖 OCR。--figures 只输出文献 [9] 的局部图。
"""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from pypdf import PdfReader


def get_images(file, page_no, double_check):
    page = PdfReader(file).pages[page_no - 1]
    images = {}
    objects = page["/Resources"]["/XObject"]
    draws = [a[0] for a, op in page.get_contents().operations if op == b"Do"]
    for name in draws:
        obj = objects[name]
        if obj.get("/Subtype") != "/Image":
            continue
        w, h = obj["/Width"], obj["/Height"]
        if (w, h) not in {(572, 335), (605, 372), (623, 392), (244, 140)}:
            continue
        assert obj["/BitsPerComponent"] == 8 and "/Decode" not in obj
        space = obj["/ColorSpace"]
        raw = np.frombuffer(obj.get_data(), dtype=np.uint8)
        if space == "/DeviceRGB":
            rgb = raw.reshape(h, w, 3)
        else:
            assert space[0] == "/Indexed"
            size = int(space[2]) + 1
            table = space[3].get_object().get_data()
            # 本页调色板可能以换行结尾，只取声明的 RGB 三元组。
            palette = np.frombuffer(table[:3*size], dtype=np.uint8).reshape(size, 3)
            rgb = palette[raw.reshape(h, w)]
        assert w not in images
        images[w] = rgb
    if double_check:
        import pypdfium2 as pdf
        doc = pdf.PdfDocument(str(file))
        pg = doc[page_no - 1]
        seen = set()
        for obj in pg.get_objects(filter=[pdf.raw.FPDF_PAGEOBJ_IMAGE]):
            w, h = obj.get_px_size()
            if w in images:
                bitmap = obj.get_bitmap()
                other = np.asarray(bitmap.to_pil().convert("RGB"))
                assert np.array_equal(images[w], other)
                seen.add(w)
        assert seen == set(images)
        doc.close()
    return images


def align(template, canvas):
    """在所有放得下整图的整数位移中，按模板非白像素的 RGB 完全相同数排序。"""
    h, w = template.shape[:2]
    H, W = canvas.shape[:2]
    def rgb24(a):
        return a.astype(np.int32) @ np.array([65536, 256, 1], np.int32)
    t, a = map(rgb24, (template, canvas))
    u, v = np.where(t != 0xffffff)
    ref = t[u, v]
    scores = sorted(
        ((int(np.count_nonzero(a[u+j, v+i] == ref)), i, j)
         for j in range(H-h+1) for i in range(W-w+1)), reverse=True)
    matched, i, j = scores[0]
    assert matched > scores[1][0]
    seg = canvas[j:j+h, i:i+w]
    diff = np.any(template != seg, axis=2)
    print(f"位移数 {len(scores)}，唯一最佳 (x,y)=({i},{j})，非白精确相同 {matched}/{len(u)}，次高 {scores[1][0]}")
    print(f"整窗相同 {diff.size-diff.sum()}/{diff.size}，差异 {diff.sum()}，RGB SHA-256 {sha256(seg.tobytes()).hexdigest()}")
    return seg, diff, (i, j)


def main(article, ibm, check, figures, web_image, html):
    source = get_images(ibm, 2, check)[572]
    journal = get_images(article, 3, check)
    print("IBM PDF SHA-256", sha256(ibm.read_bytes()).hexdigest())
    print("IBM 图 1 的 RGB SHA-256", sha256(source.tobytes()).hexdigest())
    if web_image:
        from PIL import Image
        im = Image.open(web_image)
        assert im.format == "GIF" and im.size == (572, 335) and im.n_frames == 1
        raw = im.convert("RGB").tobytes()
        assert raw == source.tobytes()
        print("2009 存档 GIF SHA-256", sha256(web_image.read_bytes()).hexdigest())
        print("与文章图 1 的 RGB 字节差异 0")
    if html:
        from html.parser import HTMLParser
        class Tags(HTMLParser):
            def __init__(self):
                super().__init__()
                self.pictures = []
                self.text = []
            def handle_starttag(self, tag, attrs):
                if tag == "img" and dict(attrs).get("src") == "figure1.gif":
                    self.pictures.append(dict(attrs))
            def handle_data(self, data):
                self.text.append(data)
        parsed = Tags()
        parsed.feed(html.read_text(encoding="utf-8", errors="replace"))
        pic, = parsed.pictures
        text = " ".join(" ".join(parsed.text).split())
        assert pic["width"] == "572" and pic["height"] == "335"
        assert "Avinesh Kumar" in text and "30 Sep 2008" in text
        print("2008 网页存档", pic["src"], pic["width"], pic["height"], pic["alt"])
        print("HTML SHA-256", sha256(html.read_bytes()).hexdigest())
    print("图 2")
    first, mask, pos = align(source, journal[605])
    assert pos == (17, 21) and not mask.any()
    print("图 3 底图")
    second, mask, pos = align(source, journal[623])
    assert pos == (23, 32) and mask.sum() == 1126
    y, x = np.where(mask)
    rect = int(x.min()), int(y.min()), int(x.max()), int(y.max())
    assert rect == (172, 50, 336, 97)
    left, top, right, bottom = rect
    rebuilt = first.copy()
    rebuilt[top:bottom+1, left:right+1] = 255
    assert np.array_equal(second, rebuilt)
    print("差异外接框 (左,上,右,下)", rect, "含端点。整框置白后底图差异为 0。")
    print("保留的非白像素", int(np.any(second != 255, axis=2).sum()))
    print("图 3 另有彩色图层", journal[244].shape[1], "×", journal[244].shape[0])
    if figures:
        from PIL import Image
        import pypdfium2 as pdf
        figures.mkdir(parents=True, exist_ok=True)
        for a, name in [(first, "调度原弧"), (second, "调度底图")]:
            Image.fromarray(a[28:118, 133:378]).save(figures / (name + ".png"))
        doc = pdf.PdfDocument(str(article))
        pg = doc[2]
        # 同一局部在排印页的位置。只在展示新增模块时渲染页面。
        x0, y0, x1, y1 = next(o.get_bounds() for o in pg.get_objects(
            filter=[pdf.raw.FPDF_PAGEOBJ_IMAGE]) if o.get_px_size() == (623, 392))
        rect = (x0 + (x1-x0)*(23+133)/623, y1 - (y1-y0)*(32+118)/392,
                pg.get_width()-x0-(x1-x0)*(23+378)/623, pg.get_height()-y1-7)
        bitmap = pg.render(scale=7, crop=rect)
        bitmap.to_pil().save(figures / "调度叠层.png")
        doc.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("article", type=Path, help="文献 9 PDF 或所在的论文目录")
    p.add_argument("ibm", type=Path, help="Kumar 2008 年 IBM 文章 PDF")
    p.add_argument("--figures", type=Path, help="将文献 9 的三个局部导出至独立目录")
    p.add_argument("--check", action="store_true", help="再用 PDFium 独立解码并逐字节比较")
    p.add_argument("--gif", type=Path, help="2009 年 2 月 18 日网页原图存档")
    p.add_argument("--html", type=Path, help="2008 年 10 月 5 日 HTML 原始存档")
    args = p.parse_args()
    file = args.article
    if file.is_dir():
        file, = file.glob("文献9_*.pdf")
    main(file, args.ibm, args.check, args.figures, args.gif, args.html)
