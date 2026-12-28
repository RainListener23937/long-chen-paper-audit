"""生成所有核查结论对应的原始文献裁切/标定证据图（非海报，仅用于离线视觉复核）。

用法（从仓库根目录执行）：
    python -B 支持材料/TODO专项深入核查_GeminiNeon/程序/make_evidence_crops.py .
"""
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
from pypdf import PdfReader
import pymupdf as fitz


def resolve_repo() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1]).resolve()
    return Path(__file__).resolve().parents[3]


def add_header(img: Image.Image, title: str, pad_h: int = 32) -> Image.Image:
    out = Image.new('RGB', (img.width, img.height + pad_h), (245, 247, 250))
    out.paste(img, (0, pad_h))
    draw = ImageDraw.Draw(out)
    draw.rectangle([(0, 0), (img.width - 1, pad_h - 1)], fill=(232, 238, 246), outline=(170, 182, 198))
    draw.text((10, 9), title, fill=(20, 25, 35))
    draw.rectangle([(0, pad_h), (img.width - 1, img.height + pad_h - 1)], outline=(170, 182, 198))
    return out


def stack_vertical(imgs, gap=14, bg=(255, 255, 255)) -> Image.Image:
    w = max(im.width for im in imgs)
    h = sum(im.height for im in imgs) + gap * (len(imgs) - 1) + 24
    canvas = Image.new('RGB', (w + 24, h), bg)
    y = 12
    for im in imgs:
        canvas.paste(im, (12, y))
        y += im.height + gap
    return canvas


def stack_horizontal(imgs, gap=14, bg=(255, 255, 255)) -> Image.Image:
    w = sum(im.width for im in imgs) + gap * (len(imgs) - 1) + 24
    h = max(im.height for im in imgs) + 24
    canvas = Image.new('RGB', (w, h), bg)
    x = 12
    for im in imgs:
        canvas.paste(im, (x, 12))
        x += im.width + gap
    return canvas


def render_crop(doc, page_idx: int, rect_frac, dpi: int = 165) -> Image.Image:
    page = doc[page_idx]
    r = page.rect
    clip = fitz.Rect(
        r.x0 + rect_frac[0] * r.width,
        r.y0 + rect_frac[1] * r.height,
        r.x0 + rect_frac[2] * r.width,
        r.y0 + rect_frac[3] * r.height,
    )
    pix = page.get_pixmap(dpi=dpi, clip=clip)
    return Image.frombytes('RGB', [pix.width, pix.height], pix.samples)


def make_fig_a(repo: Path, out_dir: Path):
    """[6] Fig. 5 原嵌图三个关键核查窗口的高倍裁切（带宽裕右侧留白防止标注重叠/裁切）。"""
    sys.argv = [sys.argv[0], str(repo)]
    sys.path.insert(0, str(repo / '支持材料/复算附件/时延生成'))
    sys.path.insert(0, str(repo / '支持材料/复算附件/时延生成/流量反查/程序'))
    import daymatch
    H = daymatch.H

    pdf6 = PdfReader(repo / '论文与专利/文献6_Wu_Li等_2016_RISTI_DHCP泛洪攻击小波检测.pdf')
    fig5 = list(pdf6.pages[10].images)[0].image.convert('RGB')

    def crop_and_mark(x0, y0, x1, y1, scale, pts, title, extra_right=175):
        sub = fig5.crop((x0, y0, x1, y1)).resize(((x1 - x0) * scale, (y1 - y0) * scale), Image.NEAREST)
        panel = Image.new('RGB', (sub.width + extra_right, sub.height), (255, 255, 255))
        panel.paste(sub, (0, 0))
        dr = ImageDraw.Draw(panel)
        dr.rectangle([(0, 0), (sub.width - 1, sub.height - 1)], outline=(200, 200, 200))
        for t, hval, col_rgb, label, dy_lbl in pts:
            u = (81 + 91 * t / 32 - x0) * scale
            v = (14.2 + 1844 * (1 - hval) - y0) * scale
            r = 5
            dr.ellipse([(u - r, v - r), (u + r, v + r)], outline=col_rgb, width=2)
            tx = sub.width + 8
            ty = max(6, min(sub.height - 18, int(v) + dy_lbl))
            dr.line([(u + r, v), (tx - 3, ty + 6)], fill=col_rgb, width=1)
            dr.text((tx, ty), label, fill=col_rgb)
        return add_header(panel, title)

    p1 = crop_and_mark(
        345, 238, 435, 562, 2,
        [
            (104, H[3996] + 0.13, (175, 0, 140), 'R104 z=3997 (y=296.93 cliff)', 4),
            (120, H[4360] + 0.13, (0, 120, 190), 'R120 z=4361 (c=172, ok)', -16),
            (120, H[4360], (0, 120, 190), 'B120 z=4361 (c=142, ok)', -12),
            (104, H[3996], (0, 130, 0), 'B104 z=3997 (c=141, ok)', 6),
        ],
        'A2: [6] Fig.5 t=97..120 (z=3997@t104 & z=4361@t120)',
        extra_right=195,
    )
    p2 = crop_and_mark(
        662, 224, 724, 514, 2,
        [
            (210, H[2957] + 0.13, (0, 135, 0), 'R210=2958 (c=160, hit)', -18),
            (210, H[2629] + 0.13, (210, 95, 0), 'old 2630 (c=90, misses R210)', 10),
            (218, H[2958], (175, 0, 140), 'B218=2959 (high, c0=206)', -18),
            (217, H[2992], (0, 135, 0), 'B217=2993 (low, c0=231)', 10),
        ],
        'A3: [6] Fig.5 t=208..221 (R210=2958; 217/218 swap)',
        extra_right=195,
    )
    p3 = crop_and_mark(
        855, 88, 910, 412, 2,
        [
            (284, H[4892] + 0.10, (0, 110, 195), 'R284 peak z=4893 (0.8466+0.1)', -16),
            (282, 0.8448 + 0.10, (175, 0, 140), 'R282 gap [0.8440, 0.8456]', 10),
            (286, H[4892], (0, 110, 195), 'B286 peak z=4893 (0.8466)', -16),
            (287, 0.8448, (0, 135, 0), 'B287 gap [0.8440, 0.8456]', 10),
        ],
        'A1: [6] Fig.5 t=276..288 (peak z=4893 & 12th-value gap)',
        extra_right=200,
    )
    canvas = stack_horizontal([p1, p2, p3], gap=14)
    out = out_dir / 'a_fig5_key_windows.png'
    canvas.save(out)
    print(f'Saved {out.name}: {canvas.size}')


def make_fig_b(repo: Path, out_dir: Path):
    """[4] Fig. 2 原嵌图（777x609）全 16 档二维模板标定核对图。"""
    pdf4 = PdfReader(repo / '论文与专利/文献4_Wu_Li等_2015_AppliedSciences_OPC_UA_Whirlpool哈希.pdf')
    im = list(pdf4.pages[4].images)[0].image.convert('RGB')
    arr = np.asarray(im, dtype=np.float64)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import b_paper4_fig2_vs_table1 as mod_b

    R, G, B = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    red_ch = np.clip(R - G, 0, 255)
    blue_ch = np.clip(B - G, 0, 255)
    top_row, bot_row, left_col, right_col = 14, 551, 53, 736
    x_cols = left_col + np.arange(16) * (right_col - left_col) / 15.0

    ann = im.copy()
    dr = ImageDraw.Draw(ann)
    for k in range(16):
        xc = float(x_cols[k])
        c0, c1 = max(0, int(round(xc)) - 5), min(arr.shape[1] - 1, int(round(xc)) + 5)
        r_lo = top_row + (75 if k <= 3 else -2)
        y0_w = float(r_lo + np.argmax(red_ch[r_lo:bot_row + 5, c0:c1 + 1].sum(axis=1)))
        y0_s = float(r_lo + np.argmax(blue_ch[r_lo:bot_row + 5, c0:c1 + 1].sum(axis=1)))
        yw, _ = mod_b.measure_marker_2d(red_ch, xc, y0_w, kind='x')
        ys, _ = mod_b.measure_marker_2d(blue_ch, xc, y0_s, kind='o')
        dr.rectangle([(xc - 5, yw - 5), (xc + 5, yw + 5)], outline=(0, 160, 0), width=1)
        dr.ellipse([(xc - 6, ys - 6), (xc + 6, ys + 6)], outline=(200, 0, 200), width=1)

    z_lo = ann.crop((492, 425, 665, 578)).resize((346, 306), Image.NEAREST)
    z_hi = ann.crop((675, 70, 760, 360)).resize((170, 580), Image.NEAREST)
    p_main = add_header(ann, 'B: [4] Fig.2 Im42 (777x609) 16-point 2D-template fit (green sq=Whirlpool, magenta circ=SHA-1)')
    p_lo = add_header(z_lo, 'Zoom 2x: 1024 / 2048 / 4096 / 8192 B')
    p_hi = add_header(z_hi, 'Zoom 2x: 16384 & 32768 B')
    bottom = stack_horizontal([p_lo, p_hi], gap=14)
    canvas = stack_vertical([p_main, bottom], gap=14)
    out = out_dir / 'b_paper4_fig2_calibration.png'
    canvas.save(out)
    print(f'Saved {out.name}: {canvas.size}')


def make_fig_c1(repo: Path, out_dir: Path):
    """[1] 博士论文扫描原页裁切：重复条目 [2]=[6]、[49]=[55] 同页异述及拼合条目 [63]、[79]。"""
    doc1 = fitz.open(repo / '论文与专利/文献1_陈龙_2017_博士学位论文_面向服务质量的负载均衡问题研究.pdf')
    c_p81 = add_header(render_crop(doc1, 94, (0.10, 0.25, 0.90, 0.50)), '[1] p.81 (PDF p.95): [2] and [6] verbatim duplicate (Xu & Lau, MA , 1997)')
    c_p5 = add_header(render_crop(doc1, 18, (0.10, 0.57, 0.90, 0.92)), '[1] p.5 (PDF p.19): [49] and [55] (both He & Sun 2003) cited 6 lines apart')
    c_p84 = add_header(render_crop(doc1, 97, (0.10, 0.59, 0.90, 0.72)), '[1] p.84 (PDF p.98): [49] He & Sun 2003 (JCST 18(4):442-451)')
    c_p85 = add_header(render_crop(doc1, 98, (0.10, 0.11, 0.90, 0.72)), '[1] p.85 (PDF p.99): [55] duplicate He & Sun; [62] 2007/30(7); [63] Reed graft; [64] 21(32)')
    c_p86 = add_header(render_crop(doc1, 99, (0.10, 0.34, 0.90, 0.68)), '[1] p.86 (PDF p.100): [76] Architcctures OCR & [79] Wei 2010 grafted with 22(14):1972-1989')
    canvas = stack_vertical([c_p81, c_p5, c_p84, c_p85, c_p86], gap=12)
    out = out_dir / 'c1_thesis_duplicates_and_grafts.png'
    canvas.save(out)
    print(f'Saved {out.name}: {canvas.size}')


def make_fig_d(repo: Path, out_dir: Path):
    """阶段 4 文献 [5]、[6]、[8] 核心原始页面裁切。"""
    doc5 = fitz.open(repo / '论文与专利/文献5_Wu_Chen_2015_IJCCC_可信云虚拟存储.pdf')
    doc6 = fitz.open(repo / '论文与专利/文献6_Wu_Li等_2016_RISTI_DHCP泛洪攻击小波检测.pdf')
    doc8 = fitz.open(repo / '论文与专利/文献8_基于对象Petri网的工控系统网络攻击描述.pdf')

    p5_eq = add_header(render_crop(doc5, 7, (0.08, 0.08, 0.92, 0.45)), '[5] p.586: Sec.3.3 Eqs.(1)-(2) asymmetric BDEK ("sign with Kpub" / decrypt with Kpri)')
    p5_env = add_header(render_crop(doc5, 10, (0.08, 0.19, 0.92, 0.35)), '[5] p.589: Sec.4.2 experiment lists only symmetric AES (OpenSSL 0.9.8), no asymmetric cipher')
    p6_fig4 = add_header(render_crop(doc6, 8, (0.12, 0.27, 0.88, 0.63)), '[6] p.302: Fig.4 sets att=0 and terminates all branches at End (att=0?->No dead code)')
    p8_left = add_header(render_crop(doc8, 2, (0.05, 0.56, 0.50, 0.69)), '[8] p.218 left (Sec.3.2): top-level object has T_IF = emptyset')
    p8_right = add_header(render_crop(doc8, 2, (0.50, 0.24, 0.95, 0.38)), '[8] p.218 right (Sec.3.2.4): top-level F <= (P x T_IF) U (T_IF x P)')
    p8_pair = stack_horizontal([p8_left, p8_right], gap=12)
    p8_xml = add_header(render_crop(doc8, 9, (0.05, 0.06, 0.52, 0.61)), '[8] p.225: Fig.13 H1 XML Consequence=NOR/NOR/ACC vs Fig.7 P11/P12/S1; Fig.15 omits SHD')
    canvas = stack_vertical([p5_eq, p5_env, p6_fig4, p8_pair, p8_xml], gap=12)
    out = out_dir / 'd_paper5_6_8_key_defects.png'
    canvas.save(out)
    print(f'Saved {out.name}: {canvas.size}')


def main():
    repo = resolve_repo()
    out_dir = repo / '支持材料/TODO专项深入核查_GeminiNeon/证据图'
    out_dir.mkdir(parents=True, exist_ok=True)
    make_fig_a(repo, out_dir)
    make_fig_b(repo, out_dir)
    make_fig_c1(repo, out_dir)
    make_fig_d(repo, out_dir)


if __name__ == '__main__':
    main()
