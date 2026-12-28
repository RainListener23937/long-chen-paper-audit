"""第二对图 6(c) none 与图 6(d) basic256 的独立逐格验证。
复核不需要求解器。整数序列为按图构造的见证，不是实验数据。
"""

from grid import *
from scipy.special import ndtr
from types import SimpleNamespace
import re

CFILE = CERT.parent / "第二对构造_非实测.csv"


def channel(img, p):
    rows = np.arange(454, 547) if p == 2 else np.arange(26, 125)
    rgb = img[rows[:, None], X0[p] + NATIVE, :]
    yy = rows + 554 - Y0[p]
    bits = []
    for k in range(3):
        lo, hi, h = decode(rgb[:, :, k], yy, NATIVE, XS)
        assert np.array_equal(lo[10:-10, 1:-2], hi[10:-10, 1:-2])
        bits.append(lo[10:-10])
    h = h[10:-10]
    code = sum((1 << i) * b for i, b in enumerate(bits))
    data = code == (1 if p == 2 else 5)
    hidden = ((XS >= 11) & (XS <= 230)) if p == 3 else np.zeros_like(XS, bool)
    if p == 3:
        assert (code[(h >= 623) & (h <= 695), 11 + 5] == 0).all() and (
            code[(h >= 623) & (h <= 695), 230 + 5] == 0
        ).all()
    ink = data.copy()
    ink[:, hidden] = False
    # 这里用更紧的候选集构造。C 的红点不得借助其他颜色遮盖。
    ok = binary_erosion(ink | (hidden | (XS == 0) | (XS == 931))[None, :], DIAM)
    ok &= ((XS >= 0) & (XS <= 931))[None, :]
    low, high = (22, 89) if p == 2 else (625, 693)
    ok &= ((h >= low) & (h <= high))[:, None]
    assert not (ink & ~binary_dilation(ok, DIAM)).any()
    return SimpleNamespace(h=h, possible=ok[:, 5:-5], ink=ink, legend=hidden, code=code, img=img, p=p)


def cm(path):
    ims = images(path)
    return tuple(channel(ims[p], p) for p in (2, 3))


def compare_image(b, u):
    h, ink, p = b.h, b.ink, b.p
    canvas = np.zeros_like(ink)
    assert min(u) > h[0] + 2 and max(u) < h[-1] - 2
    canvas[u - h[0], POS + 5] = True
    visible = binary_dilation(canvas, DIAM)
    visible[:, (XS == 0) | (XS == 931) | b.legend] = False
    assert np.array_equal(ink, visible)
    print(
        "CM"[p - 2],
        "不同中心、目标色格、缺失或新增",
        int(canvas.sum()),
        int(visible.sum()),
        int((ink ^ visible).sum()),
    )
    rr = np.arange(481, 542) if p == 2 else np.arange(39, 108)
    r, g, blue = b.img[rr[:, None], X0[p] + NATIVE].transpose(2, 0, 1)
    wx, wy = area(NATIVE, BX, SX, XS), area(rr, Y0[p] + BY, SY, -h)
    assert np.allclose(wy.sum(1), 1) and np.allclose(wx.sum(1), 1)
    if p == 2:
        black = 255 * (wy @ (b.code == 0).astype(float) @ wx.T)
        contrast = r - (r + g + blue - 255 + black) / 2
    else:
        # 图例与数据同色的示例点不计入目标色格。逐像素检查时把原图例贴回。
        visible[:, b.legend] = (b.code == 5)[:, b.legend]
        contrast = np.maximum(0, np.minimum(r, blue) - g)
    pred = 255 * (wy @ visible.astype(float) @ wx.T)
    err = abs(contrast - pred)
    print("核对像素数及最大色差", err.size, float(err.max()))
    assert err.max() < 1


def verify_cm(bands, cert=CFILE, mc=1484000):
    s = np.loadtxt(cert, dtype=np.int64, skiprows=1, encoding="utf-8-sig")
    assert s.ndim == 1 and s.min() >= -16695 and s.max() < 43000
    # 单位为百万分之一毫秒，z=s/10000
    c, m = mc + 15 * s, 12304000 + 23 * s
    ic = np.flatnonzero(c >= 1270000)[:12000]
    im = np.flatnonzero(m >= 11920000)[:12000]
    assert len(ic) == len(im) == 12000
    common, i, j = np.intersect1d(ic, im, return_indices=True)
    print("总长、同时进入两图、各自独有", len(s), len(common), 12000 - len(common))
    print("共同项最大横差（倍率 860/833）", np.max(abs(POS[j] - (860 / 833) * POS[i])))
    a, d = c[ic], m[im]
    assert np.array_equal((a[i] - mc) * 23, (d[j] - 12304000) * 15)
    ha = ((a - 1000000) * 733 + 8999999) // 9000000
    hd = (d * 733 + 13999999) // 14000000
    hit = (POS[i] == 622) & (ha[i] == 70)
    print("在构造中，C(622,70) 对到的 M 位置", list(zip(POS[j][hit].tolist(), hd[j][hit].tolist())))
    for b, h, T, mu, sigma, cut in zip(
        bands, (ha, hd), (a, d), (mc / 1e6, 12.304), (0.15, 0.23), (1.27, 11.92)
    ):
        compare_image(b, h)
        # 分布形状用于安排重叠次数。拟合结果不可再当作独立验证。
        p = ndtr((cut - mu) / sigma)
        G = (ndtr((np.sort(T) / 1e6 - mu) / sigma) - p) / (1 - p)
        gap = max(abs(G - (np.arange(12000) + 0.5) / 12000)) + 0.5 / 12000
        print("构造的平均值、与目标截断正态分布函数的最大差", T.mean() / 1e6, float(gap))
    return s


def interval():
    # 所有中点取整误差均向有利于同一倍率方向放宽。
    for x, h, y, k in [(452, 77, 467, 682), (833, 89, 860, 693)]:
        l, u = (h - 1) * 9 / 733 + 1, h * 9 / 733 + 1
        a, b = (k - 1) * 14 / 733, k * 14 / 733
        print(
            "点对",
            x,
            h,
            y,
            k,
            "倍率必须大于、小于",
            (a - 12.3045) / (u - 1.6835),
            (b - 12.3035) / (l - 1.6845),
        )


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "论文与专利"
    table = re.findall(r"(?<![\d.])(\d+\.\d{3})\s*ms\b", source(path).pages[8].extract_text())[:20]
    assert len(table) == 20 and table[2] == "1.684" and table[19] == "12.304"
    interval()
    verify_cm(cm(path), Path(sys.argv[2]) if len(sys.argv) > 2 else CFILE)
