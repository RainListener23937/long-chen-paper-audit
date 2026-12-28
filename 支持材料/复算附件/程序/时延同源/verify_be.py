"""第三对 B、E 逐格覆盖检查。按原图重建的是人工构造，非计时记录。
python verify_be.py 论文目录 [第三对构造_非实测.csv]
"""

from grid import *
from types import SimpleNamespace


def raw(img, p):
    rows = np.arange(357, 546) if p == 1 else np.arange(152, 270)
    rgb = img[rows[:, None], X0[p] + NATIVE, :]
    bits = []
    for chan in range(3):
        lo, hi, h = decode(rgb[:, :, chan], rows + 554 - Y0[p], NATIVE, XS)
        assert np.array_equal(lo[10:-10, 1:-2], hi[10:-10, 1:-2])
        bits.append(lo[10:-10])
    h = h[10:-10]
    code = sum((1 << i) * t for i, t in enumerate(bits))
    ink = code == (1 if p == 1 else 6)
    legal = ((code != 7) & (code != 0)) if p == 1 else ink
    ok = binary_erosion(legal | ((XS == 0) | (XS == 931))[None, :], DIAM)
    ok &= (XS >= 0) & (XS <= 931)
    ok &= (h[:, None] >= (14 if p == 1 else 427)) & (h[:, None] <= (165 if p == 1 else 500))
    assert not (ink & ~binary_dilation(ok, DIAM)).any()
    forced = (counts(ink & (counts(ok) == 1)) > 0) & ok
    return dict(h=h, ink=ink, possible=ok[:, 5:-5], forced=forced[:, 5:-5], code=code)


def be(path):
    imgs = images(path)
    return tuple(SimpleNamespace(**raw(imgs[p], p)) for p in (1, 3))


BFILE = CERT.parent / "第三对构造_非实测.csv"


def check_mask(b, mh, img, p):
    canvas = np.zeros_like(b.ink)
    assert min(mh) > b.h[0] + 1 and max(mh) < b.h[-1] - 1
    canvas[mh - b.h[0], POS + 5] = True
    visible = binary_dilation(canvas, DIAM)
    visible[:, (XS == 0) | (XS == 931)] = False
    if p == 1:
        visible &= ~np.isin(b.code, [2, 4])
    print(
        "点位数、可见色格、缺失或新增",
        int(canvas.sum()),
        int(visible.sum()),
        int((b.ink ^ visible).sum()),
    )
    assert np.array_equal(visible, b.ink)
    rr = np.arange(383, 541) if p == 1 else np.arange(171, 255)
    wx, wy = area(NATIVE, BX, SX, XS), area(rr, Y0[p] + BY, SY, -b.h)
    assert np.allclose(wy.sum(1), 1) and np.allclose(wx.sum(1), 1)
    r, g, blue = img[rr[:, None], X0[p] + NATIVE].transpose(2, 0, 1)
    black = 255 * (wy @ (b.code == 0).astype(float) @ wx.T)
    signal = (
        r - (r + g + blue - 255 + black) / 2 if p == 1 else np.maximum(0, np.minimum(g, blue) - r)
    )
    err = abs(255 * (wy @ visible.astype(float) @ wx.T) - signal)
    print("原图核对像素数量、最大色差", err.size, err.max())
    print("色差达到一级的像素数", np.sum(err >= 1))
    assert err.max() <= 1


def verify_be(path, bands, cert=BFILE):
    s = np.loadtxt(cert, dtype=np.int64, skiprows=1, encoding="utf-8-sig")
    assert s.ndim == 1 and s.min() >= -24850 and s.max() <= 49000
    b = 1265000 + 15 * s
    e = 8647000 + 20 * s
    ib = np.flatnonzero(b >= 1090000)[:12000]
    ie = np.flatnonzero(e >= 8150000)[:12000]
    common, i, j = np.intersect1d(ib, ie, return_indices=True)
    assert len(ib) == len(ie) == 12000
    assert ((b[common] - 1265000) * 4 == (e[common] - 8647000) * 3).all()
    print("第三对人工构造，总长、共有项、各自独有项", len(s), len(common), 12000 - len(common))
    print("构造均值", b[ib].mean() / 1e6, e[ie].mean() / 1e6)
    print("共用项与 1.128 倍横坐标的最大格差", max(abs(POS[i] * 1.128 - POS[j])))
    hb = ((b[ib] - 1000000) * 733 + 4999999) // 5000000
    he = (e[ie] * 733 + 13999999) // 14000000
    imgs = images(path)
    check_mask(bands[0], hb, imgs[1], 1)
    check_mask(bands[1], he, imgs[3], 3)


if __name__ == "__main__":
    source_path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "论文与专利"
    verify_be(source_path, be(source_path), Path(sys.argv[2]) if len(sys.argv) > 2 else BFILE)
