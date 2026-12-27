"""文献 [4] 图 6 的原生位图。只读第 8 个文件页的四个嵌图。
所有坐标从零数。数据点是半径 2 的实心菱形。几何参数沿用原有孤立标记校准。
"""

import sys
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from pypdf import PdfReader
from scipy.ndimage import binary_dilation, binary_erosion

sys.path.append(str(Path(__file__).resolve().parent.parent / "图6点阵"))
from point_masks import SX, SY, BX, BY, area, DIAMOND, counts

ROOT = Path(__file__).resolve().parents[4]
CERT = Path(__file__).resolve().parents[2] / "复算值" / "时延同源" / "构造证书_非实测.csv"
DIAM = abs(np.arange(-2, 3)[:, None]) + abs(np.arange(-2, 3)) <= 2
XS = np.arange(-5, 937)
NATIVE = np.arange(-2, 686)
X0 = [55, 57, 54, 49]
Y0 = [554, 548, 552, 554]
NAMES = [p + "_" + z for p in "abcd" for z in ("none", "Whirlpool", "SHA1", "basic128", "basic256")]
POS = np.arange(1, 12001) * 931 // 12000


def source(path):
    src = Path(path)
    return PdfReader(next(src.glob("文献4_*.pdf")) if src.is_dir() else src)


def images(path):
    return [np.array(im.image.convert("RGB"), float) for im in source(path).pages[7].images]


def decode(values, rows, cols, x, tol=2.0, omit=None):
    """输入单个色通道，枚举每个像素所覆盖的二值格组合。迭代到不再增加确定格。
    若某一格仍有不确定性，lo、hi 不同。保留所有局部可能性，不任取一种解释。
    """
    h = np.arange(int((554 - rows[-1] - 1) / SY) - 6, int((554 - rows[0]) / SY) + 6)
    wx = area(cols, BX, SX, x)
    wy = area(rows, 554 + BY, SY, -h)
    size = len(x) * len(h)
    lo = np.zeros(size, np.uint8)
    hi = np.ones(size, np.uint8)
    groups = []
    for n in np.unique((wy > 0).sum(1)):
        iy = np.flatnonzero((wy > 0).sum(1) == n)
        j = np.where(wy[iy] > 0)[1].reshape(-1, n)
        for m in np.unique((wx > 0).sum(1)):
            ix = np.flatnonzero((wx > 0).sum(1) == m)
            i = np.where(wx[ix] > 0)[1].reshape(-1, m)
            w = 255 * (
                wy[iy[:, None], j][:, None, :, None] * wx[ix[:, None], i][None, :, None, :]
            ).reshape(-1, n * m)
            ids = (j[:, None, :, None] * len(x) + i[None, :, None, :]).reshape(-1, n * m)
            vals = values[np.ix_(iy, ix)].ravel()
            pats = ((np.arange(2 ** (n * m))[:, None] >> np.arange(n * m)) & 1).astype(np.uint8)
            possible = abs(w @ pats.T - vals[:, None]) <= tol
            if omit is not None:
                possible[omit[np.ix_(iy, ix)].ravel(), :] = True
            assert possible.any(1).all(), "有像素无法解释"
            groups.append((ids, pats, possible))
    while True:
        before = (lo != hi).sum()
        for ids, pats, possible in groups:
            bits = 2 ** np.arange(pats.shape[1])
            must, may = lo[ids] @ bits, hi[ids] @ bits
            ns = np.arange(len(pats))[None, :]
            possible &= ((ns & must[:, None]) == must[:, None]) & ((ns & may[:, None]) == ns)
            assert possible.any(1).all(), "局部约束不相容"
            sums = possible.astype(np.int32) @ pats.astype(np.int32)
            np.maximum.at(lo, ids, (sums == possible.sum(1)[:, None]).astype(np.uint8))
            np.minimum.at(hi, ids, (sums > 0).astype(np.uint8))
        assert np.all(lo <= hi)
        if (lo != hi).sum() == before:
            break
    shape = (len(h), len(x))
    return lo.reshape(shape).astype(bool), hi.reshape(shape).astype(bool), h


@dataclass
class Band:
    p: int
    h: np.ndarray
    ink: np.ndarray
    colors: np.ndarray
    possible: np.ndarray
    raw: np.ndarray

    def redraw(self, heights):
        """按放点顺序覆盖，A 中只允许原图的蓝绿层遮红，D 中只允许轴线遮绿。"""
        M = np.zeros_like(self.ink)
        assert (
            len(heights) == 12000 and min(heights) >= self.h[0] + 2 and max(heights) <= self.h[-1] - 2
        )
        M[heights - self.h[0], POS - XS[0]] = True
        visible = binary_dilation(M, DIAM) & ((XS != 0) & (XS != 931))[None, :]
        if self.p == 0:
            visible &= (self.colors != 2) & (self.colors != 4)
        assert np.array_equal(self.ink, visible), "目标颜色格有缺漏或多余"
        # 逐像素复核目标色分量。投影只取距上下解码边界足够远的完整行。
        y = np.arange(391, 509) if self.p == 0 else np.arange(337, 392)
        wx = area(NATIVE, BX, SX, XS)
        wy = area(y, 554 + BY, SY, -self.h)
        assert np.allclose(wy.sum(1), 1) and np.allclose(wx.sum(1), 1)
        rgb = self.raw[y[:, None], NATIVE + X0[self.p], :]
        # 白底、黑轴以及红绿蓝原色。在白色和黑色同场时仍需扣除轴线。
        black = 255 * (wy @ (self.colors == 0).astype(float) @ wx.T)
        component = rgb[:, :, 0 if self.p == 0 else 1] - (rgb.sum(2) - 255 + black) / 2
        err = abs(255 * (wy @ visible.astype(float) @ wx.T) - component)
        assert err.max() < 1
        return int(M.sum()), int(visible.sum()), err.size, float(err.max())


def fullband(img, p, tol=2.0):
    assert p in (0, 3)
    rows = np.arange(356, 518) if p == 0 else np.arange(319, 402)
    rgb = img[rows[:, None], X0[p] + NATIVE, :]
    colors = []
    # 分别解 R、G、B，保留完整的左右端。检查未定格均在对标记无影响的边缘。
    for channel in range(3):
        lo, hi, h = decode(rgb[:, :, channel], rows, NATIVE, XS, tol)
        assert np.array_equal(lo[10:-10, 1:-2], hi[10:-10, 1:-2])
        colors.append(lo[10:-10])
    h = h[10:-10]
    code = sum((1 << i) * m for i, m in enumerate(colors))
    assert set(np.unique(code)) <= {0, 1, 2, 4, 7}
    ink = code == (1 if p == 0 else 2)
    # 原网格的二值颜色正向投影也必须精确返回印刷颜色。
    wx, wy = area(NATIVE, BX, SX, XS), area(rows, 554 + BY, SY, -h)
    use = wy.sum(1) > 0.99999
    for i, m in enumerate(colors):
        assert abs(255 * (wy[use] @ m.astype(float) @ wx.T) - rgb[use, :, i]).max() < 1
    allowed = ((code != 7) & (code != 0)) if p == 0 else ink
    allowed = allowed | ((XS == 0) | (XS == 931))[None, :]
    feasible = binary_erosion(allowed, DIAM) & (h[:, None] >= (74 if p == 0 else 240))
    feasible &= ((XS >= 0) & (XS <= 931))[None, :]
    assert not (ink & ~binary_dilation(feasible, DIAM)).any()
    return Band(p, h, ink, code, feasible[:, 5:-5], img)


def both(src, tol=2.0):
    ims = images(src)
    return fullband(ims[0], 0, tol), fullband(ims[3], 3, tol)
