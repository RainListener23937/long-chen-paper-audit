"""从文献 [4] 原图产生每列的可选和必有高度。连续参数外包络见 bounds.cpp。"""
import csv
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from scipy.ndimage import binary_erosion

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "程序" / "时延同源"))
from grid import both, images, counts, XS, X0, Y0, BX, BY, SX, SY, DIAM, ROOT
from verify_be import be
from verify_cm import cm

# 图号、X 轴下端和跨度、Y 参考值（三个时延的单位为微秒）、两侧可见最低和 Y 最高中心。
SETS = {"AD": (0, 500, 4000, 4753, 74, 240, 283),
        "BE": (1, 1000, 5000, 8647, 14, 427, 500),
        "CM": (2, 1000, 9000, 12304, 22, 625, 693)}
COLS = (XS >= 0) & (XS < 932)


def high_centers(img, pg, first):
    """超出 X 精解色带的红点。只要 13 格各自最近的像素都非纯白，就先保留。
    在宽于左上图例的矩形内，连这一条件也放开。"""
    h = np.arange(first - 2, 736)
    col = X0[pg] + np.rint(BX + SX * XS).astype(int)
    row = Y0[pg] + np.rint(BY - SY * h).astype(int)
    nonwhite = img[row[:, None], col].min(2) < 255
    nonwhite |= (h[:, None] > 580) & ((XS >= 2) & (XS <= 250))[None, :]
    return binary_erosion(nonwhite, DIAM, border_value=1)[2:-2] & COLS


def dump(stream, h, mask, ink):
    hits = counts(mask)
    assert not (ink & (hits == 0)).any()
    need = mask & (counts(ink & (hits == 1)) > 0)
    nz = h[mask.any(1)]
    print(nz.min(), nz.max(), file=stream)
    for j in range(5, 937):
        allow, must = h[mask[:, j]], h[need[:, j]]
        print(len(allow), *allow, len(must), *must, file=stream)


def make_input(tag, path, imgs):
    pg, start, span, ref, xmin, ymin, ymax = SETS[tag]
    x, y = {"AD": both, "BE": be, "CM": cm}[tag](path)
    colcode = x.colors if tag == "AD" else x.code
    xmask = binary_erosion(colcode != 7, DIAM, border_value=1) & COLS
    xmask &= x.h[:, None] >= xmin
    more = np.arange(x.h[-1] + 1, 734)
    assert not x.ink[-3:].any()
    allx = np.vstack((xmask, high_centers(imgs[pg], pg, more[0])))
    legend = getattr(y, "legend", np.zeros_like(XS, dtype=bool))
    cover = y.ink | legend[None, :] | (XS == 0) | (XS == 931)
    ymask = binary_erosion(cover, DIAM, border_value=1) & COLS
    ymask &= (y.h[:, None] >= ymin) & (y.h[:, None] <= ymax)
    stream = StringIO()
    print(tag, start, span, ref, file=stream)
    dump(stream, np.r_[x.h, more], allx, np.pad(x.ink, ((0, len(more)), (0, 0))))
    dump(stream, y.h, ymask, y.ink)
    # 一枚半径为 2 的菱形，x+5h 模 13 的 13 个余数各出现一次。
    assert len({(i+5*j)%13 for i in range(-2,3) for j in range(-2,3)
                if abs(i)+abs(j)<=2})==13
    i,j=np.nonzero(x.ink)
    labels=(XS[j]+5*x.h[i])%13
    # 2001 个同余可见格须用不同的中心，至少一项共用。
    limit=min(int(x.h[i[labels==r][2000]])+2 for r in range(13) if sum(labels==r)>2000)
    return stream.getvalue(),limit


def main(path, out):
    out.mkdir(parents=True, exist_ok=True)
    imgs = images(path)
    with tempfile.TemporaryDirectory() as tmp, (out / "连续参数外界.csv").open(
            "w", encoding="utf-8-sig", newline="") as fh:
        solver = str(Path(tmp) / "bounds")
        subprocess.run(["c++", "-std=c++17", "-O3", str(HERE / "bounds.cpp"), "-o", solver], check=True)
        rows = csv.writer(fh)
        rows.writerow(["配对", "矩形数", "mu下界_百万分之一毫秒", "mu上界_百万分之一毫秒",
                       "斜率下界_百万分之一", "斜率上界_百万分之一", "独有项下界", "独有项上界"])
        for tag in SETS:
            data,limit = make_input(tag, path, imgs)
            print(tag, "反向低点上限", limit, flush=True)
            other=subprocess.check_output([solver,str(limit)],input=data,text=True)
            if other.strip():
                raise RuntimeError("反方向仍有未排除的矩形")
            ans = subprocess.check_output([solver], input=data, text=True)
            boxes = np.loadtxt(StringIO(ans), delimiter=",", dtype=np.int64, ndmin=2)
            np.savetxt(out / (tag + "_矩形.csv"), boxes, delimiter=",", fmt="%d",
                       header="mu_min,mu_max,slope_min,slope_max,k_min,k_max", comments="")
            low, high = boxes.min(0), boxes.max(0)
            row = [tag, len(boxes), low[0], high[1], low[2], high[3], low[4], high[5]]
            print(*row, flush=True)
            rows.writerow(row)
            # 完成外界计算后，用已有构造的参数检查包含性。
            mu, d = {"AD": (1052000, 18), "BE": (1265000, 20), "CM": (1484000, 23)}[tag]
            ok = ((boxes[:, 0] <= mu) & (mu <= boxes[:, 1])
                  & (boxes[:, 2] * d <= 15000000) & (boxes[:, 3] * d >= 15000000))
            assert all(np.any(ok & (boxes[:, 4] <= k) & (boxes[:, 5] >= k))
                       for k in range(low[4], high[5]+1))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("不能关闭断言")
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "论文与专利",
         Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "读数")

