"""验证文献 [4] 图 6 的三对色带。只检验按图构造的数列，不用求解器。
补段与本程序同目录，原有三份证书仍位于复算值的时延同源目录。
运行 python verify_ranges.py [论文目录或文献4文件] [补段文件]。
"""
from pathlib import Path
import csv, sys, io, contextlib
from decimal import Decimal
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "程序" / "时延同源"))
from grid import CERT, ROOT, images, both
from verify_be import BFILE, be, check_mask
from verify_cm import CFILE, cm, compare_image

N = 12000
# 原证书、最小与最大独有数。其后八数的时间单位为百万分之一毫秒。
# 两组时延依次为 a+bv、d+ev，左下限、右下限、左轴起点、左轴跨度。
PAIRS = {
    "AD": (CERT, 13, 24, 0, 500, 3490600, 600, 900000, 4570000, 500000, 4000000),
    "BE": (BFILE, 1344, 1352, 1265000, 15, 8647000, 20, 1090000, 8150000, 1000000, 5000000),
    "CM": (CFILE, 366, 386, 1484000, 15, 12304000, 23, 1270000, 11920000, 1000000, 9000000),
}


def check(path, patch):
    with open(patch, encoding="utf-8-sig", newline="") as inp:
        rows = list(csv.reader(inp))[1:]
    patches = {(t, int(k)): np.array(v.split(), np.int64) for t,k,v in rows}
    expected = {(t,k) for t,(_,lo,hi,*_) in PAIRS.items() for k in range(lo,hi+1)}
    assert len(patches) == len(rows) == len(expected) and set(patches) == expected
    imgs = images(path)
    for t, (base, lo, hi, a, b, d, e, cut, cut2, start, span) in PAIRS.items():
        old = np.loadtxt(base, dtype=np.int64, skiprows=1, encoding="utf-8-sig")
        assert old.shape == (N + lo,)
        bands = {"AD": both, "BE": be, "CM": cm}[t](path)
        for k in range(lo, hi+1):
            # 只把两端不动的原序列第 11936 至 12000 项替换为该行整数。
            v = np.concatenate((old[:11935], patches[t,k], old[N:]))
            assert len(v) == N + k and np.all((-100000 < v) & (v < 100000))
            left, right = a+b*v, d+e*v
            i = np.flatnonzero(left >= cut)[:N]
            j = np.flatnonzero(right >= cut2)[:N]
            assert len(i) == len(j) == N and len(np.intersect1d(i, j)) == N - k
            assert np.all(right >= cut2) and np.sum(left >= cut) == N
            h = ((left[i]-start)*733+span-1)//span
            z = (right[j]*733+14000000-1)//14000000
            xlow, ylow, yhigh = {"AD": (74,240,283), "BE": (14,427,500), "CM": (22,625,693)}[t]
            assert min(h) >= xlow and max(h) <= 733
            assert min(z) >= ylow and max(z) <= yhigh
            for idx, (band, heights) in enumerate(zip(bands, (h,z))):
                if t == "AD":
                    assert band.redraw(heights)[-1] < 1
                    total = (left[i] if idx == 0 else right[j]).sum()
                    mean = Decimal(int(total)) / Decimal(N * 1000000)
                    assert round(mean, 3) == Decimal("1.052" if idx == 0 else "4.753")
                elif t == "BE":
                    p = (1, 3)[idx]
                    with contextlib.redirect_stdout(io.StringIO()):
                        check_mask(band, heights, imgs[p], p)
                else:
                    with contextlib.redirect_stdout(io.StringIO()):
                        compare_image(band, heights)
        print(f"{t} 各自独有 {lo} 至 {hi} 项的 {hi-lo+1} 种构造均逐格通过。")
    print(f"合计 {len(expected)} 种。A 和 D 的十二种构造均可使两均值按表精度舍入。")


if __name__ == "__main__":
    check(sys.argv[1] if len(sys.argv)>1 else ROOT / "论文与专利",
          sys.argv[2] if len(sys.argv)>2 else HERE / "补段_人工构造.csv")

