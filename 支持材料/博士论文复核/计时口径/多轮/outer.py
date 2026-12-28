"""运行 python3 -B outer.py 项目根目录，调用原有的七档实数外界读取原始位图。"""
from pathlib import Path
from math import ceil, floor
import sys
from permutation import cases, N

def main():
    root=Path(sys.argv[1]).resolve()
    sys.path.insert(0,str(root/"支持材料"/"博士论文复核"/"曲线溯源"/"七档刻度"))
    import rp
    assert tuple(map(int,rp.N))==N
    for threshold in (40,38,20):
        black_hi=rp.narrow(threshold,0,0)[1]
        red_lo,red_hi,_=rp.narrow(threshold,1,0)
        colors="FFFQQQQ" if threshold==20 else "QFQQQQQ"
        hi=[r if col=="F" else b for col,r,b in zip(colors,red_hi,black_hi)]
        caps=tuple(ceil((x-rp.origin)/rp.scale) for x in hi)
        low=tuple(floor((x-rp.origin)/rp.scale) for x in red_lo)
        assert (caps,low)==cases[threshold][:2]
        print(threshold,colors,caps,low)
if __name__=="__main__":
    main()
