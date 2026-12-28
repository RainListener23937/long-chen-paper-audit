"""由固定正态数列回查主报告第 13、15、16 页已列出的高点。可选输出逐点表。"""
from pathlib import Path
import argparse
import csv
import numpy as np
from replay import POS, N, normal5, samples, heights, panel6

RESULTS = Path(__file__).resolve().parents[1]/'复算值'
PAIRS = [
    ('AD',0,17,5,RESULTS/'逐点核对'/'图6高点配对.csv'),
    ('BE',5,18,2,RESULTS/'时延同源'/'第三对高点.csv'),
    ('CM',10,19,2,RESULTS/'时延同源'/'第二对104点.csv'),
]


def examine(z):
    out = []
    for name,i,j,start,file in PAIRS:
        a,ia = samples(z,i)
        b,ib = samples(z,j)
        ya,yb = heights(a,i//5),heights(b,j//5)
        seen = []
        count = 0
        with file.open(encoding='utf-8-sig') as f:
            entries = csv.reader(f)
            next(entries)
            for line in entries:
                x,h = map(int,line[:2])
                x0,h0 = line[start:start+2]
                # 原图左侧目标格在该重建中是否确实只有一项。
                l, = np.flatnonzero((POS==x)&(ya==h))
                r, = np.flatnonzero(ib==ia[l])
                seen.append(r)
                u,v = POS[r],yb[r]
                match = (str(u),str(v))==(x0,h0)
                count += int(match)
                rec = [name,x,h,l+1,a[l],ia[l]+1,r+1,b[r],u,v,x0,h0,
                       '相同' if match else ('另配' if x0 else '原未配')]
                out.append(rec)
                if not match:
                    print(*rec)
                    if x0:
                        other, = np.flatnonzero((POS==int(x0))&(yb==int(h0)))
                        alt, = np.flatnonzero(ia==ib[other])
                        print('原配对右点的源序号及在左图的位置',ib[other]+1,POS[alt],ya[alt])
        assert len(set(seen))==len(seen)
        print(name, '目标、共用序号、与原几何配对一致',len(seen),len(set(seen)),count)
    return out


def ambiguous(z):
    """查 M 的局部。两套三点摆法逐格对照，另见原图色格核对 check6.py。"""
    panels = [samples(z,i)[0] for i in range(15,20)]
    pic = panel6(3,panels)
    dy = heights(panels[-1],3)
    near = np.flatnonzero(abs(POS-643)+abs(dy-675)<=6)
    assert list(zip(POS[near].tolist(),dy[near].tolist()))==[(641,673),(643,675),(644,676)]

    def diamond(x,y):
        return {(x+u,y+v) for u in range(-2,3) for v in range(-2,3) if abs(u)+abs(v)<=2}

    ends = diamond(641,673)|diamond(644,676)
    p = ends|diamond(643,675)
    q = ends|diamond(642,674)
    assert p==q and len(p)==28
    assert all(pic[y,x+5]==5 for x,y in p)
    print('两端固定后中间两种摆法，覆盖格数和差异',len(p),len(p^q))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv',type=Path)
    args = ap.parse_args()
    z = normal5(27*N)
    rows = examine(z)
    ambiguous(z)
    if args.csv:
        with args.csv.open('x',encoding='utf-8-sig',newline='') as f:
            w = csv.writer(f)
            w.writerow('配对 左列 左高 左组内序号 左毫秒 共同源序号 右组内序号 右毫秒 右列 右高 原配右列 原配右高 判断'.split())
            w.writerows(rows)
