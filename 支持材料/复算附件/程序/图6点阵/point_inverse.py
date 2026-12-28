"""文献 [4] 图 6 端点规则反查。独立于旧表，使用相同的点阵定位模块。
项目根目录运行 python3 -B 支持材料/复算附件/程序/图6点阵/point_inverse.py 论文与专利 输出目录
"""
from pathlib import Path
import sys
import numpy as np
from point_masks import centers,read_images,X0,X1
from point_check import write

def inverse(a,d):
    hi = a.h[np.where(a.forced)[0]]
    y,i = np.where(d.forced)
    k = d.h[y]
    p,q,r,s = hi.min(),hi.max(),k.min(),k.max()
    # 不预设 A 中心均位于必有中心的最高、最低值之间。允许公式在两端外推。
    num = (a.h-p)*(s-r)
    rows = []
    for y0,i0 in zip(y,i):
        j,v = d.x[i0],d.h[y0]
        # 半格时允许上下两个取整值。
        sel = 2*abs(num-(v-r)*(q-p)) <= q-p
        assert a.h[sel].min()>a.h[10] and a.h[sel].max()<a.h[-11]
        assert X0<j<=X1
        # 遮挡有利于通过反查。只要 13 格不碰确定白格，即允许 A 中心成立。
        support = a.possible[sel,i0-1:i0+1]
        cols = support.any(0)
        wider = a.possible[sel,:][:,abs(a.x-j)<=2].any()
        rows.append([j,v,int(a.h[sel].min()),int(a.h[sel].max()),
                     int(cols[0]),int(cols[1]),int(support.any()),int(wider)])
    return rows

if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('用法 python3 point_inverse.py 论文目录或文献4PDF 输出目录')
    a,d=read_images(sys.argv[1])
    root=Path(sys.argv[2])
    root.mkdir(exist_ok=True,parents=True)
    for tol in [2.,1.5,3.,4.]:
        rows=inverse(centers(a,'A',tol),centers(d,'D',tol))
        valid=np.asarray(rows,dtype=int)
        missed=valid[valid[:,6]==0,1]
        levels,counts=np.unique(missed,return_counts=True)
        print('灰度容差',tol,'必有中心',len(rows),'有逆像',int(valid[:,6].sum()),
              '无逆像的高度与个数',dict(zip(levels.tolist(),counts.tolist())),
              '容许横移两列仍无逆像',int((valid[:,7]==0).sum()))
        if tol==2:
            base=rows
            write(root/'图6端点反查.csv',
                  'D列 D高度 原像高度最小值 原像高度最大值 A前列有候选 A同列有候选 有逆像 放宽横移两列有逆像',
                  rows)
        else:
            assert rows==base
