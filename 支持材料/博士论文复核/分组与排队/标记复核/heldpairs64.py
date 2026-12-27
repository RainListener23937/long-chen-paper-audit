"""不读第一批、图例和连线，检查余下的三对是否在一条等差序列的正负一分内。
python3 -B heldpairs64.py 论文目录或文献1原件 输出目录
与 split64.py 同目录。只用 NumPy、Pillow、pypdf。
"""
from itertools import product
from pathlib import Path
import sys
import numpy as np
from split64 import load,Mask,calibration,cross,MASKS,write

def run(src,out):
    out.mkdir(parents=True,exist_ok=True)
    Y = load(src)
    m = Mask(Y)
    sx,bx,cals = calibration(m)
    records = []
    for h,dx,frac in product(range(3),[-1,0,1],[.4,.5,.6]):
        edge = {}
        for stage,color,ink in [('blue','蓝',226),('red','红',179)]:
            for n,side,lo,hi,bg in MASKS[stage][color]:
                edge[stage,n,side] = cross(m,round(bx+sx*n),side,lo,hi,bg,ink,(h,dx,frac))
        # 红下沿 50 至 160，红上沿 110 至 160。固定的上下偏移可各自不同。
        a = edge['red',50,1]-edge['red',160,1]
        b = edge['red',110,-1]-edge['red',160,-1]
        # 蓝底 7、50、110 项的二阶差分。只需同一偏移。
        c = edge['blue',7,1]-2*edge['blue',50,1]+edge['blue',110,1]
        for drop,(_,pitch) in enumerate(cals,-1):
            value = abs(a-2*b+2*c)/(4*pitch)
            records.append([2*h+1,dx,frac,drop,pitch,a,b,c,value])
            if (h,dx,frac,drop)==(1,0,.5,-1):
                print('两段红色上移量、蓝底二阶差分、至少一处的分差',np.round([a,b,c,value],8))
    r = np.array(records)
    print('全部设置的分差范围',r[:,-1].min(),r[:,-1].max())
    print('数据块数',len(m.data))
    assert not m.common & m.data
    write(out,'图6-4后两批三对照.csv',['列数','横移','阈值','删刻度号','像素每分',
          '红下50减160','红上110减160','蓝底7减两倍50加110','第三批至少一处偏差'],records)

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
