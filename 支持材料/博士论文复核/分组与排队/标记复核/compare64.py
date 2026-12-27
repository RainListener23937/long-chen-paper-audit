"""把外部给出的红线预报交给单独的红标记读取程序。
python3 -B compare64.py 论文目录或文献1原件 输出目录 59 139 185
"""
from itertools import product
from pathlib import Path
import sys
import numpy as np
from split64 import Mask,load,calibration,measure,rank,fmt,write

def error(ref,marks,cal,values):
    y0,scale = cal
    v = ref+[s*(z-y0+scale*n) for edges,n in zip(marks.values(),values) for s,z in edges]
    return np.ptp(v)/2

def run(src,out,prediction):
    out.mkdir(parents=True,exist_ok=True)
    m = Mask(load(src))
    sx,bx,cals = calibration(m)
    records = []
    for h,dx,frac in product(range(3),[-1,0,1],[.4,.5,.6]):
        ref,marks,_ = measure(m,'red','红',sx,bx,(h,dx,frac))
        assert len(prediction)==len(marks)
        for drop,cal in enumerate(cals,-1):
            winner = rank(ref,marks,cal)[0]
            proposed = error(ref,marks,cal,prediction)
            individual = []
            for j,change in enumerate(prediction):
                alt = list(winner[1])
                alt[j] = change
                individual.append(error(ref,marks,cal,alt))
            record = [2*h+1,dx,frac,drop,fmt(winner[1]),fmt(prediction),winner[0],proposed,*individual]
            records.append(record)
            if (h,dx,frac,drop)==(1,0,.5,-1):
                print('单读红线最优、外部预报',winner[1],prediction)
                print('所需容差及单换一项时的容差',np.round(record[6:],7))
    write(out,'图6-4红线预报与标记.csv',['列数','横移','分界','删刻度号','图面最优','外部预报',
          '图面最优误差','预报整体误差','单换50','单换110','单换160'],records)
    vals = np.array([r[6:] for r in records])
    print('全部设置的最小值',vals.min(0).round(7),'最大值',vals.max(0).round(7))

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),tuple(map(int,sys.argv[3:])))
