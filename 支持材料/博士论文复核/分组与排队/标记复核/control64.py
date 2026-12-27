"""图 6-4 改用其他半径估计时的反例。与 split64.py 同目录。
python3 -B control64.py 论文目录或文献1原件 输出目录
"""
from collections import Counter
from itertools import product
from pathlib import Path
import sys
import numpy as np
from split64 import Mask,load,calibration,measure,rank,write,fmt

def run(src,out):
    Y = load(src)
    out.mkdir(parents=True,exist_ok=True)
    sx,bx,cals = calibration(Mask(Y))
    record = []
    counts = {}
    for stage,color in [('blue','蓝'),('red','红')]:
        for h,dx,f in product(range(3),[-1,0,1],[.4,.5,.6]):
            s = (h,dx,f)
            r0,o0,_ = measure(Mask(Y),'train',color,sx,bx,s)
            refs,data,_ = measure(Mask(Y),stage,color,sx,bx,s)
            for drop,(a,pitch) in enumerate(cals,-1):
                train = rank(r0,o0,(a,pitch))[0]
                for name,rad in [('第一批最佳偏移',train[2]),('图例对称',np.mean(refs)),('图例同侧',None)]:
                    scores = []
                    for edges in data.values():
                        vals = [(a-z+d*(rad if rad is not None else refs[int(d>0)%len(refs)]))/pitch
                                for d,z in edges]
                        scores.append(float(np.mean(vals)))
                    obs = tuple(map(round,scores))
                    counts.setdefault((stage,name),Counter())[obs] += 1
                    record.append([stage,name,2*h+1,dx,f,drop,fmt(train[1]),fmt(data),*scores,fmt(obs)])
    for k,c in counts.items():
        print(k,dict(c))
    write(out,'图6-4替换偏移.csv',['阶段','偏移来源','列数','横移','阈值比例','删刻度号','第一批同色最优',
          '请求数','第一个分值','第二个分值','第三个分值','各自最近整数'],record)

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
