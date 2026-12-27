"""图 6-4 分批按标记边直接换算分数。不拟合整数，不输入任何候选表。
python3 -B direct64.py 论文目录或文献1原件 输出目录 [train|blue|red|all]
与 split64.py 同目录。需要 NumPy、Pillow、pypdf。
"""
from itertools import product
from pathlib import Path
import sys
import numpy as np
from split64 import MASKS,Mask,load,calibration,cross,measure,write

def colored(m,stage,color,sx,bx,settings):
    if color=='蓝':
        # 蓝三角只露出可量底边。只用蓝图例的水平线和底边定偏移。
        ref,points,_ = measure(m,stage,color,sx,bx,settings)
        offset, = ref
    else:
        # 黑方、红圆不用图例。在本批可同时读到上下沿的标记上测半高。
        points = {}
        ink = 255 if color=='黑' else 179
        for n,s,lo,hi,bg in MASKS[stage][color]:
            x = round(bx+sx*n)
            z = cross(m,x,s,lo,hi,bg,ink,settings)
            points.setdefault(n,[]).append((s,z))
        halves = [sum(s*z for s,z in seq)/2 for seq in points.values() if len(seq)==2]
        assert len(halves)
        offset = sum(halves)/len(halves)
    # 两侧都能看见时直接取中点，单侧可见时反推中心行。
    centers = [sum(z-s*offset for s,z in seq)/len(seq) for seq in points.values()]
    return list(points),np.array(centers),offset,points

def phase(Y,stage,out):
    m = Mask(Y)
    sx,bx,cals = calibration(m)
    record,summary = [],[]
    for color in MASKS[stage]:
        tested = []
        for h,dx,frac in product(range(3),[-1,0,1],[.4,.5,.6]):
            n,centers,offset,observed = colored(m,stage,color,sx,bx,(h,dx,frac))
            for drop,(a,b) in enumerate(cals,-1):
                scores = (a-centers)/b
                tested.append(scores)
                if (h,dx,frac,drop)==(1,0,.5,-1):
                    base = scores
                    print(stage,color,n,'中心行',centers.round(7),'偏移',round(offset,7),'分数',scores.round(7))
                    if stage=='red':
                        print('只读四条红边',observed)
                for k,center,value in zip(n,centers,scores):
                    record.append([stage,color,k,2*h+1,dx,frac,drop,float(a),float(b),
                                   offset,center,value,round(value)])
        tests = np.array(tested)
        lo,hi = tests.min(0),tests.max(0)
        assert np.array_equal(np.rint(lo),np.rint(hi))
        print('216 种设置最小最大',lo.round(7),hi.round(7),'最近整数',np.rint(lo).astype(int))
        for k,v,l,r in zip(n,base,lo,hi):
            summary.append([stage,color,k,v,l,r,round(v)])
    write(out,stage+'-直接读数.csv',['阶段','颜色','请求数','基准分数','最低','最高','最近整数'],summary)
    write(out,stage+'-直接读数参数.csv',['阶段','颜色','请求数','列数','横移','阈值比例','删刻度号',
            '零点','像素每分','半高或底边偏移','中心行','估计分数','最近整数'],record)
    assert not m.common & m.data
    print(stage,'数据块数',len(m.data),'定标或图例块数',len(m.common))
    return m

def run(src,out,which='all'):
    out.mkdir(parents=True,exist_ok=True)
    Y = load(src)
    data,common = set(),set()
    for stage in (list(MASKS) if which=='all' else [which]):
        m = phase(Y,stage,out)
        assert not (data&m.data or data&m.common or common&m.data)
        data |= m.data
        common |= m.common

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else 'all')
