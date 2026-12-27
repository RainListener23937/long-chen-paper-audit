"""图 6-4 两个蓝底的连续阈值核对，与六列证书合用。
python3 -B edge64.py 论文目录或文献1原件 输出目录
同目录需有 markers64.py、idct64.py 和 dual64.py。
"""
from itertools import product
from pathlib import Path
import sys
import numpy as np

from markers64 import read,axes,read_edges,write
from idct64 import luma_chunks
from dual64 import six_columns

# 两块蓝三角都落在红圆上。下面的列、行从 JPEG 左上角零基计数。
LOC = [(557,955),(611,921)]
LOW,HIGH = 179+.4*(226-179),179+.6*(226-179)

def extrema(pair,lo=LOW,hi=HIGH):
    """两条分段线性剖面，同一阈值处行差的全范围。"""
    p = np.asarray(pair)
    assert p.shape==(2,4)
    assert min(p[:,0])>hi and max(p[:,-1])<lo and np.all(np.diff(p,axis=1)<0)
    t = np.unique(np.r_[lo,hi,np.clip(p.ravel(),lo,hi)])
    # 分段线性函数的反函数仍为分段线性。极值必在两端或某个节点上取到。
    z = [np.interp(t,a[::-1],np.arange(-1,3)[::-1]) for a in p]
    diff = 34+z[0]-z[1]
    return min(diff),max(diff)

def decoded(a,h,dx):
    return np.array([a[y-1:y+3,x+dx-h:x+dx+h+1].mean(1) for x,y in LOC])

def dct_envelope(data,h,dx):
    """每行均值单独向外取界，覆盖理想 DCT 后各个系数独立舍入的最坏情况。"""
    z = np.arange(8)
    C = np.cos((2*z[:,None]+1)*z*np.pi/16)/2
    C[:,0] /= np.sqrt(2)
    profiles = []
    limits = []
    for j,(x,y) in enumerate(LOC):
        cols = np.arange(x+dx-h,x+dx+h+1)
        means = []
        errors = []
        for r in range(y-1,y+3):
            means.append(np.mean([data[r//8,k//8][r%8,k%8] for k in cols]))
            delta = 0.
            for block in np.unique(cols//8):
                w = np.zeros((8,8))
                w[r%8,cols[cols//8==block]%8] = 1/len(cols)
                delta += np.abs(C.T@w@C).sum()/2
            errors.append(delta)
        means,errors = np.array(means),np.array(errors)
        lower,upper = means-errors,means+errors
        assert lower[0]>HIGH and upper[-1]<LOW
        assert np.all((lower[:-1]>upper[1:]) | (np.minimum(lower[:-1],lower[1:])>HIGH) |
                      (np.maximum(upper[:-1],upper[1:])<LOW))
        # 行号向下增加，明暗差递减。为使蓝 30 减蓝 50 尽量小，前者用下界，后者用上界。
        profiles.append(means+(2*j-1)*errors)
        limits.append(max(errors))
    return np.array(profiles),limits

def run(src,out):
    out.mkdir(parents=True,exist_ok=True)
    jpg,rgb,Y,D = read(src)
    cals = axes(rgb)
    z = read_edges(Y)[0]
    lim = [six_columns(c,rgb,D,z,50)[0][0] for c in cals]
    print('亮度差至少 50，六列证书给出蓝 30 减蓝 50 真实行差上界，含删网格',max(lim))
    base = decoded(Y,1,0)
    print('相隔 34 行的两条原生亮度均值',base)
    for a,b in [(190,215),(LOW,HIGH)]:
        print('固定三列，共用亮度阈值',a,b,'行差范围',*extrema(base,a,b))
    rows = []
    all_decoded = []
    for m,h,dx in product(range(2),range(3),[-1,0,1]):
        lo,hi = extrema(decoded((Y,D)[m],h,dx))
        rows.append([['原生亮度','RGB换算'][m],2*h+1,dx,lo,hi,'','',(lo-max(lim))/2])
        all_decoded.append(lo)
    print('全部常规设置行差最小值、边缘误差下界',min(all_decoded),(min(all_decoded)-max(lim))/2)
    cells = {(r//8,col//8) for x,y in LOC for r in range(y-1,y+3) for col in range(x-3,x+4)}
    data = luma_chunks(jpg,cells)
    for h,dx in product(range(3),[-1,0,1]):
        envelope,errors = dct_envelope(data,h,dx)
        lo = extrema(envelope)[0]
        rows.append(['理想量化前下界',2*h+1,dx,lo,'',*errors,(lo-max(lim))/2])
        print('理想量化前，列数、横移、行差下界、边缘误差下界',2*h+1,dx,lo,(lo-max(lim))/2)
    write(out,'图6-4同底色连续阈值.csv',
          ['读法','列数','横移','行差下界','行差上界','蓝30均值误差界','蓝50均值误差界','按最宽六列证书的必需边缘偏差'],rows)

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
