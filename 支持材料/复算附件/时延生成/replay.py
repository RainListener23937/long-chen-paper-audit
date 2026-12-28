"""不打开论文或原图，从固定数列生成 20 组时延和图 6 的散点层。

python3 -B replay.py 新目录
输出是复核者的数值重建。行号、时间值及索引均不代表作者提供的原始日志。
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from normal5 import normal5


N = 12000
# 每一列为一幅面板，面板内顺序沿原刊表 1 从上至下。组号 i = 5 * 面板号 + 行号。
LENGTHS = (1024, 4096, 8192, 16384)
PROFILES = ('none', 'WhirlpoolRSA', 'SHA1RSA', 'basic128rsa15', 'basic256')
BLOCK = [6,0,7,1,3, 8,9,13,15,17, 10,19,21,23,25, 2,4,6,8,10]
MU = [1.052, 1.215, 1.268, 2.648, 3.473,
      1.265, 1.763, 1.859, 3.839, 5.164,
      1.484, 2.485, 2.659, 5.914, 8.627,
      2.179, 4.387, 4.753, 8.647, 12.304]
SIG = [.15,.16,.13,.18,.23, .15,.15,.15,.18,.20,
       .15,.17,.17,.22,.24, .15,.17,.18,.20,.23]
CUT = [.90,1.10,1.18,2.30,3.00, 1.09,1.60,1.74,3.40,4.60,
       1.27,2.10,2.45,5.50,8.15, 1.96,4.13,4.57,8.15,11.92]
ORIG = [.5,1,1,0]
SPAN = [4,5,9,14]
CODES = [1,4,2,6,5]  # RGB 分别占低、中、高位
X = np.arange(-5,937)
H = np.arange(737)
POS = np.arange(1, N+1) * 931 // N


def samples(z, i, digits=5, *, shift=0, first_round=False, center=None):
    """从指定整块起点向后筛选。返回时延和零起算的源序号。可选参数用于对照。"""
    if not 0 <= i < 20:
        raise ValueError('组号须在 0 至 19 之间')
    start = N * BLOCK[i] + shift
    if start < 0:
        raise ValueError('起点在序列之前')
    a = MU[i] if center is None else center
    w = a + SIG[i] * z[start:start+2*N]

    def round_sig(v):
        fmt = f'.{digits}g'
        return np.fromiter((float(format(x, fmt)) for x in v), float, count=len(v))

    if first_round:
        w = round_sig(w)
    keep = np.flatnonzero(w >= CUT[i])[:N]
    if keep.size != N:
        raise ValueError('正态数列长度不足')
    t = w[keep]
    if digits is not None and not first_round:
        t = round_sig(t)
    return t, keep + start


def heights(t, panel):
    """五位有效数字均为 10^-5 ms 的整数倍。用整数算术消除坐标边界误差。"""
    units = 100000
    amount = np.rint(t * units).astype(np.int64)
    numerator = 733 * (amount - int(ORIG[panel] * units))
    return -((-numerator) // (SPAN[panel] * units))


def panel6(p, groups, exact=True):
    """先放刻度，再依原图图例顺序画半径 2 的菱形，最后画轴线和图例框。"""
    pic = np.full((len(H),len(X)), 7, dtype=np.uint8)
    for j in range(1,6):
        k = 931*j//6 + 5
        pic[:11,k] = pic[724:734,k] = 0
    ticks = [8,10,9,7][p]
    for j in range(1,ticks):
        y = (733*j+ticks-1)//ticks
        pic[y,5:15] = pic[y,926:937] = 0
    for t,code in zip(groups,CODES,strict=True):
        h = heights(t,p) if exact else np.ceil(733*(t-ORIG[p])/SPAN[p]-1e-10).astype(int)
        if min(h)<2 or max(h)>734:
            raise ValueError('对照超出画框')
        for dx in range(-2,3):
            for dy in range(abs(dx)-2,3-abs(dx)):
                pic[h+dy,POS+5+dx] = code
    pic[:734,(X==0)|(X==931)] = 0
    pic[[0,733],5:937] = 0
    pic[592:724,16:236] = 7
    pic[[592,723],16:236] = 0
    pic[592:724,[16,235]] = 0
    return pic


def rgb(pic):
    return ((pic[...,None] & np.array([1,2,4])) != 0).astype(np.uint8)*255


def export(out):
    out.mkdir(parents=True,exist_ok=False)
    z = normal5(27*N)
    summary = []
    for p,length in enumerate(LENGTHS):
        groups = []
        cols = []
        for j,name in enumerate(PROFILES):
            i = p*5+j
            t,ix = samples(z,i)
            groups.append(t)
            cols.extend((ix+1,t))
            summary.append([length,name,BLOCK[i],MU[i],SIG[i],CUT[i],int(ix[-1]+1),
                            int(ix[-1]+1-BLOCK[i]*N-N),f'{np.mean(t):.9f}'])
        with (out/f'{length}_重建非实测.csv').open('x',encoding='utf-8-sig',newline='') as f:
            w = csv.writer(f)
            w.writerow(['组内序号']+[key for name in PROFILES for key in (name+'_源序号',name+'_毫秒')])
            w.writerows(zip(range(1,N+1),*cols,strict=True))
        pic = panel6(p,groups)
        Image.fromarray(rgb(pic[733::-1,3:939])).save(out/f'6{"abcd"[p]}_重画.png')
    with (out/'20组重建汇总.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(['字节','配置','跳过块数','位置','尺度','下限','读至源序号','跳过低值数','均值毫秒'])
        w.writerows(summary)
    print('已在新目录生成四个面板、20 组重建值及汇总。源序号从 1 开始。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    export(parser.parse_args().out)
