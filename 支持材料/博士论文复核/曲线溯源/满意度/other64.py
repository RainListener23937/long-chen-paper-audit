"""图 6-4 补充排查。运行 python3 -B other64.py 论文目录或文献1的PDF。
与 lag64.py 和它使用的三个读图脚本放在同一目录。
"""
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import sys
import numpy as np
from lag64 import decode
from centers import prepare, NAMES, collect, fit
from first64 import axes


def solve(rows, rhs):
    mat = [[Q(int(u)) for u in row]+[Q(int(k))] for row, k in zip(rows, rhs)]
    for i in range(len(mat)):
        p = next(j for j in range(i, len(mat)) if mat[j][i])
        mat[p], mat[i] = mat[i], mat[p]
        mat[i] = [x/mat[i][i] for x in mat[i]]
        for j in range(len(mat)):
            if j != i:
                mat[j] = [x-mat[j][i]*y for x, y in zip(mat[j], mat[i])]
    return [r[-1] for r in mat]


def affine(n, Y):
    # 五个请求规模的矩阵。若三条线与请求数之间存在固定仿射关系，未舍入的矩阵必奇异。
    M = np.column_stack((Y.T,n,np.ones(len(n),dtype=int)))
    A = M[[2,3,4,5,7]]
    vertices = [solve(A,s) for s in product((-1,1),repeat=5)]
    for k in [3,4]:
        # l∞ 单位方盒上取 A^{-1} 的前 k 行对应绝对值之和，最大值在顶点取得。
        z = max(vertices,key=lambda r:sum(map(abs,r[:k])))
        bound = 1/sum(map(abs,z[:k]))
        # 同一系数在全体八档均满足界，故为该误差定义下的最优值。
        assert all(abs(sum(int(t)*a for t,a in zip(row,z))) <= 1 for row in M)
        print('前',k,'列允许同时扰动，精确仿射关系所需的统一最大扰动',bound, float(bound))


def predict(x, y):
    # 用首两点斜率最接近的半整数作基线。后两项对这条线的偏差按同一比值递乘。
    slope = np.rint(2*(y[1]-y[0])/(x[1]-x[0]))/2
    direct = y[0]+slope*(x-x[0])
    d1, d2 = direct[1:3]-y[1:3]
    if abs(d1) < 1e-10:
        return slope, np.nan, np.nan
    return slope, d2/d1, direct[3]-d2*d2/d1


def main(path):
    n,gray,d,c,cal=prepare(path,90)
    Y=np.c_[decode(n[:6],cal,d,c),decode(n[6:],cal,d,c)]
    affine(n,Y)
    for i in range(len(n)-3):
        if n[i+1]+n[i+3]!=2*n[i+2]:
            continue
        for k, name in enumerate(NAMES):
            m, factor, pred = predict(n[i:i+4],Y[k,i:i+3])
            print(name, n[i:i+4], '斜率',m,'倍数',factor,'预测',pred,'实读整数',Y[k,i+3])
    # 末段若用实数值，130 档约一分的偏差将作除数。轻微定位差会影响精确外推。
    estimates=[]
    for level,margin,hue in product((12,15,20),(7,8,9),(3,5)):
        pts=collect(90,n,d,c,cal,level,margin,hue)
        for omit in range(-1,17):
            a=axes(gray,omit,90)
            train=fit(pts[pts[:,1]<6],n,a)[0,4:7]
            _,_,pred=predict(n[4:],train)
            estimates.append(pred)
    print('实数中心预报范围', min(estimates), max(estimates), '取整分布', np.unique(np.rint(estimates),return_counts=True))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
