"""只用蓝线已经确定的数，求能重排到红线的最短等长分组，允许任意实数平移。
用法同 red72.py。用 Fraction 对已生成的 double 精确作有理运算。
"""
from fractions import Fraction as F
from math import ceil, floor
import numpy as np
from red72 import pale,x,z

def possible(B):
    # 行表示位置，列表示本段中一个蓝线值。寻找一一对应。
    n = len(B)
    edges = [np.flatnonzero(r).tolist() for r in B]
    if not all(edges):
        return False
    owner = [-1]*n
    def put(t):
        for q in edges[t]:
            if seen[q]:
                continue
            seen[q] = True
            if owner[q]<0 or put(owner[q]):
                owner[q] = t
                return True
        return False
    for t in sorted(range(n),key=lambda t:len(edges[t])):
        seen = [False]*n
        if not put(t):
            return False
    return True

def solve(blue,c=100):
    Y = [F('14.2')+1844*(1-v) for v in blue]
    # 两格都远离首尾不完整分组。左上为零，先列后行。
    print('两格色深',int(pale[105,183]),int(pale[145,150]))
    assert min(pale[105,183],pale[145,150])>=100
    low,high = min(Y)-F('110.5'),max(Y)-F('139.5')
    print('初始平移范围',float(low/1844),float(high/1844))
    points = {low,high}
    for w in Y:
        points.update(w-k for k in range(ceil(w-high),floor(w-low)+1))
    # 纵坐标在整数之间时能用的像素行只有相邻两行。
    # 取平移的任一侧端点，原来能用的行仍都能用。因此只需检查端点。
    columns = np.array([pale[:,ceil(u-1):floor(u+1)+1].max(1) for u in x])
    phases = {}
    duplicate = 0
    for shift in sorted(points):
        rows = [w-shift for w in Y]
        first = np.array([ceil(w)-1 for w in rows])
        last = np.array([floor(w)+1 for w in rows])
        depth = np.maximum.reduce([columns[:,first],columns[:,first+1],columns[:,last]])
        mark = depth>=c
        # 长度 n 的分组可跳过头 s 项后开始，只检查完整段，不要求首尾零头可配。
        for n in range(1,13):
            for s in range(n):
                if not all(possible(mark[i:i+n,i:i+n]) for i in range(s,73-n,n)):
                    continue
                phases.setdefault((n,s+1),[]).append(shift)
                if (n,s)!=(12,0):
                    continue
                blocks = [mark[i:i+12,i:i+12] for i in range(0,72,12)]
                if any(possible(a&b) for k,a in enumerate(blocks) for b in blocks[:k]):
                    duplicate += 1
    print('端点总数',len(points),'通过的长度、首个完整段起点及端点数',
          [(k,len(v)) for k,v in phases.items()])
    bound = phases[12,1]
    print('每小时分组下的必要平移界',float(min(bound)/1844),float(max(bound)/1844))
    print('其中至少两个小时能用相同次序的端点数',duplicate)
    return phases,duplicate

if __name__=='__main__':
    # 这里的蓝线源序号仅由先前的蓝线检验给出。
    ix = 2792+np.flatnonzero(abs(z[2792:])<.2)[:72]
    data = [F(float(v)) for v in z[ix]]
    B = [F('.84')+F('.05')*q for q in data]
    T = [F(f'{1.215+.16*z[j]:.5g}') for j in ix]
    for values in [B,[F('.84')+(t-F('1.215'))/F('3.2') for t in T]]:
        phases,duplicate = solve(values)
        assert set(phases)=={(12,1)} and duplicate==0
    print("中心门槛放宽到 90，仅用蓝线原数核对最短长度")
    wider,_ = solve(B,90)
    assert set(wider)=={(12,1)}
