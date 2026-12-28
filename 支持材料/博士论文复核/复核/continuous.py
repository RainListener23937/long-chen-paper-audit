"""博士论文图 6-3 末四档。检验实数步长 h>=60 的共同等差数列。
用法  python3 continuous.py 论文目录或文献1的PDF [输出目录]
与 check_fig63.py 放在同一目录。读图、网格和颜色判据与之相同。
固定标定后的横纵轴系数，用有理数推导外界。临界半像素两侧均纳入，不断言端点取到。
"""
import csv
from fractions import Fraction as F
from math import ceil, floor, lcm
from pathlib import Path
import sys
import numpy as np
from check_fig63 import image, axes, sample

K = 1000
HMIN = 60

def narrow(ok,ax,offset):
    # W = -2K × 屏幕行号，随纵值增加。一个像素行 r 对应 [-2Kr-K,-2Kr+K]。
    xx,sy,by = ax
    X = [F(float(x)) for x in xx]
    scale,origin = -2*K*F(float(sy)), -2*K*F(float(by))
    lo,hi = [floor(origin)]*4,[ceil(origin+4000*scale)]*4
    data = []
    for j in range(3):
        for x in range(ceil(X[j]),ceil(X[j+1])):
            t = (x-X[j])/(X[j+1]-X[j])
            n,d = t.numerator,t.denominator
            ys = np.flatnonzero(ok[:,x]).tolist()
            data.append((j,x,d-n,n,ys))

    # 每一列的高度为 (m*W_j + n*W_{j+1})/(m+n)。
    # 从 [0,4000] 出发，剔除不相交的像素区间，用保留区间反推两端，始终向外取整。
    while True:
        before = lo+hi
        constraints = []
        for j,x,m,n,ys in data:
            d = m+n
            lower,upper = m*lo[j]+n*lo[j+1],m*hi[j]+n*hi[j+1]
            keep = [r for r in ys if (-2*r-1)*K*d <= upper and (-2*r+1)*K*d >= lower]
            if not keep:
                raise ValueError(f'第 {x} 列无可行像素')
            a,b = (-2*keep[-1]-1)*K,(-2*keep[0]+1)*K
            lo[j]   = max(lo[j],   (a*d-n*hi[j+1])//m)
            hi[j]   = min(hi[j],  -((n*lo[j+1]-b*d)//m))
            lo[j+1] = max(lo[j+1], (a*d-m*hi[j])//n)
            hi[j+1] = min(hi[j+1],-((m*lo[j]-b*d)//n))
            constraints.append((offset+j,x,m,n,a,b,len(keep)))
        if lo+hi == before:
            break
    for _,x,_,_,a,b,count in constraints:
        if b-a != 2*K*count:
            raise ValueError(f'第 {x} 列剩下不相邻的像素，需拆分区间')
    return lo,hi,constraints,scale

def coefficients(lo,hi,scale):
    # 各端点区间互不相交，按真实纵值升序令最小系数为 0。
    # 逐一枚举整数系数。对任意先前位置 i，(k_j-k_i)*scale*h 必须落在
    # [lo_j-hi_i, hi_j-lo_i]，所有位置同时收紧允许步长。
    order = sorted(range(8),key=lo.__getitem__)
    if any(hi[i] >= lo[j] for i,j in zip(order,order[1:])):
        raise ValueError('端点范围有重叠')
    def extend(k,L,U):
        if len(k)==8:
            yield [k[order.index(i)] for i in range(8)],L,U
            return
        j = order[len(k)]
        for z in range(k[-1]+1, 1+floor((hi[j]-lo[order[0]])/L)):
            l,u = L,U
            for i,prev in zip(order,k):
                l = max(l,F(lo[j]-hi[i],z-prev))
                u = min(u,F(hi[j]-lo[i],z-prev))
            if l<=u:
                yield from extend(k+[z],l,u)
    yield from extend([0],HMIN*scale,4000*scale)

def restrict(k,L,U,columns):
    # 每列要求 a_i <= B + c_i*scale*h <= b_i。消去共同起点 B。
    # 若 c_i > c_j，则 (a_i-b_j)/(c_i-c_j) <= scale*h <= (b_i-a_j)/(c_i-c_j)。
    data = [(F(m*k[j]+n*k[j+1],m+n),a,b,('红' if j<4 else '蓝')+str(x))
            for j,x,m,n,a,b,_ in columns]
    # 将系数化到同一分母后作整数交叉乘，保持精确。
    den = lcm(*(c.denominator for c,_,_,_ in data))
    data = sorted((int(c*den),a,b,p) for c,a,b,p in data)
    who = ['端点区间','端点区间']
    for i,(ci,ai,bi,pi) in enumerate(data):
        for cj,aj,bj,pj in data[:i]:
            gap = ci-cj
            if gap == 0:
                if ai>bj or aj>bi:
                    return None
                continue
            if (ai-bj)*den*L.denominator > gap*L.numerator:
                L = F((ai-bj)*den,gap)
                who[0] = pi+' / '+pj
            if (bi-aj)*den*U.denominator < gap*U.numerator:
                U = F((bi-aj)*den,gap)
                who[1] = pi+' / '+pj
        if L>U:
            return None
    return L,U,who

def decimal(x,rounding):
    q = rounding(x*10**8)
    return f'{q//10**8}.{q%10**8:08d}'

def main(path,out):
    gray,D,C = image(path)
    ax = axes(gray)
    rows = []
    for d in (30,35,40,45,50):
        ok = [(D>=d)&(C>0),(D>=d)&(C<0)]
        a,b,R,scale = narrow(ok[0],ax,0)
        c,e,B,_ = narrow(ok[1],ax,4)
        found = 0
        for k,L,U in coefficients(a+c,b+e,scale):
            result = restrict(k,L,U,R+B)
            if result is None:
                continue
            L,U,who = result
            # 另用最近像素逐一验证两组示例，均固定起点 655。
            hits = []
            for step in (100,99.93):
                hits.append(sum(int(mask[sample(ax,655+step*np.array(v))].sum())
                                for mask,v in zip(ok,(k[:4],k[4:]))))
            row = [d,HMIN,' '.join(map(str,k[:4])),' '.join(map(str,k[4:])),
                   decimal(L/scale,floor),decimal(U/scale,ceil),*who,*hits]
            print(*row)
            rows.append(row)
            found += 1
        if not found:
            print(d,'没有符合条件的步长')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'图6-3连续共同步长.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['亮度差下限','搜索步长下限','FCFS整数系数','LCFS整数系数',
                    '实数步长下界向下取整','实数步长上界向上取整','下界约束列','上界约束列',
                    '起点655步长100通过数共480','起点655步长99.93通过数共480'])
        w.writerows(rows)

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else Path('.'))
