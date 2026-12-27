"""图 6-4 精确等差所需的最小边缘容差。直接验算上下界，不需要优化器。
python3 -B tolerance64.py 论文目录或文献1原件 输出目录
与 markers64.py 同目录，依赖 NumPy、Pillow、pypdf。
"""
from fractions import Fraction as Q
from pathlib import Path
import sys
import numpy as np

from markers64 import INTEGER,N,axes,read,read_edges,legend,offsets,write

# 各组依次为蓝底约束和连线约束。下标照八个请求数从 0 起计。
# 每条约束最后的 -1 表示下界，1 表示上界。线号 1、2 是红、蓝。
BOUNDS = {
    40: ([(0,-1),(1,-1),(2,1),(4,-1)],
         [(1,2,658,-1),(1,3,764,1),(1,6,913,-1),(1,6,975,1)]),
    45: ([(0,-1),(1,-1),(2,1),(4,-1)],
         [(1,2,651,-1),(1,3,746,1),(1,4,813,1),(1,5,888,-1)]),
    50: ([(0,-1),(2,1)],
         [(1,2,617,-1),(1,2,644,-1),(1,3,760,1),(1,5,893,-1),
          (2,2,618,1),(2,3,739,-1),(2,3,758,-1)])}

# 上界的构造。前两项是等差数列的起点和步长，后六项是前六个蓝色纵坐标。
# 为了让所有列远离四舍五入的恰好半行而保留数位，非声称原图有这些有效位。
TRIALS = {
    40: '81.0020130224 94.0438414809 11.3623653687 32.3859609548 64.7621596179 98.0864891349 136.4039247845 173.3308052266',
    45: '80.9813877208 94.0236328840 11.3549658018 32.3785613879 64.6932181638 98.1420551388 136.3965252176 173.2298208564',
    50: '81.0873766828 93.9643915049 11.4766065247 32.3799872979 64.6595068156 97.9854430697 136.4173808022 173.1537336829'}

def q(v):
    return Q(str(v))

def solve(M,b):
    # 系数都按显示的小数转为有理数。逐行消元后再对原方程验算。
    A = np.c_[M,b]
    for j in range(M.shape[1]):
        i = next(i for i in range(j,len(A)) if A[i,j])
        A[[j,i]] = A[[i,j]]
        A[j] = A[j]/A[j,j]
        for i in range(len(A)):
            if i!=j and A[i,j]:
                A[i] -= A[j]*A[i,j]
    w = A[:M.shape[1],-1]
    assert np.array_equal(M@w,b)
    return w

def bound(dark,z,cal,level,rad):
    # 未知量依次为后六个红中心行、前六个蓝中心行、共同的蓝底偏移和边缘容差 e。
    I = np.array([[Q(int(i==j)) for j in range(14)] for i in range(14)],dtype=object)
    a,b,xref,pitch = map(q,cal)
    x = [a+b*int(n) for n in N]
    A,B,names = [],[],[]
    bases,lines = BOUNDS[level]
    for j,sign in bases:
        A.append(sign*(I[6+j]+I[12])-I[13])
        B.append(sign*q(z[4,j]))
        names.append((f'蓝底{N[j]}',sign))
    for k,j,col,sign in lines:
        w = (Q(col)-x[j])/(x[j+1]-x[j])
        assert 0<w<1
        r0 = xref-pitch*((1-w)*int(INTEGER[k,j])+w*int(INTEGER[k,j+1]))
        # 若真折点分值在整数表上下 rad 分，线段在任意固定列的分数也在此范围。
        rr = [r for r in np.flatnonzero(dark[:,col]>=level)
              if abs(Q(int(r))-r0)<=pitch*rad+Q(1,2)]
        r = min(rr) if sign<0 else max(rr)
        m = j-2 if k==1 else 6+j
        A.append(sign*((1-w)*I[m]+w*I[m+1]))
        B.append(sign*Q(int(r))+Q(1,2))
        names.append((('红' if k==1 else '蓝')+f'第{col}列第{r}行',sign))
    p = len(A)
    for j,r in enumerate(np.diff(I[:6]+2*I[6:12],n=2,axis=0)):
        A.append(r)
        B.append(Q(0))
        names.append((f'等差二阶差分{j}',0))
    # 上界乘数非负，等式乘数任意，线性组合恰好等于 -e。
    w = solve(np.array(A).T,-I[13])
    assert min(w[:p])>=0
    rows = [[level,*label,float(v),float(t)] for label,v,t in zip(names,B,w)]
    return -sum(w*np.array(B)),rows

def trace(tab,cal,dark):
    # 逐列按整数表和等差例的实数行号就近取整。额外检查没有半行取整争议。
    a,b,y0,pitch = cal
    xx = a+b*N
    cols = np.arange(int(np.ceil(xx[0])),int(np.ceil(xx[-1])))
    assert len(cols)==488
    p = np.array([np.interp(cols,xx,line) for line in tab[1:]])
    yy = y0-pitch*p
    r = np.rint(yy).astype(int)
    assert np.min(.5-abs(yy-r))>1e-9
    return dark[r,cols].min(1)

def witness(level):
    a,b,*L = map(Q,TRIALS[level].split())
    F = [a+b*j-2*l for j,l in enumerate(L)]
    table = INTEGER.astype(float)
    table[1,2:] = list(map(float,F))
    table[2,:6] = list(map(float,L))
    assert np.max(abs(table-INTEGER))<.5
    return table

def run(path,out):
    out.mkdir(parents=True,exist_ok=True)
    _,rgb,Y,D = read(path)
    cal = axes(rgb)[0]
    z = read_edges(Y)[0]
    leg = legend(Y)
    print('整数表示例各线最小 D',trace(INTEGER,cal,D),'最大边缘误差',offsets(z,leg,INTEGER,cal)[:,1].max())
    summary,weights = [],[]
    for level in BOUNDS:
        lo,record = bound(D,z,cal,level,Q(2))
        assert lo==bound(D,z,cal,level,Q(1,2))[0]
        tab = witness(level)
        vals = trace(tab,cal,D)
        upper = offsets(z,leg,tab,cal)[:,1].max()
        assert min(vals)>=level and 0<upper-float(lo)<.000012
        print('门限',level,'容差下界、上界',round(float(lo),10),round(upper,10),'两线最低 D',vals)
        summary.append([level,round(float(lo),10),round(upper,10),*vals,*TRIALS[level].split()])
        weights.extend(record)
    write(out,'图6-4精确等差误差界.csv',['门限','下界','上界','红最低D','蓝最低D','起点','步长',
          *[f'蓝{n}' for n in N[:6]]],summary)
    write(out,'图6-4误差界乘数.csv',['门限','约束','下界为负号且等式记零','已转上界的右端','乘数'],weights)

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
