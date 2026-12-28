"""图 6-4。五列红线和三处蓝底消去截距与档位斜率。对每套定标做有理数核对。"""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys
import numpy as np
from logic import save
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'标记复核'))
from markers64 import axes, INTEGER, N, read, read_edges
from tolerance64 import solve

def q(x):
    return F(str(x))


def weights(cal,D):
    a,b,y,p=map(q,cal)
    xx=[a+int(n)*b for n in N]
    A=np.full((5,5),F(0),dtype=object)
    bounds=[];values=[]
    for i,(j,x,s) in enumerate([(2,617,1),(2,658,1),(3,760,-1),(4,807,-1),(5,893,1)]):
        t=(x-xx[j])/(xx[j+1]-xx[j])
        assert 0<t<1
        A[i,j-2:j]=[1-t,t]
        row=y-p*((1-t)*int(INTEGER[1,j])+t*int(INTEGER[1,j+1]))
        rs=[int(r) for r in np.flatnonzero(D[:,x]>=50) if abs(int(r)-row)<=2*p+F(1,2)]
        w=(min(rs) if s>0 else max(rs))-F(s,2)
        bounds.append(w)
        values.append([x,int(N[j]),int(N[j+1]),float(t),' '.join(map(str,rs)),s,float(w)])
    r=solve(A.T,np.array(list(map(F,[1,0,-2,0,1])),object))
    assert all(u*v[5]>0 for u,v in zip(r,values))
    return r@np.array(bounds,object),[row+[float(ri)] for row,ri in zip(values,r)]


def run(src,out):
    _,rgb,Y,D=read(src)
    out.mkdir(parents=True,exist_ok=True)
    info=[];cols=[]
    for j,cal in enumerate(axes(rgb)):
        a,proof=weights(cal,D)
        cols.extend([[j]+row for row in proof])
        for h,dx,f in product(range(3),[-1,0,1],[.4,.5,.6]):
            z=read_edges(Y,h,dx,f)[0]
            b=q(z[4,0])-2*q(z[4,2])+q(z[4,4])
            numerator=a+2*(b-4*F(35,100))
            v=numerator/(27*q(cal[3]))
            if j==0 and (h,dx,f)==(1,0,.5):
                print('主读法',float(a),float(b),float(v))
                assert v>F(5579,100000)
            info.append([j,h*2+1,dx,f,float(a),float(b),float(q(cal[3])),float(v)])
    print('设置数、下界最小及最大',len(info),min(r[-1] for r in info),max(r[-1]for r in info))
    save(out/'五列红线.csv','定标 列号 左请求数 右请求数 插值系数 亮度达标行 下界正上界负 行号限制 乘数',cols)
    save(out/'请求数差的系数.csv','定标 取样列数 平移 阈值 红组合下界 蓝底二阶差分 每分像素 下界',info)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('请勿关闭断言')
    run(Path(sys.argv[1]) if len(sys.argv)>1 else HERE.parents[4]/'论文与专利',
        Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'读数')

