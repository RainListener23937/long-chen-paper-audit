"""核对两种小数表。给出前六个蓝分，人为按公式生成后六个红分，检查可见标记和整条线。"""
import sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from logic import line, save
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'标记复核'))
from markers64 import axes, INTEGER, N, legend, offsets, read, read_edges


def run(src,out):
    _,rgb,Y,D=read(src)
    cal=axes(rgb)[0]
    z=read_edges(Y)[0]
    leg=legend(Y)
    cases=[('整数表',None,None),
           ('一位小数',(76,F(938,10),F(1,10)),[111,318,649,981,1361,1730]),
           ('前四对最小最大式',(F(6479,86),F(4028,43),F(5,43)),[1110,3171,6498,9810,13588,17286])]
    xx=cal[0]+cal[1]*N
    cols=np.arange(int(np.ceil(xx[0])),int(np.ceil(xx[-1])))
    assert len(cols)==488
    summary=[];tables=[]
    for label,coef,b in cases:
        table=INTEGER.astype(float)
        if coef:
            L=[F(v,10 if label=='一位小数' else 100) for v in b]
            R=[line(coef,i)-2*v for i,v in enumerate(L)]
            table[2,:6]=list(map(float,L))
            table[1,2:]=list(map(float,R))
            assert np.max(abs(table-INTEGER))<.5
            for i,(l,r) in enumerate(zip(L,R)):
                assert r+2*l==line(coef,i)
                tables.append([label,i,N[i],N[i+2],l,r,float(l),float(r)])
        # 定标和原图边缘均与 tolerance64 一致。每个颜色只用亮度检验，不补读被遮挡的点。
        pos=cal[2]-cal[3]*np.array([np.interp(cols,xx,L) for L in table[1:]])
        y=np.rint(pos).astype(int)
        slack=.5-abs(pos-y).max()
        assert slack>1e-9
        if not coef:
            baseline=y
        over=offsets(z,leg,table,cal)
        bright=D[y,cols]
        assert bright.min()>=50 and over[:,1].max()<.35
        print(label,bright.min(1),over[:,1].max(),(y!=baseline).sum(1),slack)
        summary.append([label,*bright.min(1),*over[:,1],*(y!=baseline).sum(1),slack])
    out.mkdir(parents=True,exist_ok=True)
    save(out/'原图小数构造.csv','公式 i 蓝请求数 红请求数 蓝分精确值 红分精确值 蓝分近似值 红分近似值',tables)
    save(out/'原图小数核对.csv','公式 红最低亮度差 蓝最低亮度差 黑标记误差 红标记误差 蓝标记误差 红线最近行改变列数 蓝线最近行改变列数 离半像素最小余量',summary)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('请勿关闭断言')
    run(Path(sys.argv[1]) if len(sys.argv)>1 else HERE.parents[4]/'论文与专利',
        Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'读数')

