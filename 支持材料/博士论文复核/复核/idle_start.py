"""图 6-4 黑线第一段是否能从全满分开始。python3 -B idle_start.py 论文目录 输出目录。"""
from pathlib import Path
from fractions import Fraction as F
import sys
import numpy as np
from first64 import read,axes,markers
from check_fig64 import table

def run(src,out):
    out.mkdir(parents=True,exist_ok=True)
    gray,d,_=read(src)
    calibrations=[axes(gray,j) for j in range(-1,17)]
    mark=[markers(d,c,t)[0][0] for c in calibrations for t in range(100,201,20)]
    assert set(mark)=={7}
    data=[]
    for threshold in range(15,51):
        pts=[]
        for x,a,b in [(503,958,968),(550,909,926)]:
            rows=np.flatnonzero(d[a:b+1,x]>=threshold)+a
            pts.append((x,int(rows[0]),int(rows[-1])))
        (x,l,h),(u,L,H)=pts
        dif=l-H-1
        assert dif>=44 and h<=965 and L>=915
        for j,(sx,bx,sy,by,_) in enumerate(calibrations,-1):
            assert bx<x-.5
            worst=l-.5+(x-.5-bx)*dif/(u-x+1)-by
            assert worst>.2
            assert (x+.5-bx)/sx<10
            data.append([j,threshold,l,h,L,H,f'{bx:.8f}',f'{by:.8f}',f'{worst:.8f}'])
    table(out,'首段与坐标原点.csv',['所删网格编号（-1为全部保留）','亮度差下限','503列首行','503列末行',
          '550列首行','550列末行','原点列','原点行','横纵各宽半像素后仍低于原点的行数下界'],data)
    print('保留所有网格',data[0],'遍历最小差',min(float(x[-1]) for x in data))
    for n in (6,8,12):
        print('机器数上限',n,'时间比上限',2-F(1,n),'两线放宽12之后剩余差',3834-(2-F(1,n))*1998)
    assert 3796*6>2036*11 and 3823*8>2009*15 and 3834*12>1998*23

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))

