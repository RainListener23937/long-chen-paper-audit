"""图8的独立网格检查，直接读取[5]第591页原始PDF中两个子对象的路径。
python review_grid.py [核心论文包目录] [输出目录]
"""
from fractions import Fraction as F
from pathlib import Path
import sys
import math
import re
import csv
import numpy as np
from pypdf import PdfReader

SOURCE=Path(sys.argv[1]) if len(sys.argv)>1 else Path('核心论文包')
OUT=Path(sys.argv[2]) if len(sys.argv)>2 else Path.cwd()
OUT.mkdir(parents=True,exist_ok=True)
PDF=PdfReader(next(SOURCE.glob('文献5_*.pdf')))
OBJ=PDF.pages[12]['/Resources']['/XObject']
SIZES=['16KB','32KB','64KB','128KB','256KB','512KB','1MB','2MB','4MB','8MB','16MB']
TICKS=[]

def save(name,heads,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(heads.split())
        for row in rows:
            w.writerow([round(float(x),7) if isinstance(x,(float,F)) else x for x in row])

def grid(fig,top):
    s=OBJ[fig].get_object().get_data().decode('ascii')
    # 纵轴刻度线从左向右，两种长度分别对应大刻度和小刻度。
    xy=np.array(re.findall(r'^([\d.]+) -([\d.]+) m\n([\d.]+) -([\d.]+) l\nS Q',s,re.M),float)
    x0,y0,x1,y1=xy.T
    ticks=y0[(abs(y0-y1)<.001)&(x0<540)&(x1>x0)&(x1<560)]
    assert len(ticks)==1+top//1000
    # 由所有折线段纵坐标的单格差（约 1.04 个内部单位）反推轴高。
    paths=re.findall(r'q 0.999999 0 0 -1 0 0 cm\n([\d. ml\n-]+)S Q',s)
    deltas=[]
    for p in paths:
        yy=np.array(re.findall(r'-([\d.]+) [ml]',p),float)
        if len(yy)<6:continue
        deltas.extend(abs(np.diff(yy)))
    small=np.array([t for t in deltas if .9<t<1.1])
    H=ticks[-1]-ticks[0]
    # 固定初步格距后对全部格数做最小二乘修正。
    step=small.mean()
    for _ in range(3):
        pos=np.array(re.findall(r' -([\d.]+) [ml]',s),float)
        n=np.rint((pos-ticks[0])/step)
        step=np.sum(n*(pos-ticks[0]))/np.sum(n*n)
    total=round(H/step)
    assert total==1615,(total,step)
    observed=(ticks-ticks[0])*total/H
    nominal=np.linspace(0,total,len(ticks))
    # 半格处整对落向较小编号
    expected=np.ceil(nominal-.5).astype(int)
    assert np.all(np.rint(observed)==expected)
    for i,(raw,v,n) in enumerate(zip(ticks,observed,expected)):
        TICKS.append([fig,i*1000,raw,nominal[i],v,n,v-n])
    # 方块取填充矩形的纵向中心。圆取填充贝塞尔路径在右极点的纵值。
    body=s.split('1 1 1 rg')[0]
    rect=np.array(re.findall(r'^([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re f$',body,re.M),float)
    red=np.array(re.findall(r'^([\d.]+) ([\d.]+) m\n[\d. ]+ c$',body,re.M),float)
    assert len(red)==len(rect)==11
    markers=np.array([rect[:,1]+rect[:,3]/2,red[:,1]])
    coords=(markers-ticks[0])*total/H
    print(fig,'单格间距估计',step,'轴高格数',H/step,'标记相对最近格的最大偏离',np.max(abs(coords-np.rint(coords))))
    print('格号',np.rint(coords).astype(int))
    assert np.max(abs(coords-np.rint(coords)))<.02
    return np.rint(coords).astype(int)

def main():
    w,r=grid('/Fm74',14000),grid('/Fm75',12000)
    save('ticks28.csv','子对象 刻度_KB_s 内部纵坐标 未取整格号 估计格号 最近整数格号 与整数格号偏差',TICKS)
    rows=[]
    for m,label in enumerate(['Xen','TCCVSS']):
        for j,size in enumerate(SIZES):
            a,b=int(w[m,j]),int(r[m,j])
            x,y=F(14000*a,1615),F(12000*b,1615)
            lo,hi=max(x-F(7000,1615),y-F(6000,1615)),min(x+F(7000,1615),y+F(6000,1615))
            first,last=math.ceil(lo),math.floor(hi)
            # 检查截断而非就近舍入时，两个宽度一格的区间是否仍相交。
            low_side=min(x,y)-max(x-F(14000,1615),y-F(12000,1615))
            high_side=min(x+F(14000,1615),y+F(12000,1615))-max(x,y)
            rows.append([label,size,a,b,x,y,abs(x-y),lo,hi,first if first<=last else '',last if first<=last else '',int(low_side>0),int(high_side>0)])
            if first<=last:print(label,size,first,last)
    save('paired22.csv','组别 请求大小 写格号 读格号 写估值 读估值 绝对差 共用下限 共用上限 可行最小整数 可行最大整数 向上取整可相容 向下取整可相容',rows)
if __name__=='__main__':
    main()
