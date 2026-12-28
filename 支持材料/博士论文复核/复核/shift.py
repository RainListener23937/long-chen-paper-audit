"""从各列观测的蓝线位置出发，按预定差值找红线，并逆向核对。均使用零起点行列号。
用法 python3 -B shift.py 论文目录 输出目录
"""
import sys, csv
from pathlib import Path
import numpy as np
from check_fig63 import image, axes
def run(paper,out):
    out.mkdir(parents=True,exist_ok=True)
    gray,dark,colour=image(paper)
    knots,sy,by=axes(gray)
    cols=np.arange(int(np.ceil(knots[0])),int(np.ceil(knots[-1])))
    sx,bx=np.polyfit([100,130,160,190],knots,1)
    clean=(np.min(abs(cols[:,None]-knots),axis=1)>7)&(np.min(abs(cols[:,None]-bx-sx*np.arange(0,201,20)),axis=1)>3)
    delta=np.interp(cols,knots,[100,200,200,300])
    with (out/'图6-3红蓝互查.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['方向','附加平移量','列','避开标记与竖网格','起始行中心','目标行','目标亮度差','目标有向色差','命中'])
        for s,label in [(-1,'蓝查红'),(1,'红查蓝')]:
            # 行区间包住两条对照线在四个规模的图示范围，两方向取同一范围。
            region=np.arange(1310,1660)
            peak=region[np.argmax((s*colour[region]*dark[region])[:,cols],axis=0)]
            rows=peak+np.arange(-2,3)[:,None]
            w=np.maximum(0,dark[rows,cols]-8)
            assert np.all(w.sum(axis=0)>0)
            src=np.sum(rows*w,axis=0)/w.sum(axis=0)
            for offset in (-100,-50,-20,-10,-5,0,5,10,20,50,100):
                dest=np.rint(src-s*sy*(delta+offset)).astype(int)
                shade=dark[dest,cols]
                hue=-s*colour[dest,cols]
                hit=(shade>=40)&(hue>=1)
                print(label,offset,int(hit.sum()),len(cols),int(hit[clean].sum()),int(clean.sum()))
                for i,x in enumerate(cols):
                    writer.writerow([label,offset,x,int(clean[i]),round(src[i],6),dest[i],shade[i],hue[i],int(hit[i])])
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
