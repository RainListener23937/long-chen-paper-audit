"""从原 PDF 物理页 90 读少量线身，夹住图 6-4 对应纵值。
用法  python3 -B reads.py 论文目录或文献1原件
脚本只读取原件。各处固定列和取色范围见代码。
"""
from io import BytesIO
from pathlib import Path
import sys
import numpy as np
import pypdf
from PIL import Image


def load(path):
    if path.is_dir():
        files=list(path.glob('文献1_*.pdf'))
        if len(files)!=1:
            raise ValueError('请给出唯一的文献 1 原件')
        path=files[0]
    pg=pypdf.PdfReader(path).pages[89]
    item=next(iter(pg['/Resources']['/XObject'].get_object().values())).get_object()
    im=Image.open(BytesIO(item.get_data())).convert('RGB')
    assert im.size==(1440,2036)
    rgb=np.asarray(im,dtype=np.int32)
    r,g,b=rgb.transpose(2,0,1)
    return 255-rgb.mean(axis=2),(255000-299*r-587*g-114*b)/1000,r-b


def axes(gray,omit=-1):
    def line(s,u,seeds,first):
        z=[]
        for seed in seeds:
            i=np.flatnonzero(abs(np.arange(len(s))-seed)<=2)
            z.append(np.average(i,weights=(s[i]-10).clip(0)))
        keep=(np.arange(len(u))+first!=omit)
        return np.polyfit(u[keep],np.asarray(z)[keep],1)
    u,v=20*np.arange(10),50*np.arange(7)
    sx,bx=line(np.median(gray[710:976],axis=0),u,477.3+2.668*u,0)
    sy,by=line(np.median(gray[:,665:1004],axis=1),v,985.3-51.12*v/50,10)
    return sx,bx,sy,by


def evaluate(path):
    gray,d,c=load(path)
    def rows(x,a,b,hue=0):
        z=np.arange(a,b+1)
        mask=d[z,x]>=level
        if hue:mask&=(hue*c[z,x]>0)
        ret=z[mask]
        assert len(ret)>0,(x,a,b,hue,level)
        return x,ret.tolist()
    def limit(axis,count,lower,left,right,dx):
        sx,bx,sy,by=axis
        x,y=left
        u,v=right
        # 仅用目标右侧的两个列点。行号向下，外扩半行。
        row=max(y)+.5 if lower else min(y)-.5
        far=min(v)-.5 if lower else max(v)+.5
        assert row>far
        sign=-1 if lower else 1
        target=bx+sx*count+sign*dx
        assert target<x<u
        h=row+(x-target)*(row-far)/(u-x)
        return (by+sign*dx-h)/(-sy)
    for level in [40,15]:
        if level==40:
            left,right=rows(510,965,980),rows(548,945,965,-1)
            a,b=rows(925,659,675),rows(978,643,657)
        else:
            left,right=rows(505,965,980),rows(546,945,965,-1)
            a,b=rows(932,655,672),rows(976,643,657)
        sets=[
            ('L7',7,False,left,right),
            ('F30',30,False,rows(565,945,958,1),rows(602,922,933,1)),
            ('L30',30,False,rows(565,945,958,-1),rows(600,920,933,-1)),
            ('Q30',30,True,rows(564,895,915),rows(604,870,879)),
            ('Q160',160,True,a,b)]
        axes_list=[axes(gray,i)for i in range(-1,17)]
        print('亮度差下限',level)
        for label,count,lower,l,r in sets:
            v=limit(axes_list[0],count,lower,l,r,0)
            u=limit(axes_list[0],count,lower,l,r,.2)
            omit=(min if lower else max)(limit(ax,count,lower,l,r,0)for ax in axes_list[1:])
            print(label,l,r,'常规定标、原点与目标各扰动 0.2 像素、逐一删刻度最不利',*(round(z,6)for z in (v,u,omit)))

if __name__=='__main__':
    evaluate(Path(sys.argv[1]))
