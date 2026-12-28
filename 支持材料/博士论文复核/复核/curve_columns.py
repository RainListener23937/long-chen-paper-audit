"""图 6-3、6-4 原始 JPEG 的局部坐标。从左上角起，行列从零计。
python3 curve_columns.py 论文目录 输出目录。需 pypdf、Pillow、numpy。
"""
from fractions import Fraction
from math import e
from pathlib import Path
import csv, io, sys
from PIL import Image
import numpy as np
from pypdf import PdfReader
from check_fig63 import axes

# (列号，窗口首行、末行，是否限 R>B)。两组斜率的第一列保留整个下方线身。
TIME=[(671,1655,1680,False),(984,1338,1368,True)]
WAIT=[(753,1612,1630,True),(818,1550,1560,True),(832,1537,1550,True),(897,1479,1490,True)]
MAIN=[(511,964,975,False),(550,950,965,True),(619,909,924,True),(655,877,898,True)]
NEAR=[(512,964,975,False),(550,950,965,True),(618,909,924,True),(654,877,898,True)]

def read(pdf,n):
    page=pdf.pages[n-1]
    obj,=page['/Resources']['/XObject'].get_object().values()
    stream=obj.get_object()
    assert str(stream['/Filter'])=='/DCTDecode'
    im=Image.open(io.BytesIO(stream.get_data())).convert('RGB')
    assert im.size==(1440,2036)
    rgb=np.asarray(im,dtype=np.int32)
    r,g,b=rgb.transpose(2,0,1)
    return 255000-299*r-587*g-114*b,r-b,255-rgb.mean(axis=2)

def records(data,window,cut):
    dark,red,_=data
    ans=[]
    for x,lo,hi,needred in window:
        hit=dark[lo:hi+1,x]>=cut*1000
        if needred: hit &= red[lo:hi+1,x]>0
        y=np.flatnonzero(hit)+lo
        if len(y)==0: raise ValueError((x,lo,hi,cut))
        ans.append((x,int(y[0]),int(y[-1]),'红' if needred else '全部',lo,hi,' '.join(map(str,y))))
    return ans

def gradients(pts):
    (x1,_,b1,*_),(x2,a2,_,*_),(x3,a3,_,*_),(x4,_,b4,*_)=pts
    first=Fraction(b1-a2+1,x2-x1)
    last=Fraction(a3-b4-1,x4-x3)
    return first,last,last/first

def write(folder,title,header,rows):
    with (folder/title).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)

def main(path,out):
    out.mkdir(parents=True,exist_ok=True)
    original,=path.glob('文献1_*.pdf')
    book=PdfReader(original)
    points=[];checks=[];bounds=[]
    im=read(book,89)
    p=records(im,TIME,30)
    assert [(i,j) for x,i,j,*_ in p]==[(1661,1668),(1348,1357)]
    for row in p: points.append([89,30,'图6-3',*row])
    for i in range(-1,18):
        _,scale,base=axes(im[2],i)
        ceiling=(p[0][1]-.5-base)/scale
        floor=(p[1][2]+.5-base)/scale
        assert ceiling<440 and floor>3750
        bounds.append([i,f'{base:.5f}',f'{scale:.8f}',f'{ceiling:.4f}',f'{floor:.4f}'])
    print('图6-3 近70项、近190项的宽界',440,3750,'边缘估读',bounds[0][3:])
    write(out,'图6-3两档边界.csv',['删去网格编号（-1保留全部）','纵截距','纵斜率','近70项读数上界','近190项读数下界'],bounds)
    parts=records(im,WAIT,30)
    for row in parts: points.append([89,30,'图6-3斜率',*row])
    for c in range(20,41):
        (x1,l1,_,*_),(x2,_,h2,*_),(x3,_,h3,*_),(x4,l4,_,*_)=records(im,WAIT,c)
        assert x2-x1==x4-x3==65
        early,late=l1-h2-1,h3-l4+1
        assert early>late
        if c in (20,30,40): print('图6-3 两段红线下降行数的下界和上界',c,early,late)
    im=read(book,90)
    for which,win,cut in [('主列',MAIN,30),('邻列',NEAR,15)]:
        rows=records(im,win,cut)
        for row in rows: points.append([90,cut,which,*row])
        print(which,[p[:3] for p in rows],gradients(rows))
        for c in range(15,41):
            first,last,ratio=gradients(records(im,win,c))
            if which=='邻列': assert ratio>e
            if which=='主列' and c==30: assert ratio==Fraction(143,48)
            checks.append([which,c,str(first),str(last),str(ratio),f'{float(ratio):.8f}'])
    write(out,'两图局部笔画.csv',['PDF页','亮度差下限','组','列号','首行','末行','颜色条件','检索起行','检索末行','所有命中行'],points)
    write(out,'图6-4斜率复核.csv',['组','亮度差下限','前斜率上界','后斜率下界','斜率比下界','斜率比下界小数'],checks)
if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))

