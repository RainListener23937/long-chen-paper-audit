"""图 6-3 四档三线的共同等距刻度。python3 -B joint_grid.py 论文目录 输出目录。
用原始 JPEG，网格位置与 check_fig63 一致，半像素外界与 continuous 一致。
先查红蓝共同的起点和步长，允许实数。再把一步分成 q 个等份，逐列核对黑线。
"""
from pathlib import Path
import sys
from itertools import product
from math import ceil,floor
import numpy as np
from pypdf import PdfReader
from curve_columns import read,write
from continuous import narrow,coefficients,restrict,F,decimal,K
from check_fig63 import axes, sample, segments, edges

LABELS=['FCFS','LCFS','QoSbased']
CODES=np.array([[4,40,72,128],[0,32,64,116],[-4,9,28,53]])
ALT=CODES/4
EXAMPLE=654+25*CODES

def masks(d,c,level):
    # 黑线位于第 1500 至 1664 行的宽带中，排除横轴、图例和无关文字。
    rows=np.arange(len(d))[:,None]
    return [(d>=level)&hue for hue in (c>0,c<0,(abs(c)<=5)&(rows>=1500)&(rows<1665))]

def integer_traces(mask,ax):
    A,B,C=[edges(mask,s) for s in segments(ax)]
    return np.array([(a,b,c,d) for a in A for b in A[a] for c in B.get(b,()) for d in C.get(c,())],int)

def integer_grid(traces):
    """列出每个整数步长下，各组内四个数彼此同余的所有余数。"""
    steps=[]
    for arr in traces:
        gcds=np.gcd.reduce(np.diff(arr,axis=1),axis=1)
        rset={}
        distinct=set(map(int,np.unique(gcds)))
        for h in range(1,int(max(gcds))+1):
            if not any(int(g)%h==0 for g in distinct):continue
            indices=(gcds%h==0)
            rset[h]=set(map(int,arr[indices,0]%h))
        steps.append(rset)
    rows=[]
    for h in sorted(set.intersection(*(set(p) for p in steps))):
        residues=set.intersection(*(p[h] for p in steps))
        for a in sorted(residues):
            sets=[arr[np.all((arr-a)%h==0,axis=1)] for arr in traces]
            if h==25:
                assert a==4
                for s,v in zip(sets,EXAMPLE):
                    assert len(s)==1 and np.array_equal(s[0],v)
            rows.append([h,a,*map(len,sets),*[','.join(map(str,s[0])) for s in sets]])
    return rows

def rational_grid(ax,flags,limit=6):
    # 仿射坐标 W=-2*K*行号。每列允许的 W 区间均向外取整。
    a,b,U,scale=narrow(flags[0],ax,0)
    c,e,V,_=narrow(flags[1],ax,4)
    y,z,P,_=narrow(flags[2],ax,8)
    for k,L,H in coefficients(a+c,b+e,scale):
        band=restrict(k,L,H,U+V)
        if not band:continue
        L,H,_=band
        assert k==[1,10,18,32,0,8,16,29]
        for q in range(1,limit+1):
            # 蓝线首点对应系数零。黑线每点与其差，除以 h/q，就得到整数系数的搜索区间。
            possibilities=[]
            for lo,hi in zip(y,z):
                first=ceil(min(F(q*(lo-e[0]),w) for w in [L,H]))
                last=floor(max(F(q*(hi-c[0]),w) for w in [L,H]))
                possibilities.append(range(first,last+1))
            for j in product(*possibilities):
                codes=[v*q for v in k]+list(j)
                common=restrict(codes,L/q,H/q,U+V+P)
                if not common: continue
                lower,upper,_=common
                unit=(lower+upper)/2
                l=max(F(u)-F(v*codes[i]+w*codes[i+1],v+w)*unit for i,x,v,w,u,h,_ in U+V+P)
                h=min(F(u)-F(v*codes[i]+w*codes[i+1],v+w)*unit for i,x,v,w,r,u,_ in U+V+P)
                assert h>=l
                start=float(((l+h)/2+2*K*F(float(ax[-1])))/scale)
                step=float(unit/scale)
                values=(start+step*np.array(codes)).reshape(3,4)
                hits=[int(mask[sample(ax,v)].sum()) for mask,v in zip(flags,values)]
                assert sum(hits)==720
                yield [q,' '.join(map(str,j)),decimal(lower*q/scale,floor),
                       decimal(upper*q/scale,ceil),f'{start:.10f}',f'{step*q:.10f}',*hits]


def main(src,out):
    out.mkdir(parents=True,exist_ok=True)
    pdf,=src.glob('文献1_*.pdf')
    dark,c,g=read(PdfReader(pdf),89)
    d=dark/1000
    ax=axes(g)
    flags=masks(d,c,40)
    tr=[integer_traces(m,ax) for m in flags]
    print('四元组数',list(map(len,tr)))
    rows=integer_grid(tr)
    print('至少20的整数共同步长',sorted(set(r[0] for r in rows if r[0]>=20)))
    write(out,'三线整数共同步长.csv',['步长','余数','红线解数','蓝线解数','黑线解数','红线首例','蓝线首例','黑线首例'],rows)
    detail=[]
    for name,v,mask in zip(LABELS,EXAMPLE,flags):
        y,x=sample(ax,v)
        assert mask[y,x].all()
        print(name,v,'最小亮度差',d[y,x].min(),'红蓝色差极值',c[y,x].min(),c[y,x].max())
        for i,j in zip(y,x):
            detail.append([name,int(j),int(i),d[i,j],int(c[i,j]),int(mask[i,j])])
    write(out,'三线720处.csv',['曲线','列','行','亮度差','红减蓝','符合'],detail)
    cal=[]
    for start,step in [(654,100),(654,100.08),(653.64,100.05)]:
        for omit in range(-1,18):
            frame=axes(g,omit)
            ok=[int(mask[sample(frame,v)].sum()) for mask,v in zip(flags,start+step*ALT)]
            cal.append([start,step,omit,*ok,sum(ok)])
        print('删单条网格后全部通过次数',start,step,sum(row[-1]==720 for row in cal[-18:]))
    write(out,'三线定标检查.csv',['蓝线起点','步长','省略网格（-1为全用）',*LABELS,'合计'],cal)
    joint=[]
    for level in (40,45,50):
        slots=list(rational_grid(ax,masks(d,c,level)))
        joint.extend([[level,*s] for s in slots])
        print('门限与最少等分数',level,min(r[0] for r in slots))
    write(out,'三线实数共同刻度.csv',
          ['亮度差门限','等分数','黑线系数','步长下界向下取整','步长上界向上取整',
           '示例蓝线起点','示例红蓝步长','红线命中','蓝线命中','黑线命中'],joint)

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))

