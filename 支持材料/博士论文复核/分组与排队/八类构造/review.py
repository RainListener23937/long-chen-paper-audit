"""独立核对共同表及首段变化。在本目录运行 python3 review.py compact所在目录 论文目录。"""
import csv,io,sys
from pathlib import Path
from fractions import Fraction as F
from math import ceil
from decimal import Decimal as D,getcontext
import numpy as np
from PIL import Image
import pypdf

getcontext().prec=85
def dec(x):
    return D(x.numerator)/D(x.denominator)
def rows(path):
    with open(path,encoding='utf-8-sig') as f:return list(csv.reader(f))[1:]
def ordinate(seq,tick,near):
    obs=[]
    for x,z in zip(tick,near):
        y=[(i,max(0,int(seq[i])-60)) for i in range(ceil(z-2),int(z+2)+1)]
        obs.append((int(x),F(sum(i*a for i,a in y),sum(a for i,a in y))))
    n=len(obs)
    tx=sum(x for x,_ in obs)
    ty=sum(y for _,y in obs)
    slope=F(n*sum(x*y for x,y in obs)-tx*ty,n*sum(x**2 for x,_ in obs)-tx**2)
    return dec(slope),dec((ty-slope*tx)/n)
def get_grid(book,page):
    raw,=book.pages[page-1]['/Resources']['/XObject'].get_object().values()
    assert str(raw.get_object()['/Filter'])=='/DCTDecode'
    im=np.array(Image.open(io.BytesIO(raw.get_object().get_data())).convert('RGB'),dtype=int)
    assert im.shape==(2036,1440,3)
    sig=1530-im.sum(axis=2)*2
    r,g,b=im.transpose(2,0,1)
    l=255000-299*r-587*g-114*b
    if page==89:
        x,y,h,k,v,lo,hi=477.8,1697.8,44.9,8,500,1410,1692
    else:
        x,y,h,k,v,lo,hi=477.3,985.3,51.12,7,50,710,976
    sx,bx=ordinate(np.median(sig[lo:hi],axis=0),range(0,200,20),[x+t*2.668 for t in range(0,200,20)])
    sy,by=ordinate(np.median(sig[:,665:1004],axis=1),range(0,k*v,v),[y-i*h for i in range(k)])
    print('grid',page,*[str(z)[:18] for z in (sx,bx,sy,by)])
    return l,r-b,sx,bx,sy,by

def schedule(seq,types,target,lag,branch):
    todo={x:[j for j,c in enumerate(seq) if c==x] for x in set(seq)}
    choices=[]
    a=D('1e-5')
    t=cost=score=D(0)
    assert a*(len(seq)-1)<types[seq[0]][0]
    while todo:
        if target==2 and len(choices)==1:
            t+=lag
        def sat(x,j):
            p,d=types[x]
            r=(t-j*a)/d
            if not branch:return (-r).exp()
            if r<=1:return (-D('0.99999')*r).exp()
            return D('0.99999')*(-r).exp()
        if not choices:c=seq[0]
        elif target==0:c=min(todo,key=lambda c:todo[c][0])
        elif target==1:c=max(todo,key=lambda c:todo[c][-1])
        else:
            z=sorted(((sat(c,js[-1])/types[c][0],c) for c,js in todo.items()),reverse=True)
            if len(z)>1:assert z[0][0]>z[1][0]
            c=z[0][1]
        j=todo[c].pop(-1 if choices and target else 0)
        if not todo[c]:del todo[c]
        assert j*a<=t
        score+=sat(c,j)
        cost+=t+types[c][0]-j*a
        choices.append(j)
        t+=types[c][0]
    return tuple(choices),cost,11*score

def check(grid,values,q,method):
    l,h,sx,bx,sy,by=grid[q]
    cnt=(7,30,70,100,130,160,190) if q==89 else (7,30,50,70,110,130,160,190)
    XX=[sx*n+bx for n in cnt]
    YY=[sy*values[n,method][q-88]+by for n in cnt]
    C=list(range(ceil(XX[0]),ceil(XX[-1])))
    assert C==list(range(*( (497,985) if q==89 else (496,984) )))
    ys=[]
    gap=1
    dark=255000
    for x in C:
        i=sum(s<x for s in XX)
        y=(YY[i-1]*(XX[i]-x)+YY[i]*(D(x)-XX[i-1]))/(XX[i]-XX[i-1])
        j=int(y+D('0.5'))
        gap=min(gap,D('.5')-abs(j-y))
        assert l[j,x]>=(45000 if q==89 else 50000)
        dark=min(dark,l[j,x])
        if q==89 and x>=705:
            assert (h[j,x]>0,h[j,x]<0,abs(h[j,x])<=5 and 1500<=j<=1664)[method]
        ys.append(j)
    return ys,gap,dark

def main(inp,path):
    pdf,=path.glob('文献1_*.pdf')
    reader=pypdf.PdfReader(pdf)
    grid={q:get_grid(reader,q) for q in (89,90)}
    types={c:(D(p),D(d)) for c,p,d in rows(inp/'类别.csv')}
    batches={int(n):s for n,s in rows(inp/'批次.csv')}
    cols=rows(inp/'读数'/'笔画.csv')
    totals={(int(r[0]),['FCFS','LCFS','QoSbased'].index(r[1])):r for r in rows(inp/'读数'/'构造结果.csv')}
    earlier=rows(inp/'读数'/'首段次序.csv')
    assert sum(batches)==847
    for z,(e,f,t) in enumerate([(0,0,0),(-50000,-500,0),(50000,500,0),(0,0,100),(-100000,-20000,0),(100000,20000,0),(0,0,50000),(50000,500,0),(-50000,-500,0)]):
        change={'E':e,'F':f}
        if z>=7:change.update({'G':-2,'H':-1})
        cat={c:(p+change.get(c,0)*D('1e-7'),d) for c,(p,d) in types.items()}
        if z>=7:assert len(set(p for p,d in cat.values()))==8
        records={(n,i):schedule(s,cat,i,t*D('1e-7'),z>=7) for n,s in batches.items() for i in range(3)}
        gap=1
        for (n,k),(order,T,S) in records.items():
            a=totals[n,k]
            if a[6]:
                gap=min(gap,D('0.5')-abs(S-D(a[6])))
            if not z:
                assert T==D(a[2]) and abs(S-D(a[4]))<=D('5e-11')
            if z<7 and n in (7,30):
                w=earlier[2*z+(n==30)]
                assert T==D(w[5+k]) and abs(S-D(w[10+k]))<=D('5e-10')
        assert gap>0
        ys,ms,ds=zip(*(check(grid,records,q,i) for q in (89,90) for i in range(3)))
        assert min(ms)>D('1e-10')
        changed=sum(a!=int(r[3]) for a,r in zip(sum(ys,[]),cols))
        if not z:
            ref=records
            assert len(cols)==2928 and changed==0
            assert all(ys[0][j]==ys[1][j]==ys[2][j] for j in range(61))
            print('起始段在时间图的列号',497,557)
        assert all(x[0]==ref[k][0] for k,x in records.items())
        if z<7:assert changed==int(earlier[2*z][-1])
        print('情形',z,'行号改变数',changed,'最近行舍入余量',float(min(ms)),'分数舍入余量',float(gap),'亮度下界',*ds)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
