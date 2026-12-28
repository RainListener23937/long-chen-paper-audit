"""放宽夜间选列的取色，另查 [4] 二十列五位时延。python3 -B nightloose.py 项目目录"""
from pathlib import Path
from io import BytesIO
from hashlib import sha256
import sys
import tempfile
import numpy as np
from PIL import Image
from pypdf import PdfReader
from nightcolumns import kernel,collect,normal5,samples,projection

from fractions import Fraction
from math import floor,ceil

def reverse_bound(rows,start,picture):
    # 保守覆盖，整个折线的外接矩形均算，标记按既有 5.5 像素。
    x=81+91*np.arange(start,start+24)/32
    L=max(86,floor(x[0]-91/32+5.5)+1)
    R=min(282,ceil(x[-1]+91/32-5.5)-1)
    low,high=zip(*rows)
    half=Fraction(11,2)
    I,J=np.where(picture[260:351,L:R+1]>=50)
    I+=260
    J+=L
    covered=np.zeros(I.shape,dtype=bool)
    for j,u in enumerate(x):
        covered|=(abs(J-u)<=5.5)&(I>=ceil(low[j]-half))&(I<=floor(high[j]+half))
        if j<23:
            covered|=(J>=u-2)&(J<=x[j+1]+2)&(I>=ceil(min(low[j],low[j+1])-2))&(I<=floor(max(high[j],high[j+1])+2))
    if covered.all():
        return 0
    return int(picture[I[~covered],J[~covered]].max())


def depths(root):
    paper,=(root/'论文与专利').glob('文献6_*.pdf')
    assert sha256(paper.read_bytes()).hexdigest()=='a9cabc3bb41f9d414fefb5f9772ce8f3196238718598642aeb2c744dcd8094c7'
    page=PdfReader(paper).pages[10]
    jpg=Image.open(BytesIO(page['/Resources']['/XObject']['/Im0'].get_object().get_data()))
    _,m,_,k=np.asarray(jpg,dtype=np.int32).transpose(2,0,1)
    a=255-(m*k+127)//255
    b=255-np.asarray(page.images[0].image.convert('RGB'),dtype=np.int32)[:,:,1]
    return a,b

def bounds(d,threshold):
    out=[]
    for t in range(1,73):
        x=81+91*t/32
        rows=np.flatnonzero(d[:,np.abs(np.arange(921)-x)<=1].max(axis=1)>=threshold)
        rows=rows[(260<=rows)&(rows<=350)]
        out.append((rows.min()-1,rows.max()+1))
    return np.array(out,dtype=float).T

def search(d,picture,solve,threshold=90):
    lo,hi=bounds(d,threshold)
    groups=((1,1,17,24),(25,25,39,48),(49,51,72,72))
    z=normal5(800000)
    totals=np.zeros((3,4),np.int64)
    hits=[[] for _ in groups]
    rejected=[[] for _ in groups]
    for gid in range(20):
        ts,_=samples(z,gid)
        src=np.rint(ts*100000)
        counts=np.zeros_like(totals)
        for i,(t1,t2,t3,t4) in enumerate(groups):
            l,h=lo[t1-1:t4],hi[t1-1:t4]
            nc,idxs=collect(solve,src,l,h,t2-t1,t3-t1+1)
            counts[i,:2]=[nc[-1],len(idxs)]
            for q in sorted(idxs):
                idx=np.array(q)
                y=projection(src,idx,l,h)
                assert y
                miss=reverse_bound(y,t1,picture)
                counts[i,2]+=int(miss<100)
                if miss<50:
                    counts[i,3]+=1
                    hits[i].append((gid,idx))
                else:
                    rejected[i].append(miss)
        totals+=counts
        print(gid,*counts.ravel(),flush=True)
    print('内段、24 期行号外界、反查 100、反查 50',totals,flush=True)
    print('未过反查各解漏盖的最深笔画，逐段取最小值',*[min(r) if r else None for r in rejected])
    for i,g in enumerate(hits):
        for gid,idx in g:
            print('剩余组',i+1,gid,*(idx+1),flush=True)
    if all(len(g)==1 for g in hits) and len({g[0][0] for g in hits})==1:
        q=hits[0][0][0]
        t,_=samples(z,q)
        ids=np.concatenate([g[0][1] for g in hits])
        v=t[ids[0]:ids[-1]+1]
        assert np.array_equal(ids,ids[0]+np.flatnonzero((1.183<v)&(v<1.247)))
        y=14.2+1844*(1-.84-(t[ids]-1.215)/3.2)
        assert np.all((lo<=y)&(y<=hi))
        for first,_,_,last in groups:
            values=[(Fraction(float(r)),Fraction(float(r))) for r in y[first-1:last]]
            assert reverse_bound(values,first,picture)==0
        print('三段可按已知区间和换算连续复验。')
    return hits

if __name__=='__main__':
    a,b=depths(Path(sys.argv[1]))
    with tempfile.TemporaryDirectory() as tmp:
        solve=kernel(tmp)
        search(np.maximum(a,b),np.minimum(a,b),solve)
