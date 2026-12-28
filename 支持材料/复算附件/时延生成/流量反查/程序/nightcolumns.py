"""[6] 图 5 蓝线，按 24 期独立检索 [4] 二十列时延和固定数列。
同目录放 nightcolumns.cpp。运行
    python3 -B nightcolumns.py 项目目录
可加 --only T 限于时延，或 --only z 限于原数列。需 C++17 编译器。
"""
import argparse
from fractions import Fraction
from math import ceil,floor
import ctypes as ct
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import os
import subprocess
import tempfile

import numpy as np
from numpy.ctypeslib import ndpointer
from PIL import Image
from pypdf import PdfReader

import sys
sys.path.append(str(Path(__file__).resolve().parents[2]))
from normal5 import normal5
from replay import samples

# 各行外放不到百万分之一像素。直接输入的 T 改用 10^-5 ms 的整数格号。
EPS = 2.0**-20
# (全段首期, 内段首期, 内段末期, 全段末期)。内段两端的行号范围分离。
BLOCKS = ((1,9,24,24),(25,25,39,48),(49,51,72,72))


def centers(root):
    paper, = (root/'论文与专利').glob('文献6_*.pdf')
    assert sha256(paper.read_bytes()).hexdigest() == 'a9cabc3bb41f9d414fefb5f9772ce8f3196238718598642aeb2c744dcd8094c7'
    page = PdfReader(paper).pages[10]
    obj = page['/Resources']['/XObject']['/Im0'].get_object()
    jpg = Image.open(BytesIO(obj.get_data()))
    assert jpg.size==(921,717) and jpg.mode=='CMYK'
    _,m,_,k = np.asarray(jpg,dtype=np.int32).transpose(2,0,1)
    a = 255-(m*k+127)//255
    b = 255-np.asarray(page.images[0].image.convert('RGB'),dtype=np.int32)[:,:,1]
    d = np.minimum(a,b)
    out=[]
    for t in range(1,73):
        x=81+91*t/32
        cols=np.abs(np.arange(921)-x)<=1
        rows=np.flatnonzero(d[:,cols].max(axis=1)>=100)
        # 蓝色夜段。两端留一行，行号区间中的空白也接收。
        rows=rows[(259<=rows)&(rows<=351)]
        assert len(rows)>0 and rows.min()>260 and rows.max()<350
        out.append((rows.min()-1,rows.max()+1))
    lo,hi=np.asarray(out,dtype=float).T
    return lo,hi,d


def kernel(work):
    dll=Path(work)/'nightcolumns.so'
    src=Path(__file__).with_suffix('.cpp')
    subprocess.run([os.getenv('CXX','c++'),'-std=c++17','-O3','-fno-fast-math',
                    '-ffp-contract=off','-fPIC','-shared',str(src),'-o',str(dll)], check=True)
    api=ct.CDLL(str(dll)).sweep
    D=ndpointer(np.float64,ndim=1,flags='C_CONTIGUOUS')
    I=ndpointer(np.int32,ndim=1,flags='C_CONTIGUOUS')
    L=ndpointer(np.int64,ndim=1,flags='C_CONTIGUOUS')
    assert ct.sizeof(ct.c_long)==8
    api.argtypes=[D,ct.c_int,D,D,ct.c_int,L,I,ct.c_int]
    api.restype=None
    def solve(src,lo,hi):
        if hi[0]<lo[-1]:
            lo,hi=-hi,-lo
        k=len(lo)
        assert 3<=k<=72 and lo[0]>hi[-1]+2*EPS
        num=np.empty(5,np.int64)
        cap=20000
        while True:
            num.fill(0)
            idx=np.empty((cap,k),np.int32)
            api(src,len(src),lo-EPS,hi+EPS,k,num,idx.ravel(),cap)
            if num[-1]<=cap:
                return num,idx[:num[-1]]
            cap=int(num[-1])
    return solve


def affine(src,idx,lo,hi):
    # 每个截距区间都须与其余各区间相交。斜率正负均可。
    x=src[idx]
    d=x[:,None]-x[None,:]
    v=lo[:,None]-hi[None,:]-2*EPS
    return np.all(v[d==0]<=0) and (v[d>0]/d[d>0]).max(initial=-np.inf)<=(v[d<0]/d[d<0]).min(initial=np.inf)


def neighbors(src,j,step,a,b,L,U):
    # (L,U) 是此前已删值允许的最大区间，[a,b] 是须保留的最小区间。
    # 向一端延伸。可留可删的项分两支，必留者出现后不可越过。
    while 0<=j<len(src):
        c=src[j]
        if L<c<U:
            yield j,min(a,c),max(b,c),L,U
            if a<=c<=b:
                return
            if c<a:
                L=c
            else:
                U=c
        j+=step


def extend(src,idx,lo,hi,begin,end):
    a,b=src[idx].min(),src[idx].max()
    v=src[idx[0]:idx[-1]+1]
    # C++ 在同值时按时间排位，可能多报，这里删去同值分取的情形。
    if np.count_nonzero((a<=v)&(v<=b))!=len(idx):
        return
    L,U=v[v<a].max(initial=-np.inf),v[v>b].min(initial=np.inf)
    def visit(ids,start,stop,*bounds):
        if start==0 and stop==len(lo):
            yield ids
            return
        step=-1 if start else 1
        mid=ids[0] if start else ids[-1]
        for j,*newbounds in neighbors(src,mid+step,step,*bounds):
            new=([j]+ids) if start else (ids+[j])
            i=start-(step<0)
            e=stop+(step>0)
            if affine(src,new,lo[i:e],hi[i:e]):
                yield from visit(new,i,e,*newbounds)
    yield from visit(list(idx),begin,end,a,b,L,U)


def collect(solve,src,lo,hi,begin,end):
    counts,cores=solve(src,lo[begin:end],hi[begin:end])
    hits={tuple(ids) for idx in cores for ids in extend(src,idx,lo,hi,begin,end)}
    return counts,hits


def check(solve,z):
    # 在短列上对照真正枚举每个区间、每个起点的方法，包含同值、反号和两端延伸。
    tested=0
    for src in (np.ascontiguousarray(z[:24]),np.rint(3*z[:24])):
        vals=np.unique(src)
        ordered=[np.flatnonzero((src>=l)&(src<=r)) for l in vals for r in vals if l<=r]
        for seed in (ordered[0],ordered[len(vals)-1],ordered[len(vals)-2],ordered[-len(vals)-1]):
            if len(seed)<8:
                continue
            for begin,end in ((0,5),(1,7),(3,8)):
                for sign in (-1,1):
                    y=sign*12*src[seed[:8]]
                    if abs(y[begin]-y[end-1])<4:
                        continue
                    lo,hi=y-1,y+1
                    brute={tuple(j[i:i+8]) for j in ordered for i in range(len(j)-7)
                           if affine(src,j[i:i+8],lo,hi)}
                    _,fast=collect(solve,src,lo,hi,begin,end)
                    assert brute==fast and tuple(seed[:8]) in fast
                    tested+=1
    assert tested>0
    print('小样本区间与起点直接穷举，逐组对照通过',tested,flush=True)


def projection(src,idx,lo,hi):
    """对只用逐期行号外界留下的解，以精确分数求各期能到的最小、最大行号。"""
    ratios=[float(src[i]).as_integer_ratio() for i in idx]
    unit=max(q for p,q in ratios)
    x=[p*(unit//q) for p,q in ratios]
    edges=list(zip(map(int,lo),map(int,hi)))
    corners=[]
    # 可行域是两个参数的有界多边形。每个顶点由两条不同方向的边界线相交得到。
    for i in range(len(idx)):
        for j in range(i):
            if x[i]==x[j]:
                continue
            for u in edges[i]:
                for v in edges[j]:
                    k=Fraction(u-v,x[i]-x[j])
                    b=u-k*x[i]
                    if all(l<=b+k*t<=h for t,(l,h) in zip(x,edges)):
                        corners.append([b+k*t for t in x])
    if not corners:
        return []
    return [(min(q),max(q)) for q in zip(*corners)]


def marks(d,t,L,U,arms=True):
    """整数偏移的闭区间只在整数行改变。区间两端和内部的整数均查，保留等号。"""
    x=81+91*t/32
    def score(y,left,right,top,bottom):
        return d[ceil(y+top):floor(y+bottom)+1,ceil(x+left):floor(x+right)+1].max()
    for y in [L,U,*range(ceil(L),floor(U)+1)]:
        if score(y,-1,1,-1,1)>=100 and (not arms or all(
            score(y,l,r,a,b)>=50 for l,r in ((-7,-1),(1,7)) for a,b in ((-6,-2),(2,6)))):
            return True
    return False


def refine(name,hits,lo,hi,d):
    # 逐期投影只用来排除。留下的位置组须整体代入同一截点、截距、斜率再查。
    good=[[] for _ in BLOCKS]
    for i,(first,_,_,last) in enumerate(BLOCKS):
        for label,src,original,idx in hits[i]:
            rows=projection(src,idx,lo[first-1:last],hi[first-1:last])
            if not rows:
                print('仅数值放宽后通过',first,label,*list(idx+1))
                continue
            bad=[]
            if name=='z':
                for t,(l,u) in enumerate(rows,first):
                    if not marks(d,t,l,u):
                        kind='四臂' if marks(d,t,l,u,False) else '中心'
                        bad.append((t,kind,f'{float(l):.7f}',f'{float(u):.7f}'))
            if bad:
                print('排除的源序号',*list(idx+1))
                print('不相容期、检查项、行号上下界',bad)
            else:
                good[i].append((label,src,original,idx))
    print('逐期排除后',*[len(s) for s in good],flush=True)
    return good


def report(name,allhits):
    # 此处才代入共同区间和先前的换算，校验三段是否恰好接续。
    if any(len(s)!=1 for s in allhits):
        return
    combined=[]
    for solutions in allhits:
        gid,src,original,idx=solutions[0]
        print('组号',gid,'列中位置',*(idx+1))
        print('正态数序号',*(original[idx]+1))
        combined.extend(idx)
    if len({s[0][0] for s in allhits})!=1:
        return
    p=np.array(combined,dtype=int)
    assert np.all(np.diff(p)>0)
    a,b=src[p].min(),src[p].max()
    v=src[p[0]:p[-1]+1]
    print('两侧删值与所取极值',v[v<a].max(),a,b,v[v>b].min())
    L,U=(118300,124700) if name=='T' else (-.2,.2)
    keep=(src>L)&(src<U)
    assert np.array_equal(p,p[0]+np.flatnonzero(keep[p[0]:p[-1]+1]))
    return src[p],original[p]


def run(name,z,solve,lower,upper,d):
    def data():
        if name=='z':
            yield 'z',z,np.arange(len(z))
        else:
            for g in range(20):
                t,j=samples(z,g)
                yield g,np.rint(t*100000),j
    hits=[[] for _ in BLOCKS]
    sums=np.zeros((3,5),np.int64)
    print('候选源',name,'组号以0起算，位置以1起算。各段依次给出内段候选、整段通过数。')
    for label,src,original in data():
        log=[]
        for i,(first,start,stop,last) in enumerate(BLOCKS):
            lo=lower[first-1:last]
            hi=upper[first-1:last]
            counts,solutions=collect(solve,src,lo,hi,start-first,stop-first+1)
            sums[i]+=counts
            log.extend([int(counts[-1]),len(solutions)])
            for idx in sorted(solutions):
                hits[i].append((label,src,original,np.array(idx)))
        print(label,*log,flush=True)
    print('内段序号、遍历更新数、端点秩初筛数、极值初筛数、各期秩初筛数、仿射初筛数、整段通过数')
    for p,row,sol in zip(BLOCKS,sums,hits):
        print(p,*row,len(sol))
    result=report(name,refine(name,hits,lower,upper,d))
    if result is not None:
        src,original=result
        H=.84+((src/100000-1.215)/3.2 if name=='T' else .05*src)
        y=14.2+1844*(1-H)
        assert np.all((lower<=y)&(y<=upper))
        assert all(marks(d,t,v,v) for t,v in enumerate(y,1))
        print('同一截点与换算的72期已通过中心和四臂检查。',flush=True)
        return original


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--only',choices=('T','z'))
    opts=parser.parse_args()
    lo,hi,d=centers(opts.root)
    print('中心下界',*lo.astype(int))
    print('中心上界',*hi.astype(int))
    z=normal5(800000)
    with tempfile.TemporaryDirectory() as tmp:
        solve=kernel(tmp)
        check(solve,z)
        out=[run(name,z,solve,lo,hi,d) for name in ([opts.only] if opts.only else ['T','z'])]
        if len(out)==2 and all(x is not None for x in out):
            assert np.array_equal(*out)
            print('两种来源识别的72个正态数序号全部相同。')


if __name__=='__main__':
    main()
