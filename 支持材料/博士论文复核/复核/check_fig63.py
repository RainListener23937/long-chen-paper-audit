"""博士论文第 75 页图 6-3。复验刊图可容纳的整数折线，不推断原始记录。
用法  python3 check_fig63.py 论文目录或文献1的PDF [输出目录]
依赖  numpy、pypdf、Pillow。列、行从 0 起，取原图最近像素，无纵向搜索。
"""
import csv
import itertools
from collections import defaultdict
from math import gcd
from pathlib import Path
import sys
import numpy as np
import pypdf

N = np.array([100, 130, 160, 190])
EXAMPLES = ((755,1655,2455,3855), (655,1455,2255,3555), (549,876,1359,1986))

def image(path):
    if path.is_dir():
        files = list(path.glob('文献1_*.pdf'))
        if len(files) != 1:
            raise ValueError('请选择唯一的文献1原件')
        path = files[0]
    im = pypdf.PdfReader(path).pages[88].images[0].image.convert('RGB')
    if im.size != (1440, 2036):
        raise ValueError('原嵌图应为 1440 × 2036')
    rgb = np.asarray(im, dtype=np.int32)
    r,g,b = rgb.transpose(2,0,1)
    d = (255000 - 299*r - 587*g - 114*b) / 1000
    return 255 - rgb.mean(axis=2), d, r-b

def axes(gray, omit=-1):
    # 与 check190.py 相同。逐次删去一条网格时，横轴编号 0..9，纵轴 10..17。
    def fit(signal, ticks, est, start):
        coord = []
        for t in est:
            idx = np.flatnonzero(np.abs(np.arange(len(signal))-t) <= 2)
            coord.append(np.average(idx, weights=(signal[idx]-10).clip(0)))
        keep = start+np.arange(len(ticks)) != omit
        return np.polyfit(ticks[keep], np.array(coord)[keep], 1)
    u, v = np.arange(10)*20, np.arange(8)*500
    sx,bx = fit(np.median(gray[1410:1692],axis=0), u, 477.8+2.668*u, 0)
    sy,by = fit(np.median(gray[:,665:1004],axis=1), v, 1697.8-.0898*v, 10)
    return bx+sx*N, sy, by

def segments(ax):
    xx,sy,by = ax
    for a,b in zip(xx[:-1],xx[1:]):
        cols = np.arange(int(np.ceil(a)),int(np.ceil(b)))
        yield cols, (cols-a)/(b-a), sy, by

def edges(ok, segment):
    # 不设纵值初猜。左端纵值为 u，第一列的纵值必在 u±4000t 内。
    # 右端同理。先排除该区间没有任何合格像素的端点，再检查每一列。
    x,t,sy,by = segment
    def possible(col, delta):
        g = np.arange(4001)
        lo = np.rint(by+sy*np.minimum(g+4000*delta,4000)).astype(int)-1
        hi = np.rint(by+sy*np.maximum(g-4000*delta,0)).astype(int)+1
        counts = np.r_[0, np.cumsum(ok[:,col])]
        return g[counts[hi+1] > counts[lo]]
    left,right = possible(x[0],t[0]),possible(x[-1],1-t[-1])
    i,j = np.where(left[:,None] < right[None,:])
    u,v = left[i],right[j]
    for k in itertools.chain((0,len(x)-1,len(x)//2),range(len(x))):
        y = np.rint(by+sy*((1-t[k])*u+t[k]*v)).astype(int)
        keep = ok[y,x[k]]
        u,v = u[keep],v[keep]
        if not len(u):
            break
    out = defaultdict(list)
    for i,j in zip(u.tolist(),v.tolist()):
        out[i].append(j)
    return out

def enumerate_paths(ok, ax, distinct=False):
    first,second,third = [edges(ok,s) for s in segments(ax)]
    # 步长 h 可行当且仅当 h 整除相邻三次增量的最大公约数。
    allowed = defaultdict(set)
    number = 0
    if distinct:
        rows = np.rint(ax[2]+ax[1]*np.arange(4001))
    lo,hi = [4001,4001],[0,0]
    for a,bs in first.items():
        for b in bs:
            for c in second.get(b,()):
                for d in third.get(c,()):
                    if distinct:
                        if not rows[a] > rows[b] > rows[c] > rows[d]:
                            continue
                        lo = [min(lo[0],b-a), min(lo[1],c-b)]
                        hi = [max(hi[0],b-a), max(hi[1],c-b)]
                    number += 1
                    g = gcd(b-a,c-b,d-c)
                    for h in range(2,g+1):
                        if g%h == 0:
                            allowed[h].add(a%h)
    if number:
        allowed[1].add(0)
    if distinct:
        print('前两段增量最小、最大值',lo,hi)
    return number,allowed

def common(p,q):
    return {h:p[h]&q[h] for h in p.keys()&q.keys() if p[h]&q[h]}

def best100(ok,ax):
    # 即使不要求全部列均通过，仍可用每个末端的最优已通过列数作递推。
    best = 0
    for r in range(100):
        vals = np.arange(r,4001,100)
        i,j = np.triu_indices(len(vals),1)
        scores = np.zeros(len(vals),dtype=int)
        for x,t,sy,by in segments(ax):
            y = np.rint(by+sy*((1-t)*vals[i,None]+t*vals[j,None])).astype(int)
            counts = np.sum(ok[y,x],axis=1)
            nxt = np.full(len(vals),-1000)
            np.maximum.at(nxt,j,scores[i]+counts)
            scores = nxt
        best = max(best,int(scores.max()))
    return best

def sample(ax,vals):
    xx,sy,by = ax
    x = np.arange(int(np.ceil(xx[0])),int(np.ceil(xx[-1])))
    y = np.rint(by+sy*np.interp(x,xx,vals)).astype(int)
    return y,x

def main(path,out):
    gray,D,C = image(path)
    ax = axes(gray)
    print('四个横坐标及纵轴斜率和截距',ax)
    header = ['亮度差下限','红蓝色差下限','黑线色差上限','红线四元组','蓝线四元组','黑线四元组',
              '红蓝最大步长','红黑最大步长','蓝黑最大步长','红蓝步长100的共同余数','红蓝可用整数步长']
    rows = []
    conditions = [(d,1,5) for d in (30,35,40,45,50)]+[(40,3,5),(40,5,5),(40,1,10)]
    for d,c,b in conditions:
        masks = [(D>=d)&hue for hue in (C>=c,C<=-c,abs(C)<=b)]
        counts,A = zip(*(enumerate_paths(mask,ax) for mask in masks))
        pairs = [common(A[i],A[j]) for i,j in ((0,1),(0,2),(1,2))]
        powers = [max(p,default=0) for p in pairs]
        def show(vals):
            return ' '.join(map(str,sorted(vals)))
        row = [d,c,b,*counts,*powers,show(pairs[0].get(100,())),show(pairs[0])]
        rows.append(row)
        print(row[:-1])
        if (d,c,b)==(40,1,5):
            for name,m,v,p in zip(('FCFS','LCFS','QoSbased'),masks,EXAMPLES,A):
                y,x = sample(ax,v)
                print(name,'例值',v,'通过',int(m[y,x].sum()),'共',len(x),'亮度差下限',D[y,x].min(),
                      '色差范围',C[y,x].min(),C[y,x].max(),'步长100余数',show(p.get(100,())))
            print('黑线步长100最多通过列数',best100(masks[2],ax))
            # 防止四个递增整数靠在零刻度轴线上，另要求端点取到四个不同像素行。
            n2,A2 = zip(*(enumerate_paths(m,ax,True) for m in masks))
            print('四个不同像素行时的组数及最大步长',n2,
                  [max(common(A2[i],A2[j])) for i,j in ((0,1),(0,2),(1,2))])
            passed = sum(all(m[sample(axes(gray,k),v)].all() for m,v in zip(masks[:2],EXAMPLES[:2]))
                         for k in range(18))
            print('逐一删去刻度后红蓝例值全通过的标定组数',passed,'/ 18')
        if (d,c,b)==(40,5,5):
            for m,v in zip(masks[:2],EXAMPLES[:2]):
                y,x = sample(ax,v)
                print('色差至少5时例值未通过列号',x[~m[y,x]])
    out.mkdir(parents=True,exist_ok=True)
    with (out/'图6-3末四档共同步长.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        csv.writer(stream).writerows([header,*rows])

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else Path('.'))
