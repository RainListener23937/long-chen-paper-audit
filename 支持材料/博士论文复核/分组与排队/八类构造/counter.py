"""在同一张表附近，观察 7 和 30 项处的时间次序及计时开销能否识别。
用法  python3 -B counter.py 论文目录或文献1原件 [输出目录]
与 check.py、两份输入 CSV 放在一起。时间均按整数刻度推进。
"""
from check import BASE,D,GAPS,METHODS,NS,NT,SCORE,UNIT,fmt,image_data,inputs,save
from pathlib import Path
import sys
import numpy as np

# 每个情形只改 E、F 的实际及预计耗时，或在优先策略首次选择时计入一次开销。
CASES = [
    ('共同表',0,0,0),
    ('短于两法',-50000,-500,0),
    ('长于两法',50000,500,0),
    ('另计一次开销',0,0,100),
    ('短于两法_扩大改动',-100000,-20000,0),
    ('长于两法_扩大改动',100000,20000,0),
    ('另计一次开销_扩大改动',0,0,50000),
]


def replay(catalog,seq,method,lag):
    p,d=zip(*(catalog[c] for c in seq))
    ids=list(range(len(seq)))
    at=[GAPS[1]*j for j in ids]
    log=[D(t).ln()for t in p]
    assert at[-1]<p[0]
    elapsed=total=0
    points=D(0)
    order=[]
    while ids:
        if not order or method=='FCFS':
            i=ids[0]
        elif method=='LCFS':
            i=ids[-1]
        else:
            if len(order)==1:
                elapsed+=lag
            def rank(j):
                return -D(elapsed-at[j])/d[j]-log[j],-d[j],-at[j]
            i=max(ids,key=rank)
        wait=elapsed-at[i]
        assert wait>=0
        points+=(-D(wait)/d[i]).exp()
        elapsed+=p[i]
        total+=elapsed-at[i]
        order.append(i)
        ids.remove(i)
    return total,11*points,order


def predicted(maps,results):
    data=[]
    for page,counts,level in ((89,NT,45),(90,NS,50)):
        d,c,(sx,bx,sy,by)=maps[page]
        X=bx+sx*np.asarray(counts)
        x=np.arange(int(np.ceil(X[0])),int(np.ceil(X[-1])))
        for k,method in enumerate(METHODS):
            v=np.asarray([float(results[n,k][page-89]) for n in counts])
            y=np.rint(by+sy*np.interp(x,X,v)).astype(int)
            assert np.min(d[y,x])>=level
            if page==89:
                mask=x>=705
                redblue=c[y[mask],x[mask]]
                assert np.all((redblue>0,redblue<0,
                              (abs(redblue)<=5)&(y[mask]>=1500)&(y[mask]<=1664))[k])
            else:
                assert np.max(abs(v-SCORE[k]))<.5
            data.append(y)
    return np.asarray(data)


def main(source,out):
    if source.is_dir():
        files=list(source.glob('文献1_*.pdf'))
        if len(files)!=1:
            raise ValueError('请给出唯一的文献 1 原件')
        source=files[0]
    out.mkdir(exist_ok=True,parents=True)
    maps={page:image_data(source,page) for page in (89,90)}
    types,batches=inputs()
    rows=[['情形','E耗时','F耗时','首次比较开销','请求数','红时间','蓝时间','黑时间',
           '黑减红','黑减蓝','红分','蓝分','黑分','两图2928处中行号改变数']]
    for number,(label,dE,dF,lag) in enumerate(CASES):
        cat=dict(types)
        for c,add in [('E',dE),('F',dF)]:
            cat[c]=(types[c][0]+add,types[c][1])
        res={}
        order={}
        for n,s in batches.items():
            for k,method in enumerate(METHODS):
                t,y,o=replay(cat,s,method,lag)
                res[n,k]=D(t)/UNIT,y
                order[n,k]=o
        picture=predicted(maps,res)
        if not number:
            baseline=picture
            original=order
        changes=int(np.count_nonzero(picture!=baseline))
        assert order==original
        if number<=3:
            assert changes==0
        for n in (7,30):
            r=[res[n,k][0]for k in range(3)]
            g=[r[2]-r[0],r[2]-r[1]]
            sign=0 if not number else -1 if dE<0 else 1
            assert all(((v>0)-(v<0))==sign for v in g)
            row=[label,fmt(cat['E'][0]),fmt(cat['F'][0]),fmt(lag),n,
                 *[f'{v:.7f}' for v in r+g],*[f'{res[n,k][1]:.9f}' for k in range(3)],changes]
            print(*row)
            rows.append(row)
    save(out/'首段次序.csv',rows)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else BASE/'读数')
