"""图 6-3 末四档。用前两段选定红蓝最大整数步长与黑线最少等分数。
末段仅给出四分之一处的一列红、蓝墨迹。黑线按前三点作二次外推。
沿用 check_fig63、joint_grid 的颜色与连续笔画规则。分析属于看图后检验。
用法  python3 -B holdout.py 论文目录 输出目录
"""
from pathlib import Path
import sys
import numpy as np
from pypdf import PdfReader
from check_fig63 import axes,segments,edges,N
from curve_columns import read,write
from joint_grid import masks,LABELS

def left_axes(gray):
    # 另一种定标，完全截去第 905 列及以后各列。纵线取 0..160 九格。
    def fit(signal,ticks,est):
        centers=[]
        for t in est:
            ix=np.flatnonzero(abs(np.arange(len(signal))-t)<=2)
            centers.append(np.average(ix,weights=(signal[ix]-10).clip(0)))
        return np.polyfit(ticks,centers,1)
    u,v=np.arange(9)*20,np.arange(8)*500
    sx,bx=fit(np.median(gray[1410:1692],axis=0),u,477.8+2.668*u)
    sy,by=fit(np.median(gray[:,665:],axis=1),v,1697.8-.0898*v)
    return bx+sx*N,sy,by

def triples(mask,parts):
    first,second=[edges(mask,s) for s in parts]
    return np.array([(a,b,c) for a in first for b in first[a] for c in second.get(b,())],int).reshape(-1,3)

def largest(red,blue):
    # 共同步长必整除各自两段增量的公约数。取每个公约数的全部正因数。
    def candidates(rows):
        gcds=np.gcd.reduce(np.diff(rows,axis=1),axis=1)
        steps={h for g in np.unique(gcds) for h in range(1,int(g)+1) if g%h==0}
        return gcds,steps
    a,s=candidates(red)
    b,t=candidates(blue)
    for h in sorted(s & t,reverse=True):
        R=red[a%h==0]
        B=blue[b%h==0]
        both=[(u,v) for u in R for v in B[(B[:,0]-u[0])%h==0]]
        if both:return h,both
    return None,[]

def subdivide(h,pairs,qos):
    for div in range(1,h+1):
        ans=[]
        for a,b in pairs:
            ok=np.all(((qos-b[0])*div)%h==0,axis=1)
            ans.extend((a,b,q) for q in qos[ok])
        if ans:return div,ans
    return 0,[]

def pointrows(part,v,w):
    x,t,sy,by=part
    return np.rint(by+sy*((1-t)*v+t*w)).astype(int)

def one_column(mask,part,v,h,i):
    x,t,sy,by=part
    candidates=np.arange(v+h,4001,h)
    y=np.rint(by+sy*((1-t[i])*v+t[i]*candidates)).astype(int)
    return candidates[mask[y,x[i]]]

def run(src,out):
    out.mkdir(parents=True,exist_ok=True)
    pdf,=src.glob('文献1_*.pdf')
    dark,c,g=read(PdfReader(pdf),89)
    d=dark/1000
    trace=[];summary=[]
    for region,ax in [('原定标',axes(g)),('只用左侧定标',left_axes(g[:,:905]))]:
        s0,s1,tail=segments(ax)
        x=tail[0]
        assert s1[0][-1]==904 and x[0]==905 and x[-1]==984
        k=len(x)//4
        assert x[k]==925
        for level in (35,40,45,50):
            flags=masks(d,c,level)
            # 所有选刻度的运算只可访问 0..904 列。
            R,B,Q=[triples(v[:,:905],(s0,s1)) for v in flags]
            h,pairs=largest(R,B)
            hr,_=largest(R,Q)
            hb,_=largest(B,Q)
            div,candidates=subdivide(h,pairs,Q)
            trials=np.array([1,-3,3])
            compatible=sum(bool(flags[2][pointrows(tail,z[2],z@trials),x].all()) for z in Q)
            print(region,level,'三种最大共同步长（红蓝、红黑、蓝黑）',h,hr,hb,'等分数',div,
                  '三线组合',len(candidates),'所有黑线二次外推通过数',compatible,'/',len(Q))
            main=region=='原定标' and level==40
            if main:
                assert (len(R),len(B),len(Q),len(pairs),h,hr,hb,div,len(candidates),compatible)==(
                    4571,3519,3394,5,100,30,31,4,1,808)
            results=[]
            for j,vals in enumerate(candidates):
                preds=[one_column(m,tail,a[-1],h,k) for m,a in zip(flags[:2],vals[:2])]
                q=vals[2]
                p=int(q@trials)
                black=flags[2][pointrows(tail,q[2],p),x]
                other=flags[2][pointrows(tail,q[2],2*q[2]-q[1]),x]
                row=[region,level,*map(len,(R,B,Q)),h,hr,hb,len(pairs),div,len(candidates),compatible,
                    *[' '.join(map(str,v)) for v in vals],p,int(black.sum()),int(other.sum())]
                counts=[]
                for col,values in enumerate([*preds,[p]]):
                    coverage=[]
                    for value in values:
                        y=pointrows(tail,vals[col][-1],value)
                        hits=flags[col][y,x]
                        keep=np.ones(len(x),bool)
                        if col<2:keep[k]=False
                        coverage.append(int(hits[keep].sum()))
                        if main:
                            for i in np.flatnonzero(keep):
                                trace.append([LABELS[col],int(x[i]),int(y[i]),d[y[i],x[i]],int(c[y[i],x[i]]),int(hits[i])])
                    if col<2:row.extend([' '.join(map(str,values)),' '.join(map(str,coverage))])
                    counts.append(coverage)
                if main:
                    assert p==1979 and counts==[[79],[79],[80]] and int(other.sum())==9
                    assert [u.tolist() for u in preds]==[[3854],[3554]]
                if div<=6:summary.append(row)
                results.append((p,int(black.sum()),*(len(a) for a in preds)))
            if div>6:
                # 分成 101 份等于任意整数。无实质约束的情形仅汇总组合数量。
                summary.append([region,level,*map(len,(R,B,Q)),h,hr,hb,len(pairs),div,len(candidates),compatible,
                                '等分数超过6，仅汇总',*['']*9])
            print('黑线推算值、通过列数及红蓝末点选项数',results[:8])
    assert len(trace)==238 and all(row[-1] for row in trace)
    write(out,'遮住末段后的238处.csv',['曲线','列','行','亮度差','红减蓝','符合'],trace)
    write(out,'末段外推与对照.csv',['定标','门限','红三元组数','蓝三元组数','黑三元组数','红蓝最大步长','红黑最大步长',
          '蓝黑最大步长','红蓝组合数','黑线最少等分数','三线组合数','不限刻度黑线二次外推全通过数','红前三点','蓝前三点',
          '黑前三点','黑线外推值','二次外推命中','延续上段斜率命中','红末点候选','红命中其余列','蓝末点候选','蓝命中其余列'],summary)

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))

