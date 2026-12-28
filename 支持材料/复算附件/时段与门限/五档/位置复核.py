"""[6] 图 5。改变取色、横轴位置和两线间距精度后的保守复核。
python3 -B 位置复核.py 论文目录或PDF [输出目录]
正向检查在列中连续覆盖，反向检查深色像素。只对不可能情形作排除。
"""
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
from pypdf import PdfReader

import 五档 as w

N = 4  # 纵坐标乘四。取半行网格并对墨迹条件另加 1/4 行。
T = list(w.SLOTS)
X = w.X  # 横坐标乘三十二。
A = 176  # 标记半宽 5.5 列
L = 64   # 连线半宽 2 列


def centers(d, x, core, arm):
    """给定横坐标的中心及四臂。空的横坐标分支不计。"""
    def hits(l,r,threshold):
        v=d[93:591,int(-(-(x+32*l)//32)):int((x+32*r)//32+1)]
        return (93+np.flatnonzero(v.max(axis=1)>=threshold)).tolist()
    u,v=hits(-7,-1,arm),hits(1,7,arm)
    if not u or not v:
        return [],[]
    mid=min(u+v)+max(u+v)
    y=w.merge((c-1,c+1)for c in hits(-1,1,core))
    for rows in (u,v):
        for k in (-1,1):
            y=w.meet(y,w.merge((c+4*k-2,c+4*k+2)for c in rows))
    assert all(2*b<mid or 2*a>mid for a,b in y)
    return [q for q in y if 2*q[1]<mid],[q for q in y if 2*q[0]>mid]


def all_centers(d, center, radius, core, arm):
    # 闭区间列条件的断点全为整数列。每个断点及相邻开区间各取一次。
    a,b=center-radius,center+radius
    knots=sorted({a,b}|{x for x in range(a,b+1)if x%32==0})
    points=[*knots,*[(u+v)/2 for u,v in zip(knots,knots[1:])]]
    sets=[centers(d,x,core,arm) for x in points]
    return tuple(w.merge((N*a,N*b)for pair in sets for a,b in pair[j])for j in(0,1))


def inflate(y,add):
    """把允许的每期行差向两端各放宽 add/N 行。"""
    return {i:(r,w.merge((l-add,h+add)for l,h in b))for i,(r,b)in y.items()}


def maximal(row,m):
    # 连接点相同，已覆盖像素集合被包含时，保留覆盖更多的一条路径。
    if any((q|m)==q for q in row):
        return
    row[:]=[q for q in row if (q|m)!=m]
    row.append(m)


def bits(mask):
    return [int.from_bytes(v,'little') for v in np.packbits(mask,axis=-1,bitorder='little')]


class NoPath(Exception):
    pass


class Sweep:
    """对两色各自做前后两遍动态规划。每一期开头只需记住横向范围内的深色像素。"""
    def __init__(self,forward,reverse,drift,levels=(100,50,60,50),cuts=None):
        self.depth=forward
        core,arm,self.line,limit=levels
        self.drift=drift
        self.mark,self.edge,self.size,self.skip,self.nodes,self.parts={},{},{},{},{},{}
        self.bands={}
        for i in T:
            n=(cuts or {}).get(i,1)
            assert drift%n==0
            r=drift//n
            cells=[(X(i)-drift+(2*b+1)*r,r)for b in range(n)]
            centers0=[all_centers(forward,x,u,core,arm)for x,u in cells]
            self.bands[i]=[]
            for j in (0,1):
                parts=[]
                values=[]
                for (x,h),pair in zip(cells,centers0):
                    # 每个真实中心可在同一个整端点区间内舍入到最近的半行。
                    y=sorted({a for l,r in pair[j]for a in range(l,r+1,2)})
                    if not y:
                        continue
                    parts.append((x,h,len(values),np.array(y,np.int64)))
                    values.extend(y)
                assert values
                self.nodes[i,j]=np.array(values,np.int64)
                self.parts[i,j]=parts
                self.bands[i].append(w.merge(z for pair in centers0 for z in pair[j]))
        self.prepare(reverse,limit)

    def prepare(self,d,limit):
        row,col=np.where(d[93:591,104:878]>=limit)
        x,y=32*(col+104),N*(row+93)
        valid=[]
        for j in (0,1):
            ok=np.zeros(len(row),bool)
            for i in T:
                z=self.bands[i][j]
                a,b=z[0][0],z[-1][1]
                ok|=(abs(x-X(i))<=A+self.drift)&(y>=a-N*A//32)&(y<=b+N*A//32)
                if i==T[-1]:
                    continue
                nxt=self.bands[i+1][j]
                ok|=((x>=X(i)-L-self.drift)&(x<=X(i+1)+L+self.drift)
                      &(y>=min(a,nxt[0][0])-N*L//32)&(y<=max(b,nxt[-1][1])+N*L//32))
            valid.append(ok)
        assert (valid[0]|valid[1]).all()
        # 只有肯定无法由另一颜色覆盖时，才要求该色必须覆盖。
        for j in (0,1):
            idx=np.flatnonzero(~valid[1-j])
            idx=idx[np.argsort(x[idx])]
            for i in T:
                use=idx[abs(x[idx]-X(i))<=A+self.drift]
                cx,cy=x[use],y[use]
                self.size[i,j]=(1<<len(use))-1
                self.skip[i,j]=int((cx<X(i+1)-A-self.drift).sum()) if i<T[-1] else len(use)
                m=[]
                for u,h,_,v in self.parts[i,j]:
                    cover=(abs(cx-u)<=A+h)&(abs(v[:,None]-cy)<=N*A//32+1)
                    m.extend(bits(cover))
                self.mark[i,j]=m
                if i==T[0]:
                    continue
                transitions=[]
                for c,e in product(self.parts[i-1,j],self.parts[i,j]):
                    transitions.extend(self.connection(c,e,cx,cy))
                self.edge[i,j]=transitions

    def connection(self,left,right,cx,cy):
        x,h0,ip,ys=left
        X1,h1,iq,zs=right
        h=max(h0,h1)
        delta=X1-x
        assert delta>0
        a,b=ys[:,None],zs[None,:]
        ok=np.ones((len(ys),len(zs)),bool)
        # 同一线段参数处，横坐标舍入误差不超过 h/32，纵坐标不超过 1/N。
        # 横向半径加大 h/32 后，像素列集合只在以下断点变化。
        radius=32+h
        ticks=sorted({x,X1}|{s for s in range(x+1,X1)if (s-radius)%32==0 or (s+radius)%32==0})
        for u,v in zip(ticks,ticks[1:]):
            first=-(-(u+v-2*radius)//64)
            last=(u+v+2*radius)//64
            rows=np.flatnonzero(self.depth[:,first:last+1].max(1)>=self.line).tolist()
            ink=w.merge((r*N-N-1,r*N+N+1)for r in rows)
            lower=a*(X1-u)+b*(u-x)
            upper=a*(X1-v)+b*(v-x)
            lo,hi=np.minimum(lower,upper),np.maximum(lower,upper)
            allowed=False
            for l,r in ink:
                allowed=allowed|((lo>=delta*l)&(hi<=delta*r))
            ok&=allowed
        p,q=np.where(ok)
        u=np.maximum(0,cx-x-L-h)
        v=np.minimum(delta,cx-x+L+h)
        y,z=ys[p,None],zs[q,None]
        low=y*(delta-u)+z*u
        high=y*(delta-v)+z*v
        margin=delta*(N*L//32+1)
        ink=((u<=v)&(np.minimum(low,high)<=delta*cy+margin)
             &(np.maximum(low,high)>=delta*cy-margin))
        return zip((ip+p).tolist(),(iq+q).tolist(),bits(ink))

    def path(self,j,restrict):
        # 每次加入第 i 期的标记和 i-1 至 i 的线段。它们的覆盖像素全在
        # 第 i 期的窗口内，因为 2 + 91/32 < 5.5。状态只保留相邻窗口交集。
        P=self.mark
        good={i:(set(range(len(self.nodes[i,j]))) if i not in restrict else restrict[i]) for i in T}
        fw={T[0]:{q:[P[T[0],j][q]] for q in good[T[0]]}}
        for i in T[1:]:
            n=self.skip[i-1,j]
            gone=(1<<n)-1
            prev={q:[m>>n for m in v if (m&gone)==gone] for q,v in fw[i-1].items()}
            cur=defaultdict(list)
            for p,q,mask in self.edge[i,j]:
                if p in prev and q in good[i]:
                    for m in prev[p]:
                        maximal(cur[q],m|mask|P[i,j][q])
            if not cur:
                raise NoPath((i,j))
            fw[i]=cur
        back={q:[0]for q in good[T[-1]]}
        result={}
        for i in reversed(T):
            full=self.size[i,j]
            result[i]={q for q,row in fw[i].items() if q in back
                       and any((l|r)==full for r in back[q]for l in row)}
            if not result[i]:
                raise NoPath((i,j))
            if i==T[0]:
                break
            prev=defaultdict(list)
            skip=self.skip[i-1,j]
            needed=full^(self.size[i-1,j]>>skip)
            for p,q,mask in self.edge[i,j]:
                if p in good[i-1] and q in result[i]:
                    for m in back[q]:
                        merged=mask|m|P[i,j][q]
                        if (merged&needed)==needed:
                            maximal(prev[p],(merged<<skip)&self.size[i-1,j])
            back=prev
        return result

    def envelopes(self,restrict=None):
        z={i:[] for i in T}
        for j in (0,1):
            result=self.path(j,{} if restrict is None else restrict[j])
            for i,keys in result.items():
                values=self.nodes[i,j][list(keys)].tolist()
                outer=w.merge((v-1,v+1)for v in values)
                z[i].append(w.meet(self.bands[i][j],outer))
        return z


def classes(z):
    g={i:w.gaps(z[i])for i in z}
    selected=[]
    high=-10**9
    for r,l,i in sorted((g[i][-1][1],g[i][0][0],i)for i in w.CORE):
        if l>high:
            selected.append(i)
            high=r
    assert len(selected)==5
    C=[g[i]for i in selected]
    while True:
        prev=[x[:]for x in C]
        for i in w.CORE:
            keys=[k for k,c in enumerate(C)if w.meet(c,g[i])]
            assert keys
            if len(keys)==1:
                k=keys[0]
                C[k]=w.meet(C[k],g[i])
        if C==prev:
            break
    options={i:[k for k,c in enumerate(C)if w.meet(c,g[i])]for i in range(72,278)}
    return C,options


def possible(sweep,z,C,opts,eps,i,k):
    """只在两端已各自排除后检查 73 至 276 期间的候选。"""
    opts={**opts,i:[k]}
    prev=None
    while True:
        bands=[v[:]for v in C]
        gaps={t:w.gaps(u)for t,u in inflate(z,eps).items()}
        for t in w.RUN:
            if len(opts[t])==1:
                h=opts[t][0]
                bands[h]=w.meet(bands[h],gaps[t])
                if not bands[h]:
                    return False
        restrict=[{},{}]
        for t in w.RUN:
            q=w.merge((u-eps,v+eps)for h in opts[t]for u,v in bands[h])
            if not w.meet(w.gaps(z[t]),q):
                return False
            pair=w.projected(z[t],q)
            for j in (0,1):
                restrict[j][t]={b for b,v in enumerate(sweep.nodes[t,j])
                                if w.meet([(v-1,v+1)],pair[j])}
        if prev is not None:
            for j in (0,1):
                for t in w.RUN:
                    restrict[j][t] &= prev[j][t]
        if prev==restrict:
            return True
        prev=restrict
        try:
            z=sweep.envelopes(restrict)
        except NoPath:
            return False
        C=bands
        g={t:w.gaps(u)for t,u in inflate(z,eps).items()}
        opts={t:[h for h in opts[t]if w.meet(C[h],g[t])]for t in w.RUN}
        if not all(opts.values()):
            return False



def exclude160(z,C,resolved,F,R):
    """横坐标各自可漂移半列时，更精细检查 159 到 160 的一条连线。"""
    assert resolved[160]==[0,1] and all(resolved[i]==[0]for i in (159,161,162))
    assert C[0][0][0]>=184*N and C[0][-1][1]<=186*N and C[1][0][0]>=202*N
    # 行号单位 1/4 行。把每个中心区间向外扩成一个总区间。
    bounds={(i,j):[z[i][j][0][0],z[i][j][-1][1]]for i in T for j in (0,1)}
    alt=w.projected(z[160],C[1])
    assert alt[0]==[(292*N,292*N)] and alt[1][0][0]>=494*N
    bounds[160,0]=[292*N,292*N]
    bounds[160,1][0]=494*N

    def owners(x,y):
        # 枚举可能覆盖给定像素的全部标记和整条连线的外接矩形。
        assert R[y,x]>=50
        marks,lines=set(),set()
        for i,j in bounds:
            l,h=bounds[i,j]
            if abs(X(i)-x*32)<=A+16 and l-22<=N*y<=h+22:
                marks.add((i,j))
            if i<T[-1] and X(i)-L-16<=x*32<=X(i+1)+L+16:
                a,b=bounds[i+1,j]
                if min(l,a)-8<=N*y<=max(h,b)+8:
                    lines.add((i,j))
        return marks,lines

    # 只剩第 161、162 期的红色标记。它们与第 159 期共用行差 A。
    for i,x,y in [(161,533,312),(162,545,311)]:
        marks,lines=owners(x,y)
        assert marks=={(i,0)} and not lines
        bounds[i,0][0]=N*y-22
        bounds[i,1][0]=N*y-22+184*N
    assert bounds[161,1][1]<=492*N   # 因此 A <= 492 - 306.5 = 185.5。
    marks,lines=owners(537,476)
    assert marks<={(159,1)} and lines<={(159,1)}
    # 标记须在 481.5 之内，若由 159 到 160 的连线覆盖，行号还得 <= 478。
    bounds[159,1][1]=476*N+22
    assert bounds[159,1][0]>=476*N
    # 在第 538 列左右两列，159 到 160 的蓝色连线若到达，已高于第 486 行号。
    # 前端点列号至多 533.65625，后端点至多 536.5，故前点权重至多 16/91。
    assert X(159)+16==17077 and X(160)+16==17168
    assert (494-486)*91>(494-476)*16
    marks,lines=owners(538,483)
    assert marks=={(159,1)} and lines<={(159,1)}
    bounds[159,1][0]=483*N-22   # 477.5
    # 若红 159 <= 292，公共行差 A 至少 185.5，且被红 161 与蓝 161 夹为恰 185.5。
    # 此时蓝 159 至多 477.5，蓝 162 至少 491，均不能覆盖第 484 行。
    bounds[159,1][1]=292*N+742
    bounds[162,1][0]=bounds[162,0][0]+742
    marks,lines=owners(538,484)
    assert not marks and lines<={(159,1)}
    # 因而 292 < 红 159 <= 481.5 - 184 = 297.5。红 160 恰好 292。
    # 若红 160 在第 536 列或左侧，接近末端时必经过开矩形。
    # 否则在第 536 列有 0 < 红线 - 292 <= 5.5*16/91 < 1。
    assert 11*16<2*91
    peak=int(F[292:294,535:537].max())
    assert peak<60
    print('第 160 期另档已排除，空白带最大色深',peak)
    resolved[160]=[0]


def check_axis(d, reverse):
    """每色各自用一根等距时间轴，横坐标误差处处至多半列。"""
    # 若第 105 期改档，蓝色横移至少 13/32。第 282 期最多 16/32。
    # 线性外推，第 87、88 期的横移都超过 12/32。
    assert (13-12)*(282-105) > (16-13)*(105-87)
    assert X(87)+12==331*32-71 and X(88)+12==331*32+20
    assert X(88)+16<332*32
    # 检查像素 (332,384) 的所有可能覆盖者。此处放宽为各期任移半列。
    x,y=332*32,384*N
    assert reverse[384,332]>=50
    def limits(t,j):
        ranges=all_centers(d,X(t),16,100,50)[j]
        return ranges[0][0],ranges[-1][1]
    marks,edges=set(),set()
    for t in T:
        for j in (0,1):
            if abs(x-X(t))<=A+16:
                a,b=limits(t,j)
                if a-22<=y<=b+22:
                    marks.add((t,j))
            if t!=T[-1] and X(t)-L-16<=x<=X(t+1)+L+16:
                a,b=limits(t,j)
                c,e=limits(t+1,j)
                if min(a,c)-8<=y<=max(b,e)+8:
                    edges.add((t,j))
    assert marks==edges=={(87,1)}
    low,high=limits(88,1)
    assert 422*N<low<=high<=431*N
    # 第 87 期中心行号至多 389.5。连线在第 331 列的行号小于 422。
    assert (2*389+1)*20+2*431*71 < 2*422*91
    # 到达第 88 期前必经过 (331,332) × (421,422) 内的某一点。
    assert d[421:423,331:333].max()<60
    print('两色时间轴各自等距、误差至多半列时，第 105 期也不能改档')


def report_one(name,F,R,known,dx=0,dy=0,levels=(100,50,60,50),cuts=None):
    graph=Sweep(F,R,dx,levels,cuts)
    z=graph.envelopes()
    relaxed=inflate(z,dy)
    C,opts=classes(relaxed)
    wrong=min(x[2]for x in w.wrong_windows(relaxed))
    # 74 个起点的错位检验在利用任何两色对齐假设之前完成。
    print(name,'横移',dx/32,'行差容差',dy/N,'错位下界',wrong,
          '端点候选',opts[72],opts[277],flush=True)
    if opts[72] or opts[277]:
        raise AssertionError('两端应各自被排除')
    resolved={}
    for t in w.RUN:
        if len(opts[t])>1:
            resolved[t]=[k for k in opts[t]if k==known[t] or possible(graph,z,C,opts,dy,t,k)]
        else:
            resolved[t]=opts[t]
        assert known[t] in resolved[t]
    if dx==16 and dy==0 and name=="双解码":
        # 每一对错位窗口自行重选档值，不复用原位的五档。
        windows=list(w.wrong_windows(relaxed))
        assert len(windows)==5402 and wrong==11
        assert [(i,j)for i,j,n,_ in windows if n==wrong]==[(57,58),(58,59)]
        for i,j,n,pos in windows:
            if n==wrong:
                print('最小错位下界的两起点与相对位置',i,j,pos)
        exclude160(z,C,resolved,F,R)
        # 第 105 期若左、右各点都没有移足 13/32 列，蓝色中心仍在
        # 第 379 与 380 列之间。相邻整数列之间可供标记取色的像素列固定。
        assert resolved[105]==[3,4] and C[4][0][0]>=255*N+1
        assert X(105)+13==380*32 and X(105)-16>379*32
        assert z[105][0][0][0]>=307*N
        assert centers(F,379*32+16,100,50)[1][-1][1]<=556
        assert 556-307<255
        print('第 105 期改档至少须移动 13/32 列')
        check_axis(F,R)
    uncertain=[i for i in w.RUN if len(resolved[i])>1]
    print('未能分开',uncertain,flush=True)
    return [name,dx/32,dy/N,*levels,wrong,204-len(uncertain)," ".join(map(str,uncertain))]


def certificate(d):
    # 对相容示例测量可达到的各项色深。原件采用五档.py 另行逐条检查。
    path=Path(__file__).with_name('相容示例.csv')
    with path.open(encoding='utf-8-sig',newline='')as f:
        y={int(i):(int(a),int(b))for i,a,b in list(csv.reader(f))[1:]}
    assert set(y)==set(T)
    known={}
    for t in w.RUN:
        k,r=divmod(y[t][1]-y[t][0],184400)
        assert r==0 and k in range(10,15)
        known[t]=k-10
    core=arm=line=255
    seen=np.zeros_like(d,bool)
    for i in T:
        x=X(i)
        for j in (0,1):
            a=y[i][j]
            yc,xc=np.mgrid[a//10000-8:a//10000+9,x//32-8:x//32+9]
            patch=d[yc,xc]
            dx=xc*32-x
            dy=yc*10000-a
            core=min(core,patch[(abs(dx)<=32)&(abs(dy)<=10000)].max())
            for xk,yk in product((-1,1),repeat=2):
                ok=(xk*dx>=32)&(xk*dx<=224)&(yk*dy>=20000)&(yk*dy<=60000)
                arm=min(arm,patch[ok].max())
            seen[-(-(a-55000)//10000):(a+55000)//10000+1,
                 -(-(x-A)//32):(x+A)//32+1]=True
            if i==T[-1]:
                continue
            b=y[i+1][j]
            for c in range(-(-(x-L)//32),(x+91+L)//32+1):
                u=max(0,c*32-x-L)
                v=min(91,c*32-x+L)
                lo,hi=sorted((91-t)*a+t*b for t in (u,v))
                seen[-(-lo//910000)-2:hi//910000+3,c]=True
            for c in range(x//32,(x+91+31)//32):
                u=max(0,c*32-x)
                v=min(91,(c+1)*32-x)
                lo,hi=sorted((91-t)*a+t*b for t in (u,v))
                h=d[:,c:c+2].max(1)
                # 每个开行区间中只有两个相邻整行可供覆盖。
                m,n=lo//910000,(hi+909999)//910000
                if m<n:
                    line=min(line,np.maximum(h[m:n],h[m+1:n+1]).min())
                else:
                    line=min(line,h[m-1:m+2].max())
    miss=d*(~seen)
    return known,tuple(map(int,[core,arm,line,miss[93:591,104:878].max()]))


def report(source,out):
    if source.is_dir():
        source,=source.glob('文献6_*.pdf')
    a,b,_=w.source(source)
    lo,hi=np.minimum(a,b),np.maximum(a,b)
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from r6_threshold import ticks
    for layer in (a,b):
        axes,_=ticks(layer)
        deviations=[abs(u+i*(v-819)/288-81) for u,v in axes for i in (0,288)]
        assert len(axes)==8 and max(deviations)<.325
        print('七刻度及逐一删除后，全轴最大横向偏差',max(deviations))
    rgb=PdfReader(source).pages[10].images[0].image.convert('RGB')
    gray=255-np.asarray(rgb.convert('L'),np.int32)
    mean=255-((np.asarray(rgb,np.int32).sum(axis=2)+1)//3)
    known,base=certificate(lo)
    assert min(u-v for u,v in zip(base[:3],(100,50,60)))>=0
    assert certificate(hi)[1][-1]<50
    print('双解码证书的中心、臂、线最低色深及未覆盖最大色深',*base[:3],certificate(hi)[1][-1])
    rows=[]
    for name,d,levels in [('灰度',gray,(90,45,55,45)),('三色均值',mean,(85,40,50,40))]:
        _,limits=certificate(d)
        assert min(u-v for u,v in zip(limits[:3],levels[:3]))>=0 and limits[-1]<levels[-1]
        print(name,'证书',*limits,flush=True)
        rows.append(report_one(name,d,d,known,levels=levels))
    # 宽松解码只要求任一显色，反向只查两种均显色，故含两种分别取色的所有解释。
    for name,F,R,dx,dy in [('宽松解码',hi,lo,0,0),('宽松解码',hi,lo,4,0),
                          ('宽松解码',hi,lo,0,4),('双解码',lo,hi,8,0),
                          ('双解码',lo,hi,16,0)]:
        rows.append(report_one(name,F,R,known,dx,dy))
    w.save(out,'位置复核.csv','读法 横向半径 行差半径 中心最低 四臂最低 连线最低 反查下限 错位所需档数下界 已确定期数 未确定期号',rows)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path,nargs='?')
    arg=parser.parse_args()
    report(arg.source,arg.out)
