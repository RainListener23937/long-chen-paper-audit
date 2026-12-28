"""[6] 图 5 的双向笔画覆盖。仅检验刊图，不将像素视作独立测量。
用法  python3 -B risti_ink.py 论文目录或文献6PDF 输出目录
依赖 pypdf、Pillow 与 numpy。坐标从 0 起算，文中区间包含两端。
"""
from pathlib import Path
import sys, csv
from hashlib import sha256
import numpy as np
from pypdf import PdfReader

LEFT, RIGHT = 92, 889
TOP, BOTTOM = 97, 579
N = RIGHT-LEFT+1
HEIGHT = BOTTOM-TOP+1

def save(path, fields, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(fields.split())
        for row in rows:
            assert len(row)==len(fields.split())
            writer.writerow(row)

def image(source):
    src=Path(source)
    path=next(src.glob('文献6_*.pdf')) if src.is_dir() else src
    # p. 304。直接读取 PDF 第 11 页嵌入的 JPEG，不渲染或缩放整页。
    im=PdfReader(path).pages[10].images[0].image
    assert im.size==(921,717)
    rgb=im.convert('RGB')
    print('RGB 逐行字节 SHA256',sha256(rgb.tobytes()).hexdigest())
    return np.asarray(rgb,dtype=int).transpose(2,0,1)[:,TOP:BOTTOM+1,LEFT:RIGHT+1]

def separate(rgb):
    # 每列从上、下两端分别找第一个深色像素，取两者行号的中点作界。
    d=255-rgb[1]
    high=d>=80
    assert np.all(high.any(axis=0))
    mid2=high.argmax(0)+HEIGHT-1-high[::-1].argmax(0)
    y2=2*np.arange(HEIGHT)[:,None]
    print('浅色或更深的像素距分界最少行数',np.abs(y2-mid2)[d>=30].min()/2)
    return d*(y2<mid2),d*(y2>=mid2)

def pack(a,q,l,r):
    # 每列用两个非负整数记录深色与浅色像素集合，第 y 位表示第 y 行。
    # 先统一右移坐标 r 行留白，再将浅色掩膜向上下各扩大 r 行。
    def as_bits(mask):
        return [int.from_bytes(c.tobytes(),'little')
                for c in np.packbits(mask.T,axis=1,bitorder='little')]
    high=as_bits(a>=q)
    low=as_bits(a>=l)
    assert min(high)>0             # 杜绝双空列算作相合
    def ends(v):
        return (v&-v).bit_length()-1,v.bit_length()-1
    result=[]
    for u,v in zip(high,low):
        u<<=r
        for _ in range(2*r):
            v|=v<<1
        result.append((u,v,*ends(u),*ends(v)))
    return result

def masks(a,b,q,l,r):
    """各对列、所有整数竖移的双向覆盖真值。k>0 表示把红线向下移。
    u,v 分别为上方曲线深色位集、膨胀后浅色位集，p,t 为下方对应位集。
    若 u+k 包含于 t 且 p 包含于 v+k，则相应最小行和最大行必分别满足包含关系。
    先用四个端点不等式排除不可能的 k，余下的再逐位测试，保留所有满足者。
    """
    red=pack(a,q,l,r)
    blue=pack(b,q,l,r)
    origin=-(HEIGHT-1+r)
    M=[[0]*N for _ in range(N)]
    for i,(u,v,u0,u1,v0,v1) in enumerate(red):
        row=M[i]
        for j,(p,t,p0,p1,t0,t1) in enumerate(blue):
            low=max(t0-u0,p1-v1)
            high=min(t1-u1,p0-v0)
            if low>high:
                continue
            value=0
            for k in range(low,high+1):
                if k>=0:
                    ok=((u<<k)&t)==(u<<k) and (p&(v<<k))==p
                else:
                    ok=(u&(t<<-k))==u and ((p<<-k)&v)==(p<<-k)
                if ok:
                    value|=1<<(k-origin)
            row[j]=value
    return M,origin

def longest(M,origin):
    # 每个水平位移 dx 使用所有可放的起止列和固定竖移。保留并列。
    allbest=[]
    for dx in range(1-N,N):
        runs={}
        best=[]
        width=0
        for i in range(max(0,-dx),min(N,N-dx)):
            valid=M[i][i+dx]
            previous=runs
            runs={}
            while valid:
                bit=valid&-valid
                valid-=bit
                start=previous.get(bit,i)
                runs[bit]=start
                length=i-start+1
                if length>=width:
                    if length>width:
                        width=length
                        best=[]
                    best.append((dx,length,LEFT+start,LEFT+i,LEFT+start+dx,LEFT+i+dx,origin+bit.bit_length()-1))
        allbest.extend(best or [(dx,0,'','','','','')])
    return allbest

def direct(a,b,q,l,r):
    """对同横坐标的全部整数竖移另用数组逐像素查一遍。
    每一行记一个 k，每一列记对应 x 上未被覆盖的像素数，两个方向分开保存。
    """
    ks=np.arange(1-HEIGHT-r,HEIGHT+r)
    loss=[]
    for s,t,shift in [(a,b,ks),(b,a,-ks)]:
        y,x=np.where(s>=q)
        z=np.pad(t>=l,((2*r,2*r),(0,0)))
        allowed=np.logical_or.reduce([z[i:i+HEIGHT+2*r] for i in range(2*r+1)])
        miss=np.zeros((len(ks),N),dtype=int)
        for h,k in enumerate(shift):
            dest=y+r+k
            ok=(dest>=0)&(dest<len(allowed))&allowed[dest.clip(0,len(allowed)-1),x]
            miss[h]=np.bincount(x[~ok],minlength=N)
        loss.append(miss)
    return ks,*loss

def verify(a,b,q,l,r,M,origin,allbest,k,loss):
    for i in range(N):
        have=sum(1<<(int(v)-origin) for v in k[loss[:,i]==0])
        assert M[i][i]==have
    # 所有水平位移各自最长区间也用常规数组逐处检验，含并列。
    for dx,length,i,j,u,v,s in allbest:
        if not length:
            continue
        red=a[:,i-LEFT:j-LEFT+1]
        blue=b[:,u-LEFT:v-LEFT+1]
        for first,second,t in [(red,blue,s),(blue,red,-s)]:
            y,x=np.where(first>=q)
            assert len(x)>0
            hit=np.zeros(len(x),bool)
            for d in range(-r,r+1):
                row=y+t+d
                hit|=(row>=0)&(row<HEIGHT)&(second[row.clip(0,HEIGHT-1),x]>=l)
            assert hit.all()

def runs(k,loss):
    intervals=[]
    for s,bad in zip(k,loss):
        edges=np.flatnonzero(np.diff(np.r_[0,bad==0,0])).reshape(-1,2)
        for start,end in edges:
            intervals.append((int(start+LEFT),int(end+LEFT-1),int(s),int(end-start)))
    return sorted(intervals,key=lambda v:(-v[3],v[0],v[2]))

def top_segments(intervals,limit=9):
    # 从最长开始取互不重叠的完整区间。9 列约为 3 个时段。
    # 如两移量给出完全相同区间，选较小者，另列出全部相容移量。
    chosen=[]
    for i,j,k,length in intervals:
        if length<limit:
            break
        if all(j<start or i>end for start,end,_ in chosen):
            chosen.append((i,j,k))
    return sorted(chosen)

def summarize(a,b,k,red,blue,segments,exact):
    report=[]
    for x,y,s in segments:
        cols=slice(x-LEFT,y-LEFT+1)
        nr,nb=[(z[:,cols]>=80).sum() for z in (a,b)]
        miss=(red[:,cols]+blue[:,cols]).sum(1)
        possible='/'.join(map(str,k[miss==0]))
        # 再去掉上下各一行的容差。按同一整数移量记录哪些深色笔画像素没有正好落到浅色笔画上。
        i=int(s-k[0])
        dk,dr,db=exact
        t=int(s-dk[0])
        gap=s*.35/645
        report.append((x,y,y-x+1,s,possible,round(gap,7),nr,nb,red[i,cols].sum(),blue[i,cols].sum(),
                       miss[i-1],miss[i+1],dr[t,cols].sum(),db[t,cols].sum()))
    return report

def sensitivity(rgb,a,b,segments):
    # 固定原区间和整数移量，用不同门限和色相复核，避免每次重选有利区间。
    rr,gg,bb=rgb
    color=(a*((rr>gg+15)&(rr>bb+5)),b*((bb>gg+15)&(bb>rr+15)))
    settings=[('色深',q,l,r,a,b) for q in (60,70,80,90) for l in (20,30,40,50) for r in (0,1)]
    settings.extend([('色深',80,30,2,a,b),('另限色相',80,30,1,*color)])
    rows=[]
    for name,q,l,r,m,n in settings:
        k,red,blue=direct(m,n,q,l,r)
        loss=red+blue
        longest_run=runs(k,loss)[0][3]
        for x,y,s in segments:
            cols=slice(x-LEFT,y-LEFT+1)
            i=s-k[0]
            totals=[(u[:,cols]>=q).sum() for u in (m,n)]
            misses=[z[i,cols].sum() for z in (red,blue)]
            rows.append([name,q,l,r,x,y,s,*totals,*misses,longest_run])
    return rows

def run(source,destination):
    out=Path(destination)
    out.mkdir(exist_ok=True,parents=True)
    rgb=image(source)
    a,b=separate(rgb)
    q,l,r=80,30,1
    print('各列最深色的下限',a.max(0).min(),b.max(0).min())
    M,origin=masks(a,b,q,l,r)
    allbest=longest(M,origin)
    k,red,blue=direct(a,b,q,l,r)
    loss=red+blue
    verify(a,b,q,l,r,M,origin,allbest,k,loss)
    sections=runs(k,loss)
    selected=top_segments(sections)
    exact=direct(a,b,q,l,0)
    report=summarize(a,b,k,red,blue,selected,exact)
    print('不重叠区间')
    for row in report:
        print(*row)
    for minimum in (1,2,3):
        print('水平错开至少',minimum,'列时的最长连续覆盖',max(t[1] for t in allbest if abs(t[0])>=minimum))
    print('前 72 时段内同列最长连续覆盖',max(min(v,286)-u+1 for u,v,_,_ in sections if u<=286))
    save(out/'图5逐像素互盖.csv',
         '起列 末列 长度 选用竖移 相容整数竖移 等效H差 红深色数 蓝深色数 红漏数 蓝漏数 少移一行漏数 多移一行漏数 竖直零容差红漏数 竖直零容差蓝漏数',report)
    save(out/'图5所有同列覆盖.csv','起列 末列 竖移 长度',sections)
    save(out/'图5水平移位对照.csv','水平移量 最长连续列数 红起列 红末列 蓝起列 蓝末列 竖移',allbest)
    save(out/'图5覆盖稳健性.csv',
         '计色方法 深色下限 浅色下限 纵向容差 起列 末列 固定竖移 红深色数 蓝深色数 红漏数 蓝漏数 全图同列最长连续列数',
         sensitivity(rgb,a,b,selected))

if __name__=='__main__':
    if len(sys.argv) not in (2,3):
        raise SystemExit('用法 python3 -B risti_ink.py 论文目录或文献6PDF 输出目录')
    run(sys.argv[1],sys.argv[2] if len(sys.argv)==3 else Path.cwd())
