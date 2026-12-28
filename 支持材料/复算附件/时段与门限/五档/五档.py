"""[6] 第 304 页图 5。核验 204 期五种间距的存在、最长性及各期归属。
用法 python3 -B 五档.py 论文目录或文献6的PDF [复算输出目录]
依赖 NumPy、Pillow、pypdf。相容示例.csv 是存在性证书，不是实测记录。
"""
import csv
import io
import re
from argparse import ArgumentParser
from collections import Counter
from itertools import groupby, product
from pathlib import Path

import numpy as np
from PIL import Image
from pypdf import PdfReader

SLOTS = range(6, 283)
CORE = range(85, 205)
RUN = range(73, 277)
X = lambda t: 81*32 + 91*t  # 横坐标乘 32
ANCHORS = (147, 200, 202, 100, 95)


def save(folder, filename, header, rows):
    if folder is None:
        return
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / filename).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)


def source(path):
    if path.is_dir():
        path, = path.glob('文献6_*.pdf')
    doc = PdfReader(path)
    page = doc.pages[10]
    obj = page['/Resources']['/XObject']['/Im0'].get_object()
    assert obj['/Filter'] == '/DCTDecode' and obj['/ColorSpace'] == '/DeviceCMYK'
    assert '/Decode' not in obj
    jpg = Image.open(io.BytesIO(obj.get_data()))
    assert jpg.size == (921,717) and jpg.mode == 'CMYK'
    # Pillow 打开原 PDF 的 CMYK JPEG 时色版反向。以绿色通道的补数表示笔画深度。
    _,m,_,k = np.asarray(jpg, dtype=np.int32).transpose(2,0,1)
    a = 255 - (m*k+127)//255
    b = 255 - np.asarray(page.images[0].image.convert('RGB'),dtype=np.int32)[:,:,1]
    rec = re.findall(r'\b(50|100|200)\s+0\.\d{4}\s+0\.(65|78)\s+(?:un)?detected\s+0\.(\d{4})\s+detected\b',
                     doc.pages[11].extract_text())
    assert len(rec)==18
    table = {(int(t),int(kind=='65')):int(q) for t,kind,q in rec}
    assert len(table)==6 and all(table[int(t),int(c=='65')]==int(q) for t,c,q in rec)
    return a,b,table


def merge(values):
    out = []
    for l,h in sorted(values):
        if l>h:
            continue
        if out and l<=out[-1][1]:
            out[-1] = (out[-1][0], max(h,out[-1][1]))
        else:
            out.append((l,h))
    return out


def meet(a,b):
    return merge((max(x,u),min(y,v))for (x,y),(u,v) in product(a,b))


def marker_bands(d,t,dy=1,core=100,arm=50):
    """行号是实数，保留全部符合条件的闭区间及孤立点。"""
    x = X(t)
    def hits(a,b,thr):
        patch = d[93:591,-(-(x+32*a)//32):(x+32*b)//32+1]
        return (np.flatnonzero(patch.max(1)>=thr)+93).tolist()
    left,right = hits(-7,-1,arm),hits(1,7,arm)
    mid = min(left+right)+max(left+right)
    z = [(93,590)]
    for side in (left,right):
        z = meet(z,merge((p-6,p-2)for p in side))
        z = meet(z,merge((p+2,p+6)for p in side))
    z = meet(z,merge((p-dy,p+dy)for p in hits(-1,1,core)))
    assert all(2*v<mid or 2*u>mid for u,v in z)
    result = tuple([p for p in z if which(p)] for which in
                   (lambda p:2*p[1]<mid,lambda p:2*p[0]>mid))
    assert all(result)
    return result


def bands(d, **cfg):
    return {t:marker_bands(d,t,**cfg)for t in SLOTS}


def gaps(pair):
    return merge((a-v,b-u)for (u,v),(a,b)in product(*pair))


def projected(pair,intervals):
    """给定若干可能的行差，分别求两个中心的全部投影。"""
    red,blue = pair
    rr = meet(red,merge((u-b,v-a)for (u,v),(a,b)in product(blue,intervals)))
    bb = meet(blue,merge((u+a,v+b)for (u,v),(a,b)in product(red,intervals)))
    assert rr and bb
    return rr,bb


def rectangle_residue(d,z,A=5.5,R=2):
    """有意放宽连线为覆盖两个端点所有可能行、列的矩形。
    残留深色像素必然无法解释。没有残留仅是必要条件。
    """
    covered=np.zeros(d.shape,dtype=bool)
    for i in SLOTS:
        x=X(i)
        for j in (0,1):
            lo,hi = z[i][j][0][0],z[i][j][-1][1]
            covered[int(np.ceil(lo-A)):int(np.floor(hi+A))+1,
                    int(np.ceil(x/32-A)):int(np.floor(x/32+A))+1]=True
            if i<SLOTS[-1]:
                l,h=z[i+1][j][0][0],z[i+1][j][-1][1]
                covered[min(l,lo)-R:max(h,hi)+R+1,
                        -(-(x-32*R)//32):(X(i+1)+32*R)//32+1]=True
    rem=np.where(covered[93:591,104:878],0,d[93:591,104:878])
    r,c=np.unravel_index(rem.argmax(),rem.shape)
    return int(rem[r,c]),int(c)+104,int(r)+93


def classes(z):
    """任意 204 期的连续区间都包含 85 至 204 期。只用这些期收紧五个实数档的外界。"""
    C=[gaps(z[t])for t in ANCHORS]
    assert all(not meet(c,q)for j,c in enumerate(C) for q in C[:j])
    trace=[]
    for t in CORE:
        choices=[k for k,c in enumerate(C)if meet(c,gaps(z[t]))]
        assert choices
    for t in [169,201,146,203,98,94]:
        k,=[k for k,c in enumerate(C)if meet(c,gaps(z[t]))]
        C[k]=meet(C[k],gaps(z[t]))
        trace.append((t,k+1,C[k]))
    return C,trace


def describe(o):
    return '|'.join(f'{u}..{v}'for u,v in o)


def alternatives(d,z,C,threshold=50,A=5.5,R=2):
    """所有不经反证的候选档位，不预设相邻时段要同档。
    每个候选都放宽其他 276 期到各自所有标记位置。
    """
    possible={}
    exclusions=[]
    for t in range(72,278):
        choices=[k for k,c in enumerate(C)if meet(c,gaps(z[t]))]
        assert choices
        if len(choices)==1 and t in RUN:
            possible[t]=choices
            continue
        possible[t]=[]
        for k in choices:
            pair=projected(z[t],C[k])
            peak,x,y=rectangle_residue(d,{**z,t:pair},A,R)
            if peak>=threshold:
                exclusions.append([t,k+1,describe(pair[0]),describe(pair[1]),x,y,peak])
            else:
                possible[t].append(k)
    return possible,exclusions


def remaining(d,z,C,choices):
    """最后三处分别由折线穿白、共用同一档、两侧红线约束排除。"""
    def reject(t,k):
        if k-1 in choices[t]:
            choices[t].remove(k-1)
    # 90 期若为第 3 档，则蓝色中心为 470..475。91 期蓝中心在 485..492。
    blue=projected(z[90],C[2])[1]
    assert blue[0][0]>=470 and blue[-1][1]<=475
    assert z[91][1][0][0]>=485 and z[91][1][-1][1]<=492
    # x=337.5 在两点连线上的比例为 18/91。上下 1 行内能用的整数行至多为 472..479。
    assert 32*337+16-X(90)==18
    assert int(d[472:480,337:339].max())<60
    reject(90,3)
    # 97 期若为第 5 档，只能取至多 255 行。96 期必与它同档。
    assert max(v for u,v in gaps(z[97]))==255 and choices[96]==[4]
    test=projected(z[96],[(0,255)])
    assert test[1][-1][1]<=527 and d[533,351]>=50
    # 在该假设下，由第 95、96 期的标记及连线无法覆盖 (351,533)。
    assert z[95][1][-1][1]<=525 and X(97)>32*351+176
    assert rectangle_residue(d,{**z,96:test})[0]>=50
    reject(97,5)
    # 第 267、269 期已只余第一档。检验假设红色中心过高时的反证像素。
    assert choices[267]==choices[269]==[0] and C[0][0][0]>=184
    trial={**z,268:projected(z[268],C[1])}
    for i,cap,x,y in [(267,227,838,233),(269,224,849,230)]:
        outer=meet(z[i][0],[(0,cap)])
        assert outer
        trial1={**trial,i:(outer,z[i][1])}
        assert d[y,x]>=50 and rectangle_residue(d,trial1)[0]>=50
        assert not can_touch(trial1,x,y)
        # 红线中心大于 cap，蓝线在 cap+184 以下，即其行号更大。
        trial[i]=(z[i][0],meet(z[i][1],[(cap+184,590)]))
        assert trial[i][1]
    assert trial[268][1][0][0]>=416 and d[400,843]>=50
    assert not can_touch(trial,843,400)
    reject(268,2)
    assert all(len(choices[t])==1 for t in RUN)
    assert not choices[72] and not choices[277]
    return {t:choices[t][0]+1 for t in RUN}


def can_touch(z,x,y):
    for i in SLOTS:
        for j in (0,1):
            a,b=z[i][j][0][0],z[i][j][-1][1]
            if abs(32*x-X(i))<=176 and 2*a-11<=2*y<=2*b+11:
                return True
            if i<SLOTS[-1] and X(i)-64<=32*x<=X(i+1)+64:
                c,e=z[i+1][j][0][0],z[i+1][j][-1][1]
                if min(a,c)-2<=y<=max(b,e)+2:
                    return True
    return False


def verify_example(weak,strong,z,C,seq,table):
    """只核对给出的相容位置，不以这些位置限制前面任何一项排除证明。
    行号以万分之一像素为单位，列号以 1/32 像素为单位。
    """
    path=Path(__file__).with_name('相容示例.csv')
    with path.open(encoding='utf-8-sig',newline='')as f:
        vals=list(csv.reader(f))[1:]
    assert [int(r[0])for r in vals]==list(SLOTS)
    y={int(t):(int(red),int(blue))for t,red,blue in vals}
    # 单独核对每一期与目标档和六个表值的相容性。这里才取 0.10 至 0.14。
    for t,s in seq.items():
        k=s+9
        assert y[t][1]-y[t][0]==1844*100*k
        assert any(a*10000<=1844*100*k<=b*10000 for a,b in C[s-1])
    for (t,j),q in table.items():
        # 坐标 y=14.2+1844(1-H)。若按同一期值直接乘 0.95，能得到表里的六格。
        h,r=divmod(y[t][j]-142000,1844)
        assert r==0 and abs(95*(10000-h)-100*q)<50
    for t in SLOTS:
        for j in (0,1):
            assert any(10000*a<=y[t][j]<=10000*b for a,b in z[t][j])
    # 任意开区间 (m,m+1) 内，横向相距不超过 1 的像素只能来自第 m、m+1 列。
    # 线段在这两列中的连续投影必须落在同一段可见行号内。两端都核对，包含列边界。
    for t in SLOTS[:-1]:
        x0,x1=X(t),X(t+1)
        for m in range(x0//32,(x1+31)//32):
            a,b=max(0,32*m-x0),min(91,32*(m+1)-x0)
            ink=np.flatnonzero(weak[:,m:m+2].max(1)>=60).tolist()
            bands0=merge((i-1,i+1)for i in ink)
            for j in (0,1):
                lo,hi=sorted((91-w)*y[t][j]+w*y[t+1][j] for w in (a,b))
                assert any(910000*start<=lo and hi<=910000*end for start,end in bands0)
    # 反向覆盖。这里按真实连线在每一列左右 2 像素内的纵向范围验证，不使用放宽的矩形。
    seen=np.zeros(weak.shape,dtype=bool)
    for t in SLOTS:
        x=X(t)
        for j in (0,1):
            a=y[t][j]
            seen[-(-(a-55000)//10000):(a+55000)//10000+1,
                 -(-(x-176)//32):(x+176)//32+1]=True
            if t==SLOTS[-1]:
                continue
            for m in range(-(-(x-64)//32),(x+91+64)//32+1):
                u=max(0,m*32-x-64)
                v=min(91,m*32-x+64)
                lo,hi=sorted((91-w)*a+w*y[t+1][j] for w in (u,v))
                seen[-(-lo//910000)-2:hi//910000+3,m]=True
    inside=np.s_[93:591,104:878]
    missing=np.where(seen[inside],0,strong[inside])
    assert missing.max()<50
    # 更高的阈值和更宽的覆盖框另列敏感性，不用于推定原始数值。
    print('证书通过 554 个标记、552 条线、六个同一期门限，反查像素数',
          int((strong[inside]>=50).sum()), '未覆盖处最大色深',int(missing.max()))


def wrong_windows(z):
    """把每期允许的间距向外扩成一个实数闭区间。选取互不相交区间给出所需档数下界。"""
    starts=range(6,80)
    for i,j in product(starts,starts):
        if i==j:
            continue
        ranges=[]
        for k in range(204):
            red,blue=z[i+k][0],z[j+k][1]
            ranges.append((blue[-1][1]-red[0][0],blue[0][0]-red[-1][-1],k))
        hit=-1000
        need=[]
        for high,low,k in sorted(ranges):
            if low>hit:
                hit=high
                need.append(k)
        yield i,j,len(need),' '.join(map(str,sorted(need)))


def report(pdf,folder):
    native,decoded,table=source(pdf)
    weak=np.minimum(native,decoded)
    strong=np.maximum(native,decoded)
    z=bands(weak)
    C,trace=classes(z)
    print('五处起始范围',[(t,gaps(z[t]))for t in ANCHORS])
    print('逐一收紧',trace)
    print('五档外界',C)
    assert C==[[(184,186)],[(202,206)],[(220,224)],[(239,242)],[(255,261)]]
    q,excluded=alternatives(weak,z,C)
    print('单像素排除数',len(excluded),'余下歧义',[(t,[k+1 for k in s])for t,s in q.items()if len(s)>1])
    assert not can_touch({**z,96:projected(z[96],[(0,255)])},351,533)
    seq=remaining(weak,z,C,q)
    verify_example(weak,strong,z,C,seq,table)
    grouped=[]
    for k,sub in groupby(RUN,lambda t:seq[t]):
        items=list(sub)
        grouped.append((items[0],items[-1],len(items),k))
    assert len(grouped)==14
    print('连续区段',grouped)
    print('各档期数',dict(sorted(Counter(seq.values()).items())))
    print('第 90 和 91 期之间的空白带最大色深',int(weak[472:480,337:339].max()))
    ctl=list(wrong_windows(z))
    print('错位窗口对、最少所需档数下界',len(ctl),min(r[2]for r in ctl))
    assert len(ctl)==5402 and min(r[2]for r in ctl)==9
    save(folder,'五档归属.csv','时段 红行区间 蓝行区间 蓝减红可行外界 归属档号',
         [[i,describe(z[i][0]),describe(z[i][1]),describe(gaps(z[i])),seq.get(i,'')]for i in SLOTS])
    save(folder,'五档反证.csv','时段 假设档号 红行可能 蓝行可能 反证列 反证行 两解码较小色深',excluded)
    save(folder,'五档分段.csv','起期 止期 期数 档号',grouped)
    save(folder,'五档错位.csv','红色起期 蓝色起期 所需档数下界 互不相交的相对期号从零计',ctl)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('out',type=Path,nargs='?')
    args=ap.parse_args()
    report(args.source,args.out)
