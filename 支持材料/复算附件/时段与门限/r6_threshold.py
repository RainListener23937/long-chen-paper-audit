"""[6] 第304页图5与第305页表1。只读取用户本地论文，行列从零计。
运行 python3 -B r6_threshold.py 论文目录或PDF 输出目录
依赖 pypdf、numpy、Pillow。原始 DCT 和 pypdf 图像是同一页的两条解码路径。
"""
import argparse
import csv
import io
import re
from pathlib import Path
from itertools import product
import numpy as np
from PIL import Image
from pypdf import PdfReader

SLOTS = range(6, 283)  # 整个横向窗口在图内 91..889 列，避开坐标轴与刻度
TIMES = (50, 100, 200)
NAMES = ("DECLINE", "DISCOVER")
XAXIS = (81.0, 819.0)  # x(0), x(288)-x(0)。与刻度拟合的对照见读数敏感性表
R = 0.35
PITCH = 645 / 0.35
ROUND = 0.00005
W = (1-R)*R**np.arange(8, -1, -1)   # 由前9期顺序计算，最早权重最小
SHIFTS = range(15 - min(TIMES), 283 - max(TIMES))  # 每次要有前9期、当期与全部六格

def args():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("input", type=Path)
    a.add_argument("out", type=Path)
    opt = a.parse_args()
    p = opt.input
    if p.is_dir():
        p, = p.glob("文献6_*.pdf")
    opt.out.mkdir(parents=True, exist_ok=True)
    return p, opt.out

def save(out, filename, headers, rows):
    with (out / filename).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers.split())
        w.writerows(rows)

def raw(p):
    doc = PdfReader(p)
    pg = doc.pages[10]
    obj = pg["/Resources"]["/XObject"]["/Im0"].get_object()
    assert obj["/Filter"] == "/DCTDecode" and obj["/ColorSpace"] == "/DeviceCMYK"
    im = Image.open(io.BytesIO(obj.get_data()))
    assert im.mode == "CMYK" and im.size == (921, 717) and "/Decode" not in obj
    # 本图 CMYK 的 JPEG 由 Pillow 打开后与 PDF 原始色版相反。绿色由 M,K 两版换算。
    _, inv_m, _, inv_k = np.asarray(im, dtype=np.int32).transpose(2, 0, 1)
    d = 255 - (inv_m * inv_k + 127) // 255
    legacy = 255 - np.asarray(pg.images[0].image.convert("RGB"), dtype=np.int32)[:, :, 1]
    pattern = (r"\b(50|100|200)\s+(0\.\d{4})\s+0\.(65|78)\s+"
               r"(?:un)?detected\s+(0\.\d{4})\s+detected\b")
    parsed = re.findall(pattern, doc.pages[11].extract_text())
    assert len(parsed) == 18, "表1抽取应为18行"
    table = {}
    for row, (nt, h, ref, q) in enumerate(parsed, 1):
        j, t = int(ref == "65"), int(nt)
        table.setdefault((j,t), []).append((row, float(h), float(q)))
    assert all(len(table[j,t]) == 3 and len({r[2] for r in table[j,t]}) == 1
               for j,t in product(range(2), TIMES))
    return {"DCT": d, "pypdf": legacy}, table

def xat(t, axis=XAXIS):
    return axis[0] + axis[1]*t/288

def ticks(d):
    """在上下端的短刻线中，以 (平均 d - 8) 的正部为权重。首项全刻度，此后逐一剔除。"""
    def fit(values, approx, profile):
        centers = []
        for x in approx:
            p = np.arange(x-3, x+4)
            centers.append(np.average(p, weights=np.maximum(profile[p] - 8, 0)))
        for drop in range(-1, len(centers)):
            keep = np.arange(len(centers)) != drop
            k,b = np.polyfit(np.asarray(values)[keep], np.asarray(centers)[keep], 1)
            yield b, k
    x = list(fit([0,50,100,150,200,250,288], [82,224,366,508,650,793,901],
                 d[np.r_[16:23,651:658],:].mean(axis=0)))
    y = list(fit(np.arange(8)/20, [14,106,199,291,383,475,567,659],
                 d[:,np.r_[84:90,893:899]].mean(axis=1)))
    return [(b, k*288) for b,k in x], [(b, b + k*0.35) for b,k in y]

def merge(segments):
    """有限个闭区间的并，端点可重合，保留内部空隙。"""
    out = []
    for a,b in sorted(segments):
        if a > b:
            continue
        if out and out[-1][1] >= a:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a,b))
    return out

def intersect(s,t):
    return merge((max(a,c), min(b,e)) for a,b in s for c,e in t)

def encoded(s):
    return "|".join(f"{lo:g}..{hi:g}" for lo,hi in s)

def rows(d, lo, hi, cutoff):
    use = d[93:591, int(np.ceil(lo)):1+int(np.floor(hi))]
    return (93+np.flatnonzero(use.max(axis=1) >= cutoff)).tolist()

def bands(d,t,axis=XAXIS,cut=50,arms=(2,6),core=100,dx=1.0,dy=3):
    """中心纵坐标为实数。叉号四个方向的支持区间求交，再与中央深色像素的区间求交。"""
    x = xat(t, axis)
    left = rows(d, x-7, x-1, cut)
    right = rows(d, x+1, x+7, cut)
    mid = (min(left + right)+max(left + right))/2
    valid = [(93,590)]
    for side in (left,right):
        for sign in (-1,1):
            a,b = sorted(sign*f for f in arms)
            valid = intersect(valid, merge((y+a,y+b) for y in side))
    if core:
        z = rows(d, x-dx, x+dx, core)
        valid = intersect(valid, merge((y-dy,y+dy) for y in z))
    # 上、下两组笔画分离。以全列区间内最上、最下深色行的中点分组。
    assert not any(a <= mid <= b for a,b in valid)
    return ([p for p in valid if p[1]<mid],[p for p in valid if p[0]>mid])

def windows(d, **kwargs):
    return {t:bands(d,t,**kwargs) for t in SLOTS}

def observed(table):
    return np.array([[table[j,t][0][2] for t in TIMES] for j in (0,1)])

def prediction(z, t):
    """对可行中央行号取外包络，两个纵轴端点分别容许14..15、659..660行。"""
    points = np.array([[(v[-1][1],v[0][0]) for v in z[i]] for i in range(t-9,t)])
    h = 1 - (points - [14,15])/PITCH
    return 0.95*(np.tensordot(W, h, axes=1)+[0,R**9])

def lagcheck(z, q):
    got = []
    targets = 14.5+(1-q/0.95)*PITCH
    tol = 0.5 + ROUND*PITCH/0.95
    for shift in SHIFTS:
        qs = np.array([prediction(z,t+shift) for t in TIMES]).transpose(1,0,2)
        allow = (q+ROUND >= qs[:,:,0]) & (q-ROUND <= qs[:,:,1])
        hits = sum(bool(intersect(z[t+shift][j],[(targets[j,k]-tol,targets[j,k]+tol)]))
                   for j in (0,1) for k,t in enumerate(TIMES))
        got.append([shift,hits,int(allow.sum())])
    return np.array(got)

def left_only(d):
    """只查左侧。每时段允许找到任意一个深度>=50像素，行偏差不超过6。"""
    proof = {}
    for t in TIMES:
        lo,hi = int(np.ceil(xat(t-9)-7)),int(np.floor(xat(t-1)-1))
        divider = 210 if t == 50 else 370
        for j,(top,bot) in enumerate([(24,divider),(divider+1,653)]):
            ys = np.where(d[top:bot+1, lo:hi+1]>=50)[0]+top
            upper = 0.95*((1-R**9)*(1-(ys.min()-6-15)/PITCH)+R**9)
            lower = 0.95*(1-R**9)*(1-(ys.max()+6-14)/PITCH)
            proof[j,t] = [lo,hi,ys.min(),ys.max(),lower,upper]
    # 第191..198期左侧只能到643列，第199期能到645列。分开后上界更紧。
    rect0 = int(d[24:286,618:644].max())
    rect1 = int(d[24:281,618:646].max())
    assert rect0 < 50 and rect1 < 50
    proof[0,200][-1] = 0.95*((1-R)*(1-(275-15)/PITCH)+(R-R**9)*(1-(280-15)/PITCH)+R**9)
    return proof, rect0, rect1

def suffix(d):
    """只要求叉号左右都各有一个 d>=40 的像素，行号不大于中心行。"""
    out = []
    total = 0
    for k in range(1,101):
        t = 200-k
        x = xat(t)
        # 这里只取红线，93..370行，不碰顶端图例
        yl = min(y for y in rows(d,x-7,x-1,40) if y<=370)
        yr = min(y for y in rows(d,x+1,x+7,40) if y<=370)
        total += max(yl,yr)
        out.append([t,k,yl,yr,max(yl,yr),total,total/k,0.95*(1-(total/k-15)/PITCH)])
    return out

def classify(data, interval):
    lo,hi = interval
    outcomes = []
    for row,h,_ in data:
        outcomes.append((row, '检出' if h+ROUND<lo else '未检出' if h-ROUND>hi else '未定'))
    return outcomes

def controls(d,q,mode):
    xa,ya=ticks(d)
    print(mode, '全刻度 x0,跨度', np.round(xa[0],6), '纵轴端点范围',np.min(ya,0),np.max(ya,0))
    variants = [('主读法',{}), ('去中央',dict(core=0)), ('仅看中央3行',None), ('仅看中央5行',None)]
    variants += [(f'叉臂{c}',dict(cut=c)) for c in (35,40,45,55)]
    variants += [('内沿1行',dict(arms=(1,6))), ('横宽1.4',dict(dx=1.4)), ('横宽1.5',dict(dx=1.5)),
                 ('上下4行',dict(dy=4)), ('旧坐标另扩同宽',dict(axis=(81.7,818.9)))]
    variants += [(f'刻度{i}',dict(axis=axis)) for i,axis in enumerate(xa)]
    for name,cfg in variants:
        if cfg is None:
            # 只看中央，允许纵向误差3或5行。按分开的两类取区间。
            radius=3 if name=='仅看中央3行' else 5
            z={}
            for t in SLOTS:
                x=xat(t)
                y=rows(d,x-1,x+1,100)
                mid=(max(y)+min(y))/2
                z[t]=[merge((r-radius,r+radius) for r in y if r<mid),merge((r-radius,r+radius) for r in y if r>=mid)]
            cfg={}
        else:
            z = windows(d,**cfg)
        if not all(a and b for a,b in z.values()):
            raise ValueError((name,[t for t,(a,b) in z.items() if not (a and b)]))
        trial=lagcheck(z,q)
        p = [prediction(z,t) for t in TIMES]
        same = ','.join(map(str,trial[trial[:,1]==6,0]))
        passed = ','.join(map(str,trial[trial[:,2]==6,0]))
        v = [p[0][0,1],p[1][0,0],p[1][1,0],p[2][0,1],p[2][1,1]]
        yield [mode,name,*cfg.get('axis',XAXIS),*v,
               int(trial[trial[:,0]==0,2][0]),int(trial[:,2].max()),passed,same]

def ink_score(d,q,axis=XAXIS):
    """只看每个反推位置横纵各1像素内的最大色深，允许共同平移到图内任一时段。"""
    result=[]
    for shift in range(1-min(TIMES),289-max(TIMES)):
        scores=[]
        for j,k in product((0,1),range(3)):
            x=xat(TIMES[k]+shift,axis)
            y=14.5+(1-q[j,k]/0.95)*PITCH
            block=d[int(np.ceil(y-1)):1+int(np.floor(y+1)),int(np.ceil(x-1)):1+int(np.floor(x+1))]
            scores.append(int(block.max()))
        result.append([shift,*scores,min(scores[:3]),min(scores[3:]),min(scores)])
    return result

def inverse_control(z):
    """若图5画的是预测值，逆推后对所有可行的实测H取外界。"""
    p=np.array([[(1-(v[-1][1]-14)/PITCH,1-(v[0][0]-15)/PITCH) for v in z[t]]for t in SLOTS])
    h=(p[1:]-R*p[:-1,:,::-1])/(1-R)
    return h.min(axis=(0,2)),h.max(axis=(0,2))

def report(pdf,out):
    images,table=raw(pdf)
    q=observed(table)
    bygroup=[]; suffixes=[]; sensitivity=[]; levels=[]; time_rows=[]; ink=[]
    for mode,d in images.items():
        z=windows(d)
        for name,axis in [('主读法',XAXIS),('旧坐标',(81.7,818.9))]:
            yr=ink_score(d,q,axis)
            ink.extend([mode,name,*row]for row in yr)
            print(mode,name,'原位红、蓝及全部的最弱色深',yr[49][-3:],
                  '其他偏移各自最强',np.max([r[-3:]for r in yr if r[0]],0))
        print(mode,'若图中为预测，逆推第6至281期实测范围',inverse_control(z))
        simple,r0,r1=left_only(d)
        su=suffix(d)
        suffixes.extend([mode,*a] for a in su)
        worst=max(su,key=lambda a:a[-1])
        print(mode,'两矩形最大色深',r0,r1,'最差后缀',worst)
        print(mode,'中央矩形 d≤',int(d[93:282,624:648].max()))
        for t,(red,blue) in z.items():
            levels.append([mode,t,xat(t),encoded(red),encoded(blue)])
        changed=[]
        for j,t in product((0,1),TIMES):
            qrange=prediction(z,t)[j]
            data=table[j,t]
            outcome=classify(data,qrange)
            assert classify(data,simple[j,t][-2:]) == outcome
            changed.extend(n for n,flag in outcome if flag!='检出')
            qt=data[0][2]
            y=14.5+(1-qt/0.95)*PITCH
            assert intersect(z[t][j],[(y,y)])
            bygroup.append([mode,NAMES[j],t,qt,'/'.join(str(h) for _,h,_ in data),
                            *simple[j,t],*qrange, y, '/'.join(f'{n}{x}' for n,x in outcome)])
        assert changed == [15]
        trials=lagcheck(z,q)
        time_rows.extend([mode,*a] for a in trials)
        print(mode, '固定时间顺序下改判的表行',changed,'同刻全中偏移',trials[trials[:,1]==6,0],
              '错开时间后递推最多覆盖',trials[:,2].max())
        sensitivity.extend(controls(d,q,mode))
    save(out,'门限与改判.csv',
         '解码 类别 时段 表列门限 实测H 左起列 左末列 左翼首行 左翼末行 仅左下界 仅左上界 标记下界 标记上界 本期反推行 表行号与重判',bygroup)
    save(out,'百个后缀.csv','解码 起始时段 长度 左上首行 右上首行 行号下界 累加下界 平均下界 门限上界',suffixes)
    save(out,'标记行号.csv','解码 时段 列 红色中心可行行 蓝色中心可行行',levels)
    save(out,'门限灵敏度.csv',
         '解码 条件 x0 跨度 红50上界 红100下界 蓝100下界 红200上界 蓝200上界 递推原位相容数 递推最佳相容数 递推六格相容偏移 同刻六格相容偏移',sensitivity)
    save(out,'六处色深.csv','解码 标定 平移量 红50 红100 红200 蓝50 蓝100 蓝200 红最低 蓝最低 全最低',ink)
    save(out,'时段错位.csv','解码 整体平移时段 本期直乘相容数 递推相容数',time_rows)

if __name__=='__main__':
    report(*args())
