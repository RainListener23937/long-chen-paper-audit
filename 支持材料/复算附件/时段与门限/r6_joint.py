"""[6] 把图5当作逐时段观测。连续系数和整期对齐量同时放开，用整数区间排除。
需同目录的 r6_threshold.py。运行 python3 -B r6_joint.py 论文目录或PDF 输出目录。
"""
from fractions import Fraction as F
import numpy as np
import r6_threshold as t

UNIT = 2_580_000_000  # 0.95、0.35/645 和门限四位舍入区间可同时精确表示
FULL = UNIT*95//100
TOL = UNIT//20_000
STEPS = (20,200,2000)
SHIFTS = np.arange(-49,89,dtype=np.int64)

def bands(z,j):
    # 0.95*H 的定标外界。图两端、序列起点以前不收紧到图上。
    lo = np.zeros(300,dtype=np.int64)
    hi = np.full_like(lo,FULL)
    for k in t.SLOTS:
        u = z[k][j]
        lo[k] = 190_000*(12_900 - 7*(u[-1][1]-14))
        hi[k] = 190_000*(12_900 - 7*(u[0][0]-15))
    return lo,hi

def possible(z,j,table,margin=0,periodic=False):
    x,y = bands(z,j)
    goal = {i:round(10_000*table[j,i][0][2])*(UNIT//10_000)for i in t.TIMES}
    shift = np.arange(288,dtype=np.int64) if periodic else SHIFTS
    cell = np.zeros_like(shift)
    denom=1
    for m in STEPS:
        factor=m//denom
        shift=np.repeat(shift,factor)
        cell=(cell[:,None]*factor+np.arange(factor)).ravel()
        denom=m
        # 只用第42期至第200期。第41期状态独立放宽至全部范围。
        lo,hi=np.zeros_like(cell),np.full_like(cell,FULL)
        for i in range(42,201):
            k=(shift+i-1)%288+1 if periodic else np.maximum(shift+i,0)
            # a 属于闭区间 [cell/m,(cell+1)/m]。区间内每步甚至可另选系数。
            u=x[k]-lo
            v=y[k]-hi
            lo=lo+(u*cell+np.minimum(u,0))//m-margin
            hi=hi+(v*cell+np.maximum(v,0)+m-1)//m+margin
            if i in goal:
                np.maximum(lo,goal[i]-TOL,out=lo)
                np.minimum(hi,goal[i]+TOL,out=hi)
                mask=lo<=hi
                shift,cell,lo,hi=shift[mask],cell[mask],lo[mask],hi[mask]
    return set(zip(shift.tolist(),cell.tolist()))

def describe(ok):
    return '|'.join(str(s) for s in sorted({s for s,_ in ok}))

def minimum(ok,s=0):
    return min(c for i,c in ok if i==s)/STEPS[-1]

def sensitivity(d):
    yield '主读法',t.windows(d),0
    yield '每步另放宽0.0001',t.windows(d),2*TOL
    yield '竖向1至6行',t.windows(d,arms=(1,6)),0
    for cut in [30,40,55]:
        yield f'叉臂{cut}',t.windows(d,cut=cut),0
    yield '中央横宽1.5',t.windows(d,dx=1.5),0
    bare=t.windows(d,core=0)
    yield '去中央',bare,0
    # 只恢复第51期红色中央一个位置。
    trial={k:list(row) for k,row in bare.items()}
    trial[51][0]=t.bands(d,51)[0]
    yield '中央只查红51',trial,0
    old=t.windows(d,axis=(81.7,818.9))
    yield '旧坐标另扩同宽',old,0
    # 仅红199左上笔画。两种标定的中心都在(646,648)，左移2至6列在640..645。
    trial={k:list(row) for k,row in old.items()}
    floor=min(t.rows(d,640,645,50))+2
    trial[199][0]=t.intersect(trial[199][0],[(floor,370)])
    yield '旧坐标加红199左上界',trial,0
    for i,axis in enumerate(t.ticks(d)[0]):
        yield f'刻度{i}',t.windows(d,axis=axis),0

def cents(table,z):
    # 此节只在共用a、最近十期观测红蓝差依次为九个0.10和一个0.11时使用。
    q=lambda j,i:F(round(table[j,i][0][2]*10_000),10_000)
    ratio=F(95,100)
    tol=F(1,20_000)
    r0=F(137,1000)  # 前一检验给 r<=.1365，略作放宽
    target=q(0,200)-q(1,200)-2*tol
    r1=(ratio*F(11,100)-target+ratio*F(11,10)*r0**10)/(ratio*F(1,100))
    assert r1<F(1053,100000)
    print('加入最近十期整百分位差，a 的保守下界',float(1-r1))
    low=lambda y:ratio*(1-F(35*(y-14),64_500))
    high=lambda y:ratio*(1-F(35*(y-15),64_500))
    assert z[199][0][0][0]>=283 and z[199][0][-1][-1]<=285
    assert z[198][0][0][0]>=288 and z[198][0][-1][-1]<=291
    # 若蓝200 >= .7545，利用同档关系和红色观测下界，可以反推蓝门限过高。
    r=F(1053,100000)
    a=ratio*F(7545,10_000)
    b=low(285)-ratio/10
    c=low(291)-ratio/10
    assert a>b>c>0
    blue=(1-r)*(a+r*b+r*r*c)
    assert blue>q(1,200)+tol
    print('蓝200若不低于0.7545，其门限下界',float(blue))
    # Q_R,199 <= F(283)，因 (1-r)[F(283)+rF(288)]+r²*0.95 不大于 F(283)。
    assert high(288)-high(283)+r*(ratio-high(288))<0
    assert high(283)<ratio*F(8643,10_000)<q(0,200)-tol
    # 再加200期观测本身恰是四位小数的条件，只剩蓝 .7544、红 .8644。
    maxq=ratio*F(8644,10_000)
    r2=(maxq-q(0,200)+tol)/(maxq-high(283))
    print('再加第200期观测为四位小数，a 的下界',float(1-r2))
    for j in (0,1):
        y=z[99][j]
        floor=(1-r2)*low(y[-1][1])
        ceil=high(y[0][0])+r2*(ratio-high(y[0][0]))
        hmin=min((q(j,100)-tol-r*ceil)/(1-r) for r in (0,r2))/ratio
        hmax=max((q(j,100)+tol-r*floor)/(1-r) for r in (0,r2))/ratio
        h=[v for v in range(6500,10_001) if hmin*10_000<=v<=hmax*10_000]
        assert h==[[8454],[7154]][j]
        print('第100期',t.NAMES[j],float(hmin),float(hmax),h[0]/10_000)

def report(pdf,out):
    images,table=t.raw(pdf)
    records=[]
    for mode,d in images.items():
        for name,z,margin in sensitivity(d):
            red,blue=(possible(z,j,table,margin)for j in (0,1))
            same=red&blue
            shifts={a for a,_ in red}&{b for b,_ in blue}
            records.append([mode,name,describe(red),describe(blue),
                 '|'.join(map(str,sorted(shifts))),describe(same),minimum(red),minimum(blue),minimum(same)])
            if name=='主读法':
                print(mode,records[-1])
                assert shifts=={0} and minimum(same)>=.8635
                cyc=[possible(z,j,table,periodic=True) for j in (0,1)]
                assert describe(cyc[0]&cyc[1])=='0'
                print('若每日原样重放且不重置状态，288种共同平移与共同系数的剩余移量',describe(cyc[0]&cyc[1]))
                cents(table,z)
    t.save(out,'系数与对齐.csv',
           '解码 条件 红可剩移量 蓝可剩移量 系数可分开时共同移量 共用系数时共同移量 零移红系数下界 零移蓝系数下界 零移共同系数下界',records)

if __name__=='__main__':
    report(*t.args())
