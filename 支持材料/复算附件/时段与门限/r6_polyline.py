"""[6] 连续折线的可行性证书。仅输出相容性统计，不输出任何仿造的原始记录。
运行 python3 -B r6_polyline.py 论文目录或PDF 输出目录，另需同目录下的 r6_threshold.py。
"""
import numpy as np
from r6_threshold import args, raw, windows, intersect, merge, save, TIMES, SLOTS

# H 以万分之一为单位，纵坐标以万分之一像素为单位。纵轴来自原刻度拟合值14.2024、1844.0721的取整近似。
def ycoord(h):
    return 142000 + 1844*(10000-h)

def allowed(z,t,j,target):
    h = np.arange(6500,10001, dtype=np.int64)
    # 第100、200期红色门限在通路搜索时不使用。第50期处于白昼窗口外。
    if t in TIMES and (j==1 or t==50):
        q=int(round(target[j,t][0][2]*10000))
        # q=0.95H 的四位舍入，去掉恰好落在半单位处的候选
        h=h[np.abs(95*h-100*q)<50]
    y=ycoord(h)
    mask=np.zeros(y.size,dtype=bool)
    for a,b in z[t][j]:
        mask |= (a*10000<=y) & (y<=b*10000)
    return h[mask]

def slopes(d,u,v,hs0,hs1,cut):
    """返回候选点对的布尔矩阵。整条线每一点的横纵1像素内都须有 d>=cut 的像素。
    x=81+91t/32。横坐标介于整数k与k+1间时，只能使用这两列。每个子段上
    可见纵坐标组成闭区间之并，线段的两个端点必须同在某一个分量中。
    """
    if u>v:
        return slopes(d,v,u,hs1,hs0,cut).T
    assert v==u+1
    x0,x1=81*32+91*u,81*32+91*v
    y0,y1=ycoord(hs0)[:,None],ycoord(hs1)[None,:]
    ok=np.ones((len(hs0),len(hs1)),bool)
    for k in range(x0//32, (x1+31)//32):
        a=max(0,32*k-x0)
        b=min(91,32*(k+1)-x0)
        ya=(91-a)*y0+a*y1
        yb=(91-b)*y0+b*y1
        covered=np.zeros_like(ok)
        ink=np.flatnonzero(d[:, k:k+2].max(axis=1)>=cut).tolist()
        for lo,hi in merge((y-1,y+1)for y in ink):
            covered |= (np.minimum(ya,yb)>=910000*lo)&(np.maximum(ya,yb)<=910000*hi)
        ok &= covered
    return ok

def feasible(d,z,table,levels,cut):
    def vals(t,j):
        return allowed(z,t,j,table)
    def outside(order):
        # 从两端向白昼区间推进，两色分别保留全部可达值。
        out=[]
        for j in (0,1):
            a=vals(order[0],j)
            for u,v in zip(order,order[1:]):
                b=vals(v,j)
                a=b[slopes(d,u,v,a,b,cut).any(axis=0)]
            out.append(a)
        return out
    before=outside(list(range(6,97)))
    after=outside(list(range(282,264,-1)))
    key=lambda i: 3 if i<140 else 1 if i<147 else 0 if i<200 else 1 if i<202 else 2 if i<204 else 3 if i<=261 else 1 if i==262 else 0
    def pair(t):
        diff=levels[key(t)]
        h=np.intersect1d(vals(t,0),vals(t,1)+diff)
        return np.array([h,h-diff])
    def advance(u,v,a,b):
        ok=slopes(d,u,v,a[0],b[0],cut)&slopes(d,u,v,a[1],b[1],cut)
        return b[:,ok.any(axis=0)]
    b=pair(97)
    for j in (0,1):
        b=b[:,slopes(d,96,97,before[j],b[j],cut).any(axis=0)]
    for t in range(98,265):
        b=advance(t-1,t,b,pair(t))
    for j in (0,1):
        b=b[:,slopes(d,264,265,b[j],after[j],cut).any(axis=1)]
    return b.shape[1]

def report(pdf,out):
    images,table=raw(pdf)
    d=np.minimum(*images.values())
    z=windows(d)
    for img in images.values():
        src=windows(img)
        z={t:tuple(intersect(a,b)for a,b in zip(z[t],src[t]))for t in SLOTS}
    # 原始DCT标记容许261归入后一段。若它和262同一水平差，必须让蓝色中心进入444..446行。
    native=windows(images['DCT'])
    blue260=native[260][1]
    blue261=native[261][1]
    assert blue260==[(492,499)] and blue261==[(444,446),(492,495)]
    # 261与262同段的间距至多214行，261红色中心至多在256行。
    assert native[261][0][-1][1]<=256
    assert native[262][1][-1][1]-native[262][0][0][0]<=214
    # 纵向扩大到3行、横向扩大到近2列，核对包含反例中点的整个矩形。
    print('排除261并入后一段，蓝260、261中点的扩宽矩形最大色深',
          {name:int(img[465:476,820:824].max()) for name,img in images.items()})
    output=[]
    for levels in [(1000,1100,1200,1300),(1005,1100,1210,1300),(1005,1105,1205,1305)]:
        for cut in [60,70]:
            n=feasible(d,z,table,levels,cut)
            assert n>0
            red_q=[]
            for t,k in [(100,levels[3]),(200,levels[1])]:
                bh=allowed(z,t,1,table)
                assert len(bh)==1
                rh=int(bh[0])+k
                assert 95*rh%100!=50
                red_q.append((95*rh+50)//100)
            reference=[int(round(table[0,t][0][2]*10000)) for t in (100,200)]
            assert (red_q==reference) == (levels[1]==1100)
            output.append(['|'.join(str(v)for v in levels),cut,len(SLOTS)*2,(len(SLOTS)-1)*2,n,
                           *red_q,'均符合'if red_q==reference else '存在不同'])
    print('构造性检验，末三列为红100、200的门限乘万及核对结果',output)
    print('第50期红、蓝四位数相容例，万分之一为单位',[allowed(z,50,j,table).tolist() for j in (0,1)])
    save(out,'折线可行性.csv','四档间距以万分之一计 线条色深下限 标记位置数 整条线段数 可连通两端的第264期候选对数 红100门限乘万 红200门限乘万 与表核对',output)

if __name__=='__main__':
    report(*args())
