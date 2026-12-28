"""文献 [4] 图 6。逐行检查共用数的六条单向不等式链，不调用求解器。
本程序与保序界的核对表同目录。运行 python verify_bounds.py [论文目录] [保序界逐步核对.csv]
每条链从首列之前的虚拟起点 s[-1]=0 开始。s[y] 是右图画完第 y 列时累计共用的项数。
"""
import csv, sys
from types import SimpleNamespace
import numpy as np
from scipy.ndimage import binary_erosion
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "程序" / "时延同源"))
from grid import ROOT, DIAM, XS, POS, both, counts
from verify_be import be
from verify_cm import cm

# 左轴起点、跨度、左中心、左截点、右中心、右截点（微秒）、右尺度除以左尺度再乘 15。
PARAM = {"AD": (500,4000,1052,900,4753,4570,18),
         "BE": (1000,5000,1265,1090,8647,8150,20),
         "CM": (1000,9000,1484,1270,12304,11920,23)}
L = np.searchsorted(POS, np.arange(932)) + 1
U = np.searchsorted(POS, np.arange(932), side="right")
CAP = U-L+1


def centres(b, keep, green):
    code = b.colors if hasattr(b, "colors") else b.code
    # 允许全部黑格及轴线挡点，M 的整个图例列带也不作限制。
    hidden = (XS==0) | (XS==931) | getattr(b, "legend", False)
    hits = b.ink & ~hidden[None,:]
    assert not hits[:2].any() and not hits[-2:].any()
    allowed = hidden[None,:] | (code==0) | (hits if green else code!=7)
    # 高度截取区以外全当可用。横向枚举完整菱形，含左右各两格外沿。
    can = binary_erosion(allowed, DIAM, border_value=1)
    can &= keep[:,None] & (XS>=0) & (XS<=931)
    n = counts(can)
    assert not (hits & (n==0)).any()
    must = can & (counts(hits & (n==1))>0)
    return can[:,5:-5],must[:,5:-5]


def evidence(path,t):
    a,d = {"AD":both, "BE":be, "CM":cm}[t](path)
    b,w,m,c,z,r,q = PARAM[t]
    # 统一乘 733 和两个尺度的公分母。所有区间左开右闭，截点本身保留。
    u = (a.h*w+(b-m)*733)*q
    v = (d.h*14000-z*733)*15
    du,dv = w*q,14000*15
    A,D = (c-m)*733*q,(r-z)*733*15
    assert u[0]-du < A and v[0]-dv < D < A < v[-1]
    if t=="AD":
        # 图 6(d) 蓝格四周全绿。按各色逐层绘整枚菱形时，蓝层无法在绿层上。
        x,h=697+5,250-d.h[0]
        assert d.colors[h,x]==4 and all(d.colors[h+i,x+j]==2
                                          for i,j in [(-1,0),(1,0),(0,1),(0,-1)])
    left,ma = centres(a,u>=A,False)
    right,md = centres(d,v>=D,t=="AD")
    compat = ((u[:,None]>=A)&(v[None,:]>=A)&(u[:,None]>v[None,:]-dv)&(v[None,:]>u[:,None]-du))
    # 目标高度可能在反演区域外时，不利用该方向排除任何列。
    right_for_left = (compat.astype(np.int32)@right)>0
    right_for_left[(u>v[-1])|(u-du<v[0]-dv)] = True
    left_for_right = (compat.T.astype(np.int32)@left)>0
    left_for_right[(v>u[-1])|(v-dv<u[0]-du)] = True
    # 右侧独有的值在 [D,A)。这段全部在已解码的高度内。
    must_share = md & ((v-dv)>=A)[:,None]
    can_skip = right[v-dv<A].any(axis=0)
    min_count = np.where(can_skip,must_share.sum(axis=0),CAP)
    max_count = CAP-md[v<A].sum(axis=0)
    assert (min_count<=max_count).all()
    return SimpleNamespace(**locals())


def check(g, chain, lower):
    # 每一行仅引用上一行的不等式和两图的局部中心。
    a,i = -1,0
    assert chain[0][2:] == ["-1","0","起点","",""]
    for _,_,y,k,why,H,X in chain[1:]:
        b,j=int(y),int(k)
        assert 0<=b<=931 and 0<=j<=12000
        if why=="列容量":
            if b>=a:
                v = i+(g.min_count if lower else g.max_count)[a+1:b+1].sum()
            else:
                v = i-(g.max_count if lower else g.min_count)[b+1:a+1].sum()
            assert (v>=j if lower else v<=j)
        elif why=="右必有":
            h,x=int(H)-g.d.h[0],int(X)
            assert 0<=h<len(g.d.h) and 0<=x<=931
            assert b==a+(1 if lower else -1) and g.must_share[h,max(a,b)]
            # 当前右列必有的共用中心，在左图的第一个或最后一个可配列。
            if lower:
                choices = np.flatnonzero(g.left_for_right[h] & (U>i))
                assert choices[0]==x and L[x]>=j
            else:
                choices = np.flatnonzero(g.left_for_right[h] & (L<=i))
                assert choices[-1]==x and U[x]-1<=j
        else:
            assert why=="左必有"
            hs = np.unique(np.array(H.split(),dtype=int)-g.a.h[0])
            x = int(X)
            assert 0<=x<=931 and len(hs)>0 and 0<=hs.min()<=hs.max()<len(g.a.h)
            assert g.ma[hs,x].all()
            if lower:
                # 到 a 已盖完左列 x，所列高度只能在 b 或之前出现。
                assert b<=a and i>=U[x] and j<=L[x]
                assert not g.right_for_left[hs,b+1:a+1].any()
            else:
                # 到 a 尚未进入左列 x，到 b 仍要为所列各高度各留一格。
                # 即使余下的左列从此全部不配对，此界也成立。
                assert a<=b and i<L[x] and j>=U[x]-len(hs)
                assert not g.right_for_left[hs,a+1:b+1].any()
        a,i=b,j
    assert a==931
    return i


def verify(path, file):
    with open(file,encoding="utf-8-sig",newline="") as fp:
        rows=list(csv.reader(fp))[1:]
    for t in PARAM:
        g=evidence(path,t)
        get=lambda label: [z for z in rows if z[:2]==[t,label]]
        lo,hi=check(g,get("下界"),True),check(g,get("上界"),False)
        print(f"{t} 共用 {lo} 至 {hi}，各自独有 {12000-hi} 至 {12000-lo}。")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("本程序用断言逐项检查，请勿关闭 Python 的断言。")
    verify(sys.argv[1] if len(sys.argv)>1 else ROOT/"论文与专利",
           sys.argv[2] if len(sys.argv)>2 else HERE/"保序界逐步核对.csv")

