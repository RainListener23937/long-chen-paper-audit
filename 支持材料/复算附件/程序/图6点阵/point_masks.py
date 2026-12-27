"""文献 [4] 图 6(a)、(d) 的独立网格中心定位。由 point_check.py 调用。
输入为原嵌 RGB 位图。采用旧版 verify.txt 给出的菱形网格参数，不重新拟合。
目标仅为证明哪些网格位置必须有中心，不估计被遮挡的中心数目或重复次数。
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from pypdf import PdfReader

SX, SY, BX, BY = 0.7335574, 0.73333602, 0.30164021, 0.26853206
DIAMOND = [(i,j) for i in range(-2,3) for j in range(-2,3) if abs(i)+abs(j)<=2]
X0, X1 = 10, 921

def read_images(source):
    source = Path(source)
    path = next(source.glob('文献4_*.pdf')) if source.is_dir() else source
    figs = PdfReader(path).pages[7].images
    a, d = [np.asarray(figs[i].image.convert('RGB'), dtype=np.int16) for i in (0,3)]
    assert a.shape == (600,765,3) and d.shape == (603,759,3)
    # 两图底轴位于第 554 行附近，横坐标各从左轴起数。
    return a[:,55:], d[:,49:]

def area(p,b,s,v):
    """各原像素与各源网格格子的投影重合长度。"""
    center = b+s*v[None,:]
    return np.maximum(np.minimum(center+s/2, p[:,None]+.5) -
                      np.maximum(center-s/2, p[:,None]-.5), 0)

def decode(values, rows, ticks, tol):
    """枚举每个原像素下的二值局部掩膜，反复排除违反确定格值的候选。
    lo 为全部可行解必须着色的格，hi 包含任一可行解可能着色的格。
    单格边界只提供必要条件，不能断言所有 hi 可同时实现。
    """
    cols = np.arange(2,682)
    x = np.arange(-3,935)
    h = np.arange(int((554-rows[-1]-1)/SY)-6, int((554-rows[0])/SY)+6)
    wx = area(cols,BX,SX,x)
    wy = area(rows,554+BY,SY,-h)
    size = len(x)*len(h)
    lo = np.zeros(size,np.uint8)
    hi = np.ones(size,np.uint8)
    groups = []
    for n in np.unique((wy>0).sum(1)):
        iy = np.flatnonzero((wy>0).sum(1)==n)
        j = np.where(wy[iy]>0)[1].reshape(-1,n)
        for m in np.unique((wx>0).sum(1)):
            ix = np.flatnonzero((wx>0).sum(1)==m)
            i = np.where(wx[ix]>0)[1].reshape(-1,m)
            w = 255*(wy[iy[:,None],j][:,None,:,None] *
                     wx[ix[:,None],i][None,:,None,:]).reshape(-1,n*m)
            ids = (j[:,None,:,None]*len(x)+i[None,:,None,:]).reshape(-1,n*m)
            vals = values[iy[:,None],cols[ix][None,:]].ravel()
            pats = ((np.arange(2**(n*m))[:,None] >> np.arange(n*m)) & 1).astype(np.uint8)
            possible = abs(w@pats.T-vals[:,None]) <= tol
            # 轴刻度可能含黑色。把其周围全部像素撤出约束，宁可少判中心。
            near = (np.min(abs(rows[iy,None]-np.asarray(ticks)),axis=1)<=3)
            bad = near[:,None] & ((cols[ix]<9)|(cols[ix]>673))[None,:]
            possible[bad.ravel(),:] = True
            assert possible.any(1).all(), '像素无可行解'
            groups.append((ids,pats,possible))
    while True:
        before = (lo!=hi).sum()
        for ids,pats,possible in groups:
            bits = 2**np.arange(pats.shape[1])
            must, may = lo[ids]@bits, hi[ids]@bits
            ns = np.arange(len(pats))[None,:]
            possible &= ((ns&must[:,None])==must[:,None]) & ((ns&may[:,None])==ns)
            assert possible.any(1).all(), '局部约束不相容'
            sums = possible.astype(np.int32)@pats.astype(np.int32)
            np.maximum.at(lo,ids,(sums==possible.sum(1)[:,None]).astype(np.uint8))
            np.minimum.at(hi,ids,(sums>0).astype(np.uint8))
        assert np.all(lo<=hi)
        if (lo!=hi).sum()==before:
            break
    shape = len(h),len(x)
    return lo.reshape(shape).astype(bool),hi.reshape(shape).astype(bool),x,h

def counts(mask):
    # 仅解释边缘留有足够外延的内区，卷绕处不计。
    return np.sum([np.roll(mask,(i,j),(0,1)) for i,j in DIAMOND], axis=0)

@dataclass
class Centers:
    x: np.ndarray
    h: np.ndarray
    possible: np.ndarray
    forced: np.ndarray
    witnesses: np.ndarray

    def cover_witness(self, index, height):
        """返回一格只能由指定中心的菱形覆盖的可见墨迹，便于逐点复核。"""
        for dy,dx in DIAMOND:
            if self.witnesses[height+dy,index+dx]:
                return int(self.x[index+dx]),int(self.h[height+dy])
        raise AssertionError('未找到独占墨格')

def centers(image, panel, tol):
    """同时处理整条目标色带。在未碰到更高青色组的区域只可能出现红、绿、蓝、白。
    纯色叠加按最后覆盖的颜色计。下采样为面积加权，白色分量为 (R+G+B-255)/2。
    A 红点可能被蓝、绿菱形遮挡。D 绿点在蓝点上层。使用这一作图次序假设。
    """
    assert panel in ('A','D')
    is_a = panel == 'A'
    rows = np.arange(330,518) if is_a else np.arange(303,395)
    ticks = [353,420,487] if is_a else [324]
    r,g,b = image[rows].astype(float).transpose(2,0,1)
    white = (r+g+b-255)/2
    lo,hi,x,h = decode((r if is_a else g)-white,rows,ticks,tol)
    # A 的候选菱形不碰确定白格。D 的候选菱形必须有可能全部为绿色。
    allowed = ~decode(white,rows,ticks,tol)[0] if is_a else hi
    possible = counts(allowed)==len(DIAMOND)
    choices = counts(possible)
    witnesses = lo & (choices==1)
    forced = (counts(witnesses)>0) & possible
    safe = ((x[None,:]>=X0)&(x[None,:]<=X1) &
            (h[:,None]>=h[10])&(h[:,None]<=h[-11]))
    assert not (lo & (choices==0) & safe).any(), '无法用菱形覆盖的有效区墨格'
    return Centers(x,h,possible&safe,forced&safe,witnesses)
