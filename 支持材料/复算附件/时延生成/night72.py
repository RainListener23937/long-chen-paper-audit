"""仅由 normal5.py 前向计算，逐项核对 [6] 图 5 前六小时的蓝线、表 1 和 [4] 的位置。"""
from pathlib import Path
from math import floor, ceil
from hashlib import sha256
import io
import re
import sys
import numpy as np
from PIL import Image
from pypdf import PdfReader

root = Path(sys.argv[1])
# 与 normal5.py 同目录时只需给项目根目录。只读核稿可另给该程序所在目录。
if len(sys.argv) > 2:
    sys.path.insert(0, sys.argv[2])
from normal5 import normal5

z = normal5(800000)
K = 2792 + np.flatnonzero(abs(z[2792:]) < .2)[:72]
H = .84 + .05*z[K]
x = 81 + 819*np.arange(1, 73)/288
index = np.cumsum(1.215+.16*z >= 1.10)[K]
assert (index[0], index[49], index[-1]) == (2150, 2347, 2450)
assert np.allclose(1.215+.16*z[K], 1.215+3.2*(H-.84), rtol=0, atol=1e-14)
print('第 1、50、72 期的源序号（从 1 起算）', K[[0,49,71]]+1, '对应 [4] 序号', index[[0,49,71]])
print('第 50 期', z[K[49]], H[49], 1.215+.16*z[K[49]])

# 改用 [4] 实际重画时的五位有效数字，不逐项指定位置。
w = 1.215+.16*z
source = np.flatnonzero(w >= 1.10)[:12000]
T = np.array([float(f'{t:.5g}') for t in w[source]])
j = np.arange(2149,2450)
sel = j[(T[j]>1.183) & (T[j]<1.247)]
assert np.array_equal(source[sel],K)
G = .84+(T[sel]-1.215)/3.2
print('从 [4] 的 301 项筛得',len(sel),'项。第 2347 项及对应 H',T[sel[49]],G[49])
print('由此计算第 50 期当期值乘 .95',.95*G[49])
print('两种算法纵向相差最多',abs(G-H).max()*1844,'像素')

# [6] 第 304 页原始嵌图。直接取 JPEG 色版和 pypdf 解码，沿用附录 U 的色深。
paper, = (root/'论文与专利').glob('文献6_*.pdf')
assert sha256(paper.read_bytes()).hexdigest() == 'a9cabc3bb41f9d414fefb5f9772ce8f3196238718598642aeb2c744dcd8094c7'
doc = PdfReader(paper)
page = doc.pages[10]
obj = page['/Resources']['/XObject']['/Im0'].get_object()
jpg = Image.open(io.BytesIO(obj.get_data()))
assert jpg.size == (921,717) and jpg.mode == 'CMYK'
_, m, _, k = np.asarray(jpg, dtype=np.int32).transpose(2,0,1)
a = 255 - (m*k+127)//255
b = 255 - np.asarray(page.images[0].image.convert('RGB'), dtype=np.int32)[:,:,1]
d = np.minimum(a,b)

def strongest(u, v, left, right, top, bottom):
    return int(d[ceil(v+top):floor(v+bottom)+1,ceil(u+left):floor(u+right)+1].max())

def check(values):
    y = 14.2+1844*(1-values)
    centres, arms, lines = [], [], []
    for u,v in zip(x,y):
        centres.append(strongest(u,v,-1,1,-1,1))
        for left,right in ((-7,-1),(1,7)):
            for top,bottom in ((-6,-2),(2,6)):
                arms.append(strongest(u,v,left,right,top,bottom))
    for i in range(71):
        score = 255
        for j in range(floor(x[i]), ceil(x[i+1])):
            # 每个开单位方格只有四角像素可以覆盖内部。沿途每格检查，顺带覆盖边界。
            s = (np.array([max(j,x[i]),min(j+1,x[i+1])])-x[i])/(x[i+1]-x[i])
            lo,hi = sorted(y[i]+s*(y[i+1]-y[i]))
            if lo == hi and lo == floor(lo):
                score = min(score, int(d[int(lo)-1:int(lo)+2,j:j+2].max()))
            for r in range(floor(lo),ceil(hi)):
                score = min(score, int(d[r:r+2,j:j+2].max()))
        lines.append(score)
    for label,items,cut in [('中心',centres,100),('四臂',arms,50),('连线',lines,60)]:
        print(label, len(items), '最小色深', min(items), '要求', cut)
        assert min(items) >= cut

    # 反向检查两种解码任一显色的笔画，避开坐标轴和第 73 期。
    I,J = np.mgrid[260:351,86:283]
    covered = np.zeros(I.shape, dtype=bool)
    for i,(u,v) in enumerate(zip(x,y)):
        covered |= (abs(I-v)<=5.5) & (abs(J-u)<=5.5)
        if i == 71:
            break
        p,q = np.maximum(u,J-2),np.minimum(x[i+1],J+2)
        r = v+(p-u)*(y[i+1]-v)/(x[i+1]-u)
        s = v+(q-u)*(y[i+1]-v)/(x[i+1]-u)
        covered |= (p<=q) & (np.minimum(r,s)-2<=I) & (np.maximum(r,s)+2>=I)
    ink = np.maximum(a,b)[I,J]
    print('反查深色像素', int((ink>=50).sum()), '漏盖', int(((ink>=50)&~covered).sum()),
          '未覆盖最高色深', int(ink[~covered].max()))
    assert int((ink>=50).sum()) == 3153 and ink[~covered].max() < 50


print('由未舍入的正态项作图')
check(H)
print('改用 [4] 中五位有效数字的重画时延')
check(G)
nextindex = 2792 + np.flatnonzero(abs(z[2792:])<.2)[72]
nextH = .84+.05*z[nextindex]
nextdepth = strongest(81+819*73/288,14.2+1844*(1-nextH),-1,1,-1,1)
print('直接续至第 73 期，源序号、H、中心最高色深',nextindex+1,nextH,nextdepth)
assert nextdepth < 100

# 选规则时看过图。本项另问在有限的比较范围内，最初几个中心是否已足够选出唯一一组。
counts = np.zeros(13,dtype=np.int64)
for h in (1,.5,.25,.2,.1,1/3,2/3,1.5,2,.05):
    pos = np.flatnonzero(abs(z)<h)
    for sign in (1,-1):
        yy = 14.2+1844*(1-(.84+sign*(.01/h)*z[pos]))
        starts = np.arange(len(pos)-71)
        counts[0] += len(starts)
        for i in range(5,17):
            v = yy[starts+i]
            rows = d[:,ceil(x[i]-1):floor(x[i]+1)+1].max(axis=1)
            ok = (rows[np.ceil(v-1).astype(int)]>=100) | (rows[np.floor(v+1).astype(int)]>=100)
            ok |= rows[np.floor(v).astype(int)]>=100
            starts = starts[ok]
            counts[i-4] += len(starts)
        if len(starts):
            print('余下候选，截距 0.84，半宽参数、方向、首序号（从 1 起算）', h,sign,pos[starts]+1)
            assert h == .2 and sign == 1 and pos[starts].tolist() == [2792]
print('总数及检查第 6 至 17 期中心后尚余', counts.tolist())
assert counts[-1] == 1

# 最后才打开表 1。
q = .95*H[49]
history = np.array([0.,1.])
for v in H[:49]:
    history = .65*v+.35*history
history *= .95
print('当期乘 0.95',q,'先取四位后再乘',round(float(H[49]),4)*.95)
print('只用前 49 期的递推结果',format(history[0],'.10f'),format(history[1],'.10f'))
pattern = r'\b50\s+0\.\d{4}\s+0\.65\s+(?:un)?detected\s+(0\.\d{4})\s+detected\b'
actual = re.findall(pattern,doc.pages[11].extract_text())
print('表 1 第 50 期蓝色类的门限',actual)
assert actual == [f'{q:.4f}']*3 == [f'{.95*G[49]:.4f}']*3
assert .79429 < history[0] <= history[1] < .79430
