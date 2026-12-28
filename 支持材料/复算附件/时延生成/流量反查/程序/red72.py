"""从文献 [6] 图 5 红线前 24 期反求数段，再检验前六小时的两条曲线。
python3 -B red72.py 项目目录。依赖 NumPy、Pillow、pypdf。
"""
import io, re, sys
from math import ceil, floor
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
import numpy as np
from PIL import Image
from pypdf import PdfReader

chart = None
if '--tex' in sys.argv:
    i = sys.argv.index('--tex')
    chart = Path(sys.argv[i+1])
    del sys.argv[i:i+2]
sys.path.append(str(Path(__file__).resolve().parents[2]))
from normal5 import normal5

paper, = (Path(sys.argv[1])/'论文与专利').glob('文献6_*.pdf')
assert sha256(paper.read_bytes()).hexdigest()=='a9cabc3bb41f9d414fefb5f9772ce8f3196238718598642aeb2c744dcd8094c7'
doc = PdfReader(paper)
page = doc.pages[10]
obj = page['/Resources']['/XObject']['/Im0'].get_object()
jpg = Image.open(io.BytesIO(obj.get_data()))
assert jpg.size==(921,717) and jpg.mode=='CMYK'
_,m,_,k = np.asarray(jpg,dtype=np.int32).transpose(2,0,1)
a = 255-(m*k+127)//255
b = 255-np.asarray(page.images[0].image.convert('RGB'),dtype=np.int32)[:,:,1]
pale,dark = np.minimum(a,b), np.maximum(a,b)
z = normal5(800000)
x = 81 + 91*np.arange(1,73)/32

def ycoord(h):
    return 14.2+1844*(1-h)

def admissible(c=100):
    # y 非整数时，中心纵向一像素内只有 floor(y) 及其下一行。
    rows = np.arange(106,144)
    tests = []
    for v in x[:24]:
        col = pale[:,ceil(v-1):floor(v+1)+1].max(1)
        tests.append(np.maximum(col[rows],col[rows+1])>=c)
    # 用十二位整数记录该高度能放到一小时的哪些位置。
    return (np.array(tests).reshape(2,12,-1)*(1<<np.arange(12))[None,:,None]).sum(1).astype(np.uint16)

def perfect(mm):
    # 每个值要占一个不同的位置，先分配选择最少的值。
    mask = sorted(map(int,mm),key=int.bit_count)
    def visit(j,free):
        if not free:
            return True
        left = mask[j]&free
        while left:
            one = left&-left
            if visit(j+1,free^one):
                return True
            left ^= one
        return False
    return visit(0,4095)

def points(s,left=86,right=146,top=93,bottom=156):
    i,j = np.nonzero(dark[top:bottom+1,left:right+1]>=s)
    return i+top,j+left

def linearea(i,j,x0,x1,y0,y1):
    # 对本像素横向两像素内的整段直线，求纵坐标区间。
    a,b = np.maximum(x0,j-2), np.minimum(x1,j+2)
    u = y0+(a-x0)*(y1-y0)/(x1-x0)
    v = y0+(b-x0)*(y1-y0)/(x1-x0)
    return (a<=b)&(i>=np.minimum(u,v)-2)&(i<=np.maximum(u,v)+2)

def fits(y,opts,i,j):
    # 逐期试放，整点时换一组十二个数。像素集合编码为位串。
    def pack(p):
        return int.from_bytes(np.packbits(p).tobytes(),'little')
    allowed,marks,required = [],[],[]
    for t in range(24):
        st = t//12*12
        q = [r for r in range(st,st+12) if int(opts[r])>>(t%12)&1]
        allowed.append(q)
        marks.append({r:pack((abs(i-y[r])<=5.5)&(abs(j-x[t])<=5.5)) for r in q})
        # 未来的中心最左至 x[t+1]-5.5，未来的线最左至 x[t]-2。
        required.append(pack(j<min(x[t+1]-5.5,x[t]-2)))
    assert required[-1]==pack(np.ones(len(i),bool))

    @lru_cache(None)
    def edge(t,prev,q):
        return pack(linearea(i,j,x[t-1],x[t],y[prev],y[q]))

    @lru_cache(20000)
    def visit(t,last,free,covered):
        if t==24:
            return True
        for q in allowed[t]:
            bit = 1<<(q%12)
            if not free&bit:
                continue
            new = covered|marks[t][q]
            if t:
                new |= edge(t,last,q)
            if required[t]&~new:
                continue
            if visit(t+1,q,(free^bit) or 4095,new):
                return True
        return False
    ok = visit(0,-1,4095,0)
    visit.cache_clear()
    edge.cache_clear()
    return ok

def choose(c=100,s=50):
    masks = admissible(c)
    i,j = points(s)
    # 两小时的内部安全列。第 12、13 期横坐标分别是 115.125、117.96875。
    # 列 87 至 112 不会被第二小时涂到。列 121 至 146 两侧的相邻小时都够不到。
    limits = []
    for lo,hi in ((87,112),(121,146)):
        rows = i[(j>=lo)&(j<=hi)]
        limits.append((int(rows.min())+5.5,int(rows.max())-5.5))
    counts = np.zeros(5,dtype=np.int64)
    hits = []
    for h in (1,.5,.25,.2,.1,1/3,2/3,1.5,2,.05):
        pos = np.flatnonzero(abs(z)<h)
        for sign in (1,-1):
            y = ycoord(.94+sign*(.01/h)*z[pos])
            rows = np.floor(y).astype(np.int16)
            assert np.all(rows!=y) and rows.min()>=106 and rows.max()<=143
            current = np.arange(len(pos)-71)
            counts[0] += len(current)
            options = masks[:,rows-106]
            for hour in (0,1):
                # 先用不依赖排列的必要条件筛一遍。
                fit = np.ones(len(current),dtype=bool)
                union = np.zeros(len(current),dtype=np.uint16)
                low = np.full(len(current),np.inf)
                high = np.full(len(current),-np.inf)
                for slot in range(12*hour,12*(hour+1)):
                    u = options[hour,current+slot]
                    fit &= u!=0
                    union |= u
                    low = np.minimum(low,y[current+slot])
                    high = np.maximum(high,y[current+slot])
                fit &= (union==4095)&(low<=limits[hour][0])&(high>=limits[hour][1])
                current = current[fit]
            counts[1] += len(current)
            for hour in (0,1):
                current = np.asarray([k for k in current
                    if perfect(options[hour,k+12*hour:k+12*(hour+1)])],dtype=int)
                counts[2+hour] += len(current)
            for k in current:
                opts = np.concatenate((options[0,k:k+12],options[1,k+12:k+24]))
                if fits(y[k:k+24],opts,i,j):
                    hits.append((h,sign,int(pos[k]+1)))
            counts[4] = len(hits)
    print('中心及反查色深',c,s,'反查像素数',len(i),'内部列极限',limits)
    print('依次为总数、两小时初筛、第一小时配对、两小时配对、前 24 期反查',counts.tolist())
    print('留下的半宽、符号及首个源序号',hits)
    return hits

def inspect(v,isred=True):
    y = ycoord(v)
    centre,arm,lines = [],[],[]
    for u,w in zip(x,y):
        def hit(a,b,c,d):
            return int(pale[ceil(w+c):floor(w+d)+1,ceil(u+a):floor(u+b)+1].max())
        centre.append(hit(-1,1,-1,1))
        arm.extend(hit(a,b,c,d) for a,b in ((-7,-1),(1,7)) for c,d in ((-6,-2),(2,6)))
    for t in range(71):
        score = 255
        for col in range(floor(x[t]),ceil(x[t+1])):
            frac = (np.array([max(col,x[t]),min(col+1,x[t+1])])-x[t])/(x[t+1]-x[t])
            lo,hi = sorted(y[t]+frac*(y[t+1]-y[t]))
            if lo==hi and lo==floor(lo):
                score = min(score,int(pale[int(lo)-1:int(lo)+2,col:col+2].max()))
            for row in range(floor(lo),ceil(hi)):
                score = min(score,int(pale[row:row+2,col:col+2].max()))
        lines.append(score)
    top,bottom = (93,156) if isred else (260,350)
    i,j = np.mgrid[top:bottom+1,86:283]
    covered = np.zeros_like(i,dtype=bool)
    for t in range(72):
        covered |= (abs(i-y[t])<=5.5)&(abs(j-x[t])<=5.5)
        if t:
            covered |= linearea(i,j,x[t-1],x[t],y[t-1],y[t])
    visible = dark[i,j]
    weak = [(n//4+1,p) for n,p in enumerate(arm) if p<50]
    print('红' if isred else '蓝','中心最低',min(centre),'连线最低',min(lines),'叉臂最低',min(arm),
          '不足 50 的期号和深度',weak,'反查',int((visible>=50).sum()),
          '未覆盖最高色深',int(visible[~covered].max()))
    assert min(centre)>=100 and min(lines)>=60 and visible[~covered].max()<50
    assert weak==([(21,47)] if isred else [])

def shared(values):
    # M[k,t,r] 为第 k 小时第 t 个位置使用本小时第 r 个数时中心附近的最大色深。
    M = np.array([[[pale[ceil(v-1):floor(v+1)+1,ceil(u-1):floor(u+1)+1].max()
                    for v in ycoord(values[k:k+12])] for u in x[k:k+12]]
                  for k in range(0,72,12)])
    for i in (3,4):
        print('小时及其第五位备选序号',i+1,np.flatnonzero(M[i,4]>=100)+1)
    scores = []
    for i in range(6):
        for j in range(i+1,6):
            both = np.minimum(M[i],M[j])
            for cut in sorted(np.unique(both),reverse=True):
                if perfect(((both>=cut)*(1<<np.arange(12))).sum(1)):
                    scores.append(int(cut))
                    break
    print('小时对依字典序排列，共用一个排列时可达到的最高中心下限',scores)
    assert max(scores)==96

def verify(h,sign,first):
    # 下列排列是看完图和表后选出的一组相容例。没有用于上面的红线筛选。
    order = np.array([[6,7,3,8,10,2,9,11,1,12,4,5],
                      [7,9,8,11,5,10,1,4,3,12,2,6],
                      [12,8,7,6,10,2,11,1,4,3,5,9],
                      [2,1,11,12,10,7,9,3,5,8,6,4],
                      [6,9,7,5,12,10,1,8,4,2,3,11],
                      [6,12,9,11,7,4,1,5,10,2,8,3]])
    assert np.all(np.sort(order,axis=1)==np.arange(1,13))
    perm = (order-1+12*np.arange(6)[:,None]).ravel()
    src = first-1+np.flatnonzero(abs(z[first-1:])<h)[:72]
    values = .94+sign*(.01/h)*z[src]
    print('还原源序号范围',src[0]+1,src[-1]+1)
    inspect(values-.10,False)
    shared(values)
    print('以下三种红线只交换两个位置')
    for j in (51,52,57):
        p = perm.copy()
        k, = np.flatnonzero(p==j-1)
        p[[k,49]]=p[[49,k]]
        inspect(values[p])
        print('第 50 期取第',j,'个值，乘 0.95 后',.95*values[j-1])
    q = np.flatnonzero((.95*values>=.89965)&(.95*values<.89975))
    print('乘 0.95 后舍入为 0.8997 的所有序号',q+1)
    assert q.tolist()==[56]
    pattern = r'\b50\s+0\.\d{4}\s+0\.78\s+(?:un)?detected\s+(0\.\d{4})\s+detected\b'
    table = re.findall(pattern,doc.pages[11].extract_text())
    print('原文表列门限',table)
    assert table==['0.8997']*3
    print('用文献 [4] 的五位有效数字时延替换')
    raw = 1.215+.16*z
    T = np.array([float(f'{v:.5g}') for v in raw[src]])
    rank = np.cumsum(raw>=1.10)[src]
    rounded = .94+(T-1.215)/3.2
    print('第 57 项对应源序号、时延序号、毫秒数、门限',src[56]+1,rank[56],T[56],.95*rounded[56])
    inspect(rounded[perm])
    if chart:
        save_red(chart,rounded[perm])

def save_red(path,h):
    """与 bridge.py 相同的原图尺度。裁片 x=82..286，y=98..151。"""
    coords = np.stack((x-81.5,151.5-ycoord(h)),axis=1)
    rows = [' '.join(f'({u:.5f},{v:.5f})' for u,v in part)
            for part in np.split(coords,12)]
    content = r"""% 用时延生成/流量反查/程序/red72.py --tex 生成。左上角从零起算。
\newcommand{\redoriginal}{%
\includegraphics[viewport=82bp 565bp 287bp 619bp,clip,width=\linewidth]{figs/risti5.png}}
\newcommand{\redmodel}{%
\resizebox{\linewidth}{!}{%
\begin{tikzpicture}[x=.04cm,y=.04cm]
\path[use as bounding box] (0,0) rectangle (205,54);
\clip (0,0) rectangle (205,54);
\draw[red!64!blue!84!black,line width=.8pt,line join=round]
 plot[mark=x,mark size=3.7pt,mark options={line width=.86pt}] coordinates {
""" + '\n'.join(rows) + r"""
};
\end{tikzpicture}}}
"""
    with path.open('x',encoding='utf-8') as out:
        out.write(content)

if __name__=='__main__':
    best = choose()
    assert best==[(.2,1,2793)]
    verify(*best[0])
