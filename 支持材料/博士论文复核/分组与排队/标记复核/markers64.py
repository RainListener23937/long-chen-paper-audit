"""文献 1 图 6-4。只读原件，输出到指定目录。
python3 -B markers64.py 论文目录或文献1原件 输出目录
依赖 numpy、Pillow、pypdf。idct64.py 放在同级目录。
"""
import csv
from io import BytesIO
from itertools import product, combinations
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from pypdf import PdfReader

# 仅为图面定位，行、列从零起，y 向下。缺失的红边被其他标记遮住。
N = np.array([7,30,50,70,110,130,160,190])
X = np.array([496,557,611,664,771,824,904,984,521])  # 最后一列是图例
EDGE = ['黑方上沿','黑方下沿','红圆上沿','红圆下沿','蓝三角底边']
U = np.array([
    [966,905,863,823,741,711,669,644,611],
    [ -1,913,871,832,748,719,677,652,619],
    [ -1, -1, -1,868,837, -1,792,771,634],
    [ -1,960,930,877, -1,818,801,780,643],
    [977,955,921,888,849,811,786,763,665]])
# 下列三种表只用于检验候选。边缘读取、求解允许取值时不用它们。
INTEGER = np.array([[14,74,115,154,235,264,305,330],
                    [12,28,58,110,140,167,184,205],
                    [11,32,65,98,136,173,198,220]])
EXACT = np.array([INTEGER[0],
                  [12,28,58.12,110.27,139.7,167,184.11,204.6],
                  [11.49,32.395,64.66,97.99,136.415,173.15,198,220]])
# 既有《两图直线中心.csv》物理页 90 的读数，首档未提供。
CENTERS = np.array([
    [np.nan,74.043644,115.026809,153.977794,234.935934,263.933476,304.958648,329.938630],
    [np.nan,28.210282,57.924950,109.984197,140.054652,167.060278,183.933988,205.056101],
    [np.nan,31.963592,65.064386,97.980434,136.014001,172.945311,197.955544,219.878515]])

def write(out,name,fields,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)

def read(path):
    if path.is_dir():
        path, = path.glob('文献1_*.pdf')
    p = PdfReader(path).pages[89]
    obj, = p['/Resources']['/XObject'].get_object().values()
    jpg = obj.get_object().get_data()
    im = Image.open(BytesIO(jpg))
    assert im.size == (1440,2036) and im.format=='JPEG'
    assert all(q==1 for v in im.quantization.values() for q in v)
    assert im.layer == [(1,2,2,0),(2,1,1,1),(3,1,1,1)]
    rgb = np.asarray(im, dtype=np.int32)
    raw = Image.open(BytesIO(jpg))
    raw.draft('YCbCr',raw.size)
    assert raw.mode=='YCbCr'
    Y = 255-np.asarray(raw,dtype=np.int32)[:,:,0]
    r,g,b = rgb.transpose(2,0,1)
    D = (255000-299*r-587*g-114*b)/1000
    return jpg,rgb,Y,D

def axes(rgb):
    # 复用 first64.py 的定标口径。返回全刻度定标和依次删去一道网格的定标。
    gray = 255-rgb.mean(2)
    def centers(sig,approx):
        out = []
        for u in approx:
            i = np.flatnonzero(abs(np.arange(len(sig))-u)<=2)
            out.append(np.average(i,weights=(sig[i]-10).clip(0)))
        return np.array(out)
    xx,yy = np.arange(10)*20,np.arange(7)*50
    gx = centers(np.median(gray[710:976,:],0),477.3+2.668*xx)
    gy = centers(np.median(gray[:,665:1004],1),985.3-1.0224*yy)
    cal = []
    for k in range(-1,17):
        h,v = np.arange(10)!=k,np.arange(7)+10!=k
        sx,bx = np.polyfit(xx[h],gx[h],1)
        sy,by = np.polyfit(yy[v],gy[v],1)
        cal.append([bx,sx,by,-sy])
    return np.array(cal)

def longest_run(profile,threshold):
    # 在绘图区内横向扫过，不传入请求数或预期列号。取最长连续深色区间的两侧交点。
    changes = np.diff(np.r_[0,profile[481:1010]>=threshold,0])
    spans = np.flatnonzero(changes).reshape(-1,2)+481
    lengths = np.diff(spans).ravel()
    j, = np.flatnonzero(lengths==lengths.max())
    assert spans[j,0]>481 and spans[j,1]<1010
    return [u+(threshold-profile[u])/(profile[u+1]-profile[u]) for u in spans[j]-1]

def horizontal(Y,D,cals,out):
    # 手工指定八个黑方所在的行带。首档蓝三角另看第 975 至 977 行。
    base = [966,905,863,823,741,711,669,644]
    def scan(a,h,dy,f):
        z = [longest_run(a[y+3+dy-h:y+4+dy+h].mean(0),255*f) for y in base]
        z += [longest_run(a[y],226*f) for y in [975,976,977]]
        return np.array(z)
    edges = scan(Y,1,0,.5)
    x = edges.mean(1)
    n = (x-cals[0,0])/cals[0,1]
    tests = []
    for a,h,dy,f in product((Y,D),range(2),range(2),(.4,.5,.6)):
        v = scan(a,h,dy,f).mean(1)
        tests.append((v[None,:]-cals[:,0,None])/cals[:,1,None])
    tests = np.vstack(tests)
    lo,hi = tests.min(0),tests.max(0)
    assert np.array_equal(np.rint(lo),np.r_[N,7,7,7])
    assert np.array_equal(np.rint(hi),np.r_[N,7,7,7])
    labels = [f'黑方{y+2}至{y+4}行' for y in base]+[f'首三角{y}行' for y in [975,976,977]]
    write(out,'图6-4横轴复核.csv',['行带','左交点','右交点','中心列','换算请求数','所有设置最小值','所有设置最大值'],
          [[name,*np.round([*e,b,m,l,r],8)] for name,e,b,m,l,r in zip(labels,edges,x,n,lo,hi)])
    print('按所在行带横向扫过。八个黑方与首三角三行的横坐标',n.round(5))
    print('首档黑、蓝换算范围',np.round([lo[0],hi[0],min(lo[8:]),max(hi[8:])],6))

def legend(Y):
    x = np.r_[np.arange(500,513),np.arange(529,543)]
    out = []
    for y in [616,639,663]:
        r = np.arange(y-3,y+4)
        z = (Y[np.ix_(r,x)].mean(1)-4).clip(0)
        out.append(z@r/z.sum())
    return np.array(out)

def read_edges(Y,h=1,dx=0,frac=.5,vertical=True,horizontal=False,record=False):
    # 深度 Y=255−JPEG 亮度。白、黑、红、蓝的参考深度分别取 0、255、179、226。
    # 先在行内平均，再于相邻两行间线性插值。主表不用水平网格订正。
    z = np.full(U.shape,np.nan)
    rows = []
    for k,j in zip(*np.nonzero(U>=0)):
        u = U[k,j]
        c = X[j]+dx
        p = Y[:,c-h:c+h+1].mean(1)
        ink = (255,179,226)[k//2]
        bg = 179 if k==4 and j in (1,2,5) else 0
        if j==6 and vertical:
            bg = p[(667,681,790,804,790)[k]]
        rr = np.arange(u-2,u+4)
        b = np.full(6,bg,dtype=float)
        if horizontal and (k,j) in [(1,3),(3,7)]:
            b = np.median(Y[rr,665:1004],1)
        s = -1 if k in (0,2) else 1
        q = (p[rr]-b)/(ink-b)
        cand = np.flatnonzero((s*(q[:-1]-frac)>=0)&(s*(q[1:]-frac)<0))
        if not len(cand):
            continue
        m = cand[np.argmin(abs(cand-2))]
        a = rr[m]
        z[k,j] = a + (frac-q[m])/(q[m+1]-q[m])
        if record:
            assert a == u
            rows.append([EDGE[k],N[j] if j<8 else '图例',c,u,
                         *(int(v) for v in Y[u,c-1:c+2]),*(int(v) for v in Y[u+1,c-1:c+2]),
                         round(float(bg),6),ink,round(float((ink+bg)/2),6),round(float(z[k,j]),8)])
    return z,rows

def offsets(z,leg,tab,cal):
    # 每种标记取同一个半高或底边偏移，选取使所有可见边最大绝对误差最小的常数。
    a = np.c_[cal[2]-cal[3]*tab,leg]
    r = (z-a[[0,0,1,1,2]]) * np.array([-1,1,-1,1,1])[:,None]
    ans = []
    for g in [r[:2],r[2:4],r[4:]]:
        lo,hi = np.nanmin(g),np.nanmax(g)
        ans.append([(lo+hi)/2,(hi-lo)/2])
    return np.array(ans)

def bound_scores(z,leg,err=.35,zero=(985.2,985.4),pitch=(1.020,1.024),detail=False):
    # 同种同侧边之差约束每对整数。若 d>0，分差在 (d±2 err)/pitch 范围。
    # 另以黑红上下沿中点、蓝色图例给绝对值约束。第 8 个下标表示分值为 0 的参照。
    answer = np.full((3,2,8),np.nan)
    for color,group in enumerate([[0,1],[2,3],[4]]):
        w = np.full((9,9),100000)
        np.fill_diagonal(w,0)
        for k in group:
            for i,j in combinations(np.flatnonzero(np.isfinite(z[k,:8])),2):
                d = z[k,i]-z[k,j]
                assert d>2*err
                lo,hi = (d-2*err)/pitch[1],(d+2*err)/pitch[0]
                w[i,j] = min(w[i,j],int(np.floor(hi)))
                w[j,i] = min(w[j,i],int(-np.ceil(lo)))
        j = [1,3,2][color]
        if color==2:
            middle,margin = z[4,j]-z[4,8]+leg[2],2*err
        else:
            middle,margin = z[group,j].mean(),err
        lo,hi = (zero[0]-middle-margin)/pitch[1],(zero[1]-middle+margin)/pitch[0]
        w[8,j] = int(np.floor(hi))
        w[j,8] = int(-np.ceil(lo))
        # 若 s_j−s_i ≤ a 且 s_k−s_j ≤ b，则 s_k−s_i ≤ a+b。反复传递。
        for m in range(9):
            w = np.minimum(w,w[:,m,None]+w[None,m,:])
        if np.min(np.diag(w))<0:
            raise ValueError('没有相容的整数表')
        start = int(color==1)
        answer[color,0,start:] = -w[start:8,8]
        answer[color,1,start:] = w[8,start:8]
        if detail:
            print(['黑','红','蓝'][color],'锚点',N[j],round(lo,5),round(hi,5),
                  '相容整数的外界',answer[color].T.tolist())
    return answer

def pair_rows(z,err=.35,pitch=(1.020,1.024)):
    # 仅用 10 个差即可查六对红蓝的增量。免去图例、纵轴零点和绝对值设定。
    rows = []
    for k,i,j in [(3,2,3),(2,3,4),(2,4,6),(3,5,6),(2,6,7),
                  (4,0,1),(4,1,3),(4,2,3),(4,3,4),(4,4,5)]:
        d = z[k,i]-z[k,j]
        lo = (d-2*err)/pitch[1]
        hi = (d+2*err)/pitch[0]
        assert np.ceil(lo)==np.floor(hi)
        rows.append([EDGE[k],N[i],N[j],round(d,7),round(lo,7),round(hi,7),int(np.ceil(lo))])
    return rows

def red_first(D,cal,threshold,dx=.25):
    # 第一段两折点列号独立上下浮动 dx。每次都给 351 个纵坐标同样的机会。
    left,right = cal[0]+cal[1]*N[:2]
    valid = []
    for x in (503,511):
        w = (x-left)/(right-left)
        f = np.arange(351)
        pred = f+(28-f)*w
        dev = abs(28-f)*dx/(right-left)
        lo = 985.2-1.024*(pred+dev)
        hi = 985.4-1.020*(pred-dev)
        r = np.flatnonzero(D[:,x]>=threshold)
        ok = ((lo[:,None]<=r+.5)&(hi[:,None]>=r-.5)).any(1)
        valid.append(f[ok])
    return np.intersect1d(*valid)

def marker_contrast(z):
    c = np.array([2,-3,1])
    r = z[2,[3,4,6]]
    b = z[4,[1,2,4]]
    return np.array([c@r,c@b,c@(r+2*b)])

def four_columns(rgb,D,cal,z):
    # 可以事后选任意几条必要条件来反证。列号是从全图筛出的，未用作抽样显著性检验。
    xs = np.array([671,746,813,888])
    rs = np.array([871,849,820,801])
    c = rgb[:,:,0]-rgb[:,:,2]
    for x,r in zip(xs,rs):
        rr = np.arange(627,986)
        q = rr[(D[rr,x]>=45)&(c[rr,x]>0)]
        assert np.array_equal(q,[r]) and D[r,x]>=60 and c[r,x]>=10
        print('第',x,'列红线行',r,'D',D[r,x],'R−B',c[r,x])
    u = cal[0]+cal[1]*N[3:7]
    I = np.eye(4)
    A = []
    for j,x in zip((0,0,1,2),xs):
        p = (x-u[j])/(u[j+1]-u[j])
        A.append((1-p)*I[j]+p*I[j+1])
    w = np.linalg.solve(np.array(A).T,[2,-3,0,1])
    lower = float(w@rs-abs(w).sum()/2)
    b = marker_contrast(z)[1]
    print('红线线性组合权重',w.round(9),'行号组合下界',round(lower,7),
          '精确等差要求蓝边最小偏移误差',round((lower+2*b)/12,7))
    for d in [0,.25,.5]:
        # 更宽的区间界。允许四个横坐标分别偏移 d，直接用两端极值向外推。
        f70lo = 870.5+(671-u[0]-d)*21/75
        f110hi = 849.5-(u[1]-746-d)*21/75
        f110lo = 848.5-(u[1]-746+d)*23/75
        f130hi = 820.5-(u[2]-813-d)*(f110lo-820.5)/(813-u[1]+d)
        f160lo = 800.5-(u[3]-888+d)*(f130hi-800.5)/(888-u[2]-d)
        t = 2*f70lo-3*f110hi+f160lo
        print('横坐标独立偏差',d,'红下界',round(t,7),'蓝边必需误差',round((t+2*b)/12,7))

def sensitivity(Y,D):
    rows = []
    for mode,h,dx,f,v in product(range(2),range(3),[-1,0,1],[.4,.5,.6],[0,1]):
        z,_ = read_edges((Y,D)[mode],h,dx,f,bool(v))
        r,b,t = marker_contrast(z)
        rows.append([['原生亮度','RGB换算'][mode],2*h+1,dx,f,v,r,b,t])
    t = np.array([a[-1] for a in rows])
    assert np.isfinite(t).all()
    print('标记组合灵敏度',len(rows),'组，最低最高',np.round([t.min(),t.max()],6))
    return rows

def run(path,out):
    from idct64 import verify
    out.mkdir(parents=True,exist_ok=True)
    jpg,rgb,Y,D = read(path)
    grid = axes(rgb)
    cal = grid[0]
    print('横轴零点与每项宽度、纵轴零点与每分高度',cal)
    print('含删单根网格的最大最小',grid.max(0),grid.min(0))
    horizontal(Y,D,grid,out)
    z,rows = read_edges(Y,record=True)
    write(out,'图6-4标记原行.csv',
          ['边缘','请求数','中心列','首行','首行左','首行中','首行右','次行左','次行中','次行右',
           '背景','内部','半高','线性半高位置'],rows)
    write(out,'图6-4十个差.csv',['边缘','左请求数','右请求数','相距像素','分差下界','分差上界','唯一整数'],
          pair_rows(z))
    leg = legend(Y)
    print('图例线身中心',leg)
    answer = bound_scores(z,leg,detail=True)
    for e in [.33,.35,.37]:
        o = bound_scores(z,leg,err=e)
        assert np.allclose(o,answer,equal_nan=True)
    for score in answer.transpose(1,0,2):
        assert np.array_equal(score[np.isfinite(score)],INTEGER[np.isfinite(score)])
    for t in [40,45,50,55,60]:
        r = red_first(D,cal,t)
        assert np.array_equal(r,[12])
        print('503、511 列门限',t,'首红相容整数',r)
    alt = INTEGER.copy()
    alt[2,7] -= 1
    corr = read_edges(Y,horizontal=True)[0]
    for name,m in [('整数',INTEGER),('已有线身中心',CENTERS),('已有精确等差例',EXACT),('仅蓝末点改成219',alt)]:
        a = offsets(z,leg,m,cal)
        print(name,'各自最佳固定偏移及最大误差',a.round(6).tolist(),
              '另扣水平网格后的最大误差',offsets(corr,leg,m,cal)[:,1].round(6))
    assert offsets(z,leg,INTEGER,cal)[:,1].max()<=.33
    assert offsets(z,leg,alt,cal)[:,1].max()<=.4
    r,b,t = marker_contrast(z)
    print('红、蓝、红加两倍蓝三组行号组合',np.round([r,b,t],8),
          '精确等差所需偏差下界',round(t/18,8))
    six = [(868,664,89.5),(837,771,89.5),(792,904,103),
           (955,557,202.5),(921,611,202.5),(849,771,113)]
    verify(jpg,Y,six)
    four_columns(rgb,D,cal,z)
    write(out,'图6-4标记灵敏度.csv',['深度','列宽','横移','内外分界','扣竖网格','红组合','蓝组合','合计'],
          sensitivity(Y,D))

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
