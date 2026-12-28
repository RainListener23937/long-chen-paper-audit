"""文献 [4] 图 6。独立筛选时只打开图 6 的嵌图。先以中段识别参数，再验两端与全部连续起点。"""
from argparse import ArgumentParser
from pathlib import Path
import csv
import os
import sys
import subprocess
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

BASE = Path(__file__).resolve().parent
N = 12000
STREAM = 800000
BLOCKS = 65
TRAIN = (265, 575, 189, 427)
LEFT = (10, 249, 2, 188)
RIGHT = (591, 921, 428, 681)
LABELS = [p+q for p in "abcd" for q in ("红","蓝","绿","青","紫")]
# 毫秒乘 10^5 后的纵轴下沿和跨度。
ZERO = np.repeat([50000,100000,100000,0], 5)
SPAN = np.repeat([400000,500000,900000,1400000], 5)
X = 931*np.arange(1, N+1)//N


def support_path(paper, extra):
    dirs = [extra, BASE] if extra else [BASE]
    for root in (paper.resolve(), BASE):
        for r in (root,*root.parents):
            for mid in (r/'支持材料'/'复算附件',r):
                q = mid/'程序'/'时延同源'
                if (q/'grid.py').is_file() and (q.parent/'图6点阵'/'point_masks.py').is_file():
                    dirs.append(q)
    for d in dirs:
        if (d/'grid.py').is_file():
            sys.path.insert(0, str(d))
            return
    raise FileNotFoundError("请用 --grid 指定原复算附件中 grid.py 所在目录")


def read_paper(path,region):
    """只把本段像素列传给反解函数。三次读取时彼此不共享反解状态。"""
    if path.suffix.lower()=='.npz':
        assert region==TRAIN
        with np.load(path,allow_pickle=False) as f:
            assert f.files==list('abcd')
            crops = [f[col] for col in 'abcd']
            assert all(c.ndim==3 and c.shape[1:]==(239,3) and c.dtype==np.uint8 for c in crops)
            return crops
    from pypdf import PdfReader
    from grid import X0
    if (path/'论文与专利').is_dir():
        path = path/'论文与专利'
    if path.is_dir():
        path = next(path.glob('文献4_*.pdf'))
    doc = PdfReader(path)
    cols = region[2:]
    crops = []
    for p,im in enumerate(doc.pages[7].images):
        left,right = X0[p]+cols[0],X0[p]+cols[1]+1
        crops.append(np.asarray(im.image.crop((left,0,right,im.image.height)).convert('RGB')))
    assert len(crops)==4
    return crops


def read_stream():
    from normal5 import normal5
    z = np.asarray(normal5(STREAM),dtype=np.float64)
    assert z.shape==(STREAM,) and np.isfinite(z).all()
    return z


def local(img, panel, region):
    """按原附件 controls.pick 的判据，只取某一段实际像素，不向相邻段借像素。"""
    from grid import decode, Y0, counts, DIAMOND
    left,right,cl,cr = region
    base = [(330,518),(365,541),(388,542),(320,505)]
    top = [(22,329),(16,323),(20,315),(22,281)]
    cols = np.arange(cl,cr+1)
    x = np.arange(left-14,right+15)
    valid = (x>=left)&(x<=right)
    for layer in [0,3,4]:
        if layer==4 and left<255:  # 紫色起段有图例
            yield np.empty((0,2),dtype=int)
            continue
        low,high = base[panel] if layer==0 else top[panel]
        if layer==3:
            low = 140
        rows = np.arange(low,high)
        r,g,b = img[rows,:].transpose(2,0,1).astype(float)
        ticks = np.linspace(554,16.5,[9,11,10,8][panel])
        yy = rows-Y0[panel]+554
        near = np.min(abs(yy[:,None]-ticks),axis=1)<=3
        omit = near[:,None]&((cols<9)|(cols>673))[None,:]

        def sep(w):
            return decode(w,yy,cols,x,2,omit)

        if layer==0:
            white = (r+g+b-255)/2
            lower,upper,h = sep(white)
            red,blue,green = sep(r-white),sep(b-white),sep(g-white)
            bands = [(red[0],~lower),(blue[0],~(lower|red[0])),(green[0],green[1])]
        elif layer==3:
            ri,_,h = sep(255-r)
            wi = sep(r+g-255)[0]
            bands = [(ri,~wi)]
        else:
            lo,hi,h = sep(255-g)
            bands = [(lo,hi)]
        for must,can in bands:
            ok = counts(can)==len(DIAMOND)
            n = counts(ok)
            assert not (must[10:-10,valid]&(n[10:-10,valid]==0)).any()
            forced = (counts(must&(n==1))>0)&ok
            row,col = np.nonzero(forced[10:-10,valid])
            yield np.c_[x[valid][col],h[10:-10][row]]


def read_centers(paper, region):
    imgs = read_paper(paper,region)
    return [t for panel,img in enumerate(imgs) for t in local(img,panel,region)]


def height(i,t):
    """先保留五位有效数字，后用整数算上取整格高。本搜索的 t 均大于 0.1。"""
    assert np.min(t)>.1 and np.max(t)<100
    unit = np.where(t<1,1,np.where(t<10,10,100))
    val = t*(100000//unit)
    integer = np.rint(val).astype(np.int64)*unit
    # 恰近十进制中点，按浮点数本身的五位有效数字输出。
    near = np.abs((val-np.floor(val))-.5)<1e-8
    if near.any():
        integer[near] = [round(float(format(a,'.5g'))*100000) for a in t[near]]
    return (((integer-ZERO[i])*733+SPAN[i]-1)//SPAN[i]).astype(np.int16)


def raw(i,z,m,s,c):
    t = m+s*z
    pos = np.flatnonzero(t>=c)
    return height(i,t[pos]),pos


def hits(ev,y):
    """只查精确格。每个必有中心最多贡献一分，不要求恢复遮住的或重复的点。"""
    if not len(ev):
        return 0
    lo = (ev[:,0]*N+930)//931-1
    hi = ((ev[:,0]+1)*N+930)//931-1
    at = lo[:,None]+np.arange(13)
    return int(((at<hi[:,None])&(y[at]==ev[:,1,None])).any(1).sum())


def anchors(ev):
    """中段分八段。各段按高到低、同高从左到右排序，加全段最低一格。"""
    chunks = np.array_split(np.arange(265,576),8)
    high = []
    for part in chunks:
        a = ev[(ev[:,0]>=part[0])&(ev[:,0]<=part[-1])]
        high.append(a[np.lexsort((a[:,0],-a[:,1]))[:3]])
    low = ev[np.lexsort((ev[:,0],ev[:,1]))[0]]
    tiny = np.vstack([[a[0] for a in high],low,[a[1] for a in high],[a[2] for a in high]])
    assert len(np.unique(tiny,axis=0))==25
    return tiny


def extra_low(ev):
    lows = []
    for part in np.array_split(np.arange(265,576),8):
        a = ev[(ev[:,0]>=part[0])&(ev[:,0]<=part[-1])]
        lows.append(a[np.lexsort((a[:,0],a[:,1]))[0]])
    return np.array(lows)


def fit(exe,z,ev,out):
    """给外部筛选器的输入只有固定数列、坐标轴及每组 25 格。"""
    cells = [anchors(t) for t in ev]
    lows = [extra_low(t) for t in ev]
    chunks = [z.tobytes()]
    for i,a in enumerate(cells):
        chunk = np.r_[ZERO[i],SPAN[i],a.ravel()].astype(np.int32)
        chunks.append(chunk.tobytes())
    labels = ['通道']+[f"段{j}最高" for j in range(1,9)]
    labels += [f"段{j}次高" for j in range(1,9)]+[f"段{j}第三高" for j in range(1,9)]
    proofs = [[LABELS[i]]+[f'{x}/{h}' for x,h in np.delete(a,8,axis=0)] for i,a in enumerate(cells)]
    labels += [f'段{j}最低' for j in range(1,9)]
    for i,row in enumerate(proofs):
        row.extend(f'{x}/{h}' for x,h in lows[i])
        assert len(set(row[1:]))==32
    save(out,'筛选格.csv',' '.join(labels),proofs)
    print("每组取各段前三高格和最低格，初筛先用其中 25 格",flush=True)
    proc = subprocess.run([str(exe.resolve())],input=b''.join(chunks),stdout=subprocess.PIPE,check=True)
    candidates = sorted([list(map(int,line.split())) for line in proc.stdout.splitlines()])
    fits = [[] for _ in ev]
    record = []
    for i,k,m,j,q in candidates:
        mu,s,c = m/1000,j/100,q/100
        t = mu+s*z[k*N:]
        t = t[t>=c][:N]
        assert len(t)==N
        # 保留序号不变。仅高度可能进入观察区的值才需换算格号。
        assert (ZERO[i]+(ev[i][:,1].min()-1)*SPAN[i]/733)/1e5>.101
        assert (ZERO[i]+ev[i][:,1].max()*SPAN[i]/733)/1e5<99
        h = np.full(N,-30000,dtype=int)
        visible = (t>.1)&(t<100)
        h[visible] = height(i,t[visible])
        n = hits(cells[i],h)
        low = hits(lows[i],h)
        if n==25 and low==8:
            fits[i].append((k,mu,s,c))
        # 记录全部预筛解的中段命中，再单独核对三十二格相容者。
        total = hits(ev[i],h)
        record.append([LABELS[i],k,mu,s,c,n,low,total,len(ev[i]),int(m-10*q>=50*j)])
        assert (total==len(ev[i]))==(n==25 and low==8)
    save(out,'中段候选.csv','通道 跳过块数 中心 尺度 截点 二十五格命中 八段最低命中 中段命中 中段总数 全留代表',record)
    print('放宽舍入预筛候选',len(candidates),'精确命中全部 25 格',sum(r[5]==25 for r in record),'兼中八段最低',sum((r[5],r[6])==(25,8) for r in record),'命中中段全部',sum(map(len,fits)))
    for i,sol in enumerate(fits):
        print(LABELS[i],len(ev[i]),sol)
    return fits


def counts_at_all(y,events,tol=0):
    """输出第 u 项为删项后跳过 u 个数，继续取 12000 项能打中的中段格数。"""
    out = np.zeros(len(y)-N+1,np.int16)
    fields = {}
    for x,h in events:
        a = ((x-tol)*N+930)//931-1
        b = ((x+tol+1)*N+930)//931-1
        fields.setdefault(h,{}).setdefault(b-a,[]).append(a)
    cum = np.empty(len(y)+1,np.int32)
    cum[0] = 0
    for h,parts in fields.items():
        active = (y==h) if tol==0 else np.abs(y-h)<=tol
        if not np.any(active):
            continue
        np.cumsum(active,out=cum[1:])
        for length,begins in parts.items():
            ok = cum[length:]>cum[:-length]
            for a in begins:
                out += ok[a:a+len(out)]
    return out


def phase(i,z,sol,ev):
    k,m,s,c = sol
    y,pos = raw(i,z,m,s,c)
    index = np.searchsorted(pos,k*N)
    starts = np.searchsorted(pos,np.arange(BLOCKS)*N)
    scores = counts_at_all(y,ev)
    exact = np.flatnonzero(scores==len(ev))
    assert np.array_equal(exact,[index])
    rmin = int(pos[index-1])+1 if index else 0
    rmax = int(pos[index])
    relaxed = counts_at_all(y,ev,1)
    alt = np.flatnonzero(relaxed==len(ev))-index
    alt_low,alt_high = int(alt.min()),int(alt.max())
    assert len(alt)==alt_high-alt_low+1
    # 保持同一组数和同一分布，反转顺序，仍允许重选连续起点。
    rev = counts_at_all(y[::-1],ev)
    # 在相同参数下按保留顺序两两互换。
    shuffled = y[index:index+N].reshape(-1,2)[:,::-1].reshape(-1)
    # 同列内翻转不应改变命中。
    lo = np.searchsorted(X,X,side='left')
    hi = np.searchsorted(X,X,side='right')
    in_col = y[index:index+N][lo+hi-1-np.arange(N)]
    assert hits(ev,in_col)==len(ev)
    best_wrong = np.delete(scores[starts],k).max()
    best_tol = np.delete(relaxed[starts],k).max()
    best_wrong_shift = max(scores[:index].max(initial=0),scores[index+1:].max(initial=0))
    far = max(scores[:max(0,index-13)].max(initial=0),scores[index+14:].max(initial=0))
    tolfar = max(relaxed[:max(0,index-13)].max(initial=0),relaxed[index+14:].max(initial=0))
    minus = scores[index-1] if index else ''
    result = [LABELS[i],k,len(ev),len(scores),index,rmin,rmax,len(exact),minus,scores[index+1],best_wrong_shift,
              alt_low,alt_high,best_wrong,best_tol,far,tolfar,rev.max(),hits(ev,shuffled)]
    blocks = [[LABELS[i],k,j,scores[u],relaxed[u],len(ev)] for j,u in enumerate(starts)]
    return result,blocks


def branching(i,z,solutions,ev):
    """两截点之间若恰有一个数，打印其独立核对所需的位置。"""
    for k,m,s,c in solutions:
        for l,n,u,d in solutions:
            if (k,m,s)!=(l,n,u) or c>=d:
                continue
            sample = m+s*z[k*N:]
            retained = np.flatnonzero(sample>=c)[:N]
            changes = np.flatnonzero(sample[retained]<d)
            if len(changes)==1:
                j = int(changes[0])
                r = int(retained[j])
                x = int(X[j])
                h = int(height(i,np.array([sample[r]]))[0])
                forced = bool(np.any(np.all(ev==[x,h],axis=1)))
                print(LABELS[i], '两截点',c,d,'原数序号',k*N+r+1, '保留后序号',j+1,
                      '未舍入值',sample[r], '中心',x,h,'右段必有',forced,flush=True)


def joining(z,chosen,left,right):
    """复核发现过程中的图 6(b) 例子。完成全部检验后才查共用项。"""
    points = []
    for i in (5,6):
        k,m,s,c = chosen[i]
        y,ids = raw(i,z[k*N:k*N+2*N],m,s,c)
        points.append({int(t)+k*N+1:(int(x),int(h))
                       for t,x,h in zip(ids,X,y)})
    a,b = points
    r = set(map(tuple,right[5]))
    l = set(map(tuple,left[6]))
    overlap = a.keys() & b.keys()
    twin = [j for j in overlap if a[j] in r and b[j] in l]
    print('b 红与蓝共同原序号', len(overlap), '右左段两格都必有的项数',len(twin))
    for j in sorted(twin,key=lambda j:(-a[j][1],j))[:3]:
        print('原序号',j, 'b红',a[j], 'b蓝',b[j])


def save(out,name,header,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)


def run(paper,out,z,exe):
    out.mkdir(exist_ok=True,parents=True)
    print("原数范围",z.min(),z.max(),flush=True)
    train = read_centers(paper,TRAIN)
    fits = fit(exe,z,train,out)
    # 中段相容的全部方案必须给出同一个位置参数。输出按图例颜色与子图排序。
    positions = []
    for ss in fits:
        values = {m for k,m,s,c in ss}
        assert len(values)==1
        positions.append(f'{values.pop():.3f}')
    estimates = [[LABELS[j][1], *positions[j::5]] for j in range(5)]
    save(out,'图面推算.csv','颜色 a b c d',estimates)
    if paper.suffix.lower()=='.npz':
        return
    left = read_centers(paper,LEFT)
    right = read_centers(paper,RIGHT)
    rows = []
    phases = []
    blocks = []
    chosen = {}
    for i,solutions in enumerate(fits):
        if len(solutions)>1:
            branching(i,z,solutions,right[i])
        for sol in solutions:
            k,m,s,c = sol
            y,ids = raw(i,z[k*N:],m,s,c)
            y = y[:N]
            a = hits(left[i],y)
            b = hits(right[i],y)
            rows.append([LABELS[i],k,m,s,c,len(left[i]),a,len(right[i]),b,len(left[i])+len(right[i])-a-b])
            print(LABELS[i],k,f'{m:.3f} {s:.2f} {c:.2f}',f'两段命中 {a+b}/{len(left[i])+len(right[i])}',flush=True)
            if (a,b)!=(len(left[i]),len(right[i])):
                continue
            chosen[i] = sol
            result,bank = phase(i,z,sol,train[i])
            phases.append(result)
            blocks.extend(bank)
    save(out,'两端复验.csv','通道 跳过块数 中心 尺度 截点 左段中心 左段命中 右段中心 右段命中 两段漏点',rows)
    save(out,'起点穷举.csv','通道 跳过块数 中段中心 保留后起点数 命中前已保留 原数最少跳过 原数最多跳过 精确满分起点数 保留后少跳一项 保留后多跳一项 其他起点最高 放宽满分最小偏移 放宽满分最大偏移 其余64档最高 放宽时其余64档最高 偏移超13最高 放宽且偏移超13最高 倒序任意起点最高 两两互换命中',phases)
    save(out,'六十五档.csv','通道 满分块序号 试验块序号 严格命中 放宽命中 中段中心',blocks)
    assert len(phases)==len(chosen)==20
    joining(z,chosen,left,right)
    print('必有中心数，左中右',*[sum(map(len,part)) for part in (left,train,right)])
    print('每组固定参数覆盖全部可用连续起点，合计',sum(int(r[3]) for r in phases))


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('paper',type=Path,help='论文目录、文献 4 的 PDF 或单独中段裁片中段像素.npz')
    parser.add_argument('out',type=Path,help='输出目录')
    parser.add_argument('--grid',type=Path,help='可选，指定原附件 grid.py 所在目录')
    parser.add_argument('--crop-only',action='store_true',help='仅导出图 6 的四张中段裁片，不拟合')
    parser.add_argument('--exe',type=Path,default=BASE/'sweep',help='由 sweep.cpp 编译的可执行文件')
    args = parser.parse_args()
    support_path(args.paper,args.grid)
    if args.crop_only:
        args.out.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(args.out/'中段像素.npz',**dict(zip('abcd',read_paper(args.paper,TRAIN))))
    else:
        run(args.paper,args.out,read_stream(),args.exe)
