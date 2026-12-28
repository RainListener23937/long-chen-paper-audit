"""图 6(a)、(d) 中心级交叉核对。项目根目录运行，第三参数为可选输出目录。
python3 支持材料/复算附件/程序/图6点阵/point_check.py 论文与专利 支持材料/复算附件/复算值 输出目录
仅需 numpy、pypdf、Pillow。复用图 7 拟合值和旧版下沿核验值，不重算旧表。
"""
import csv
from pathlib import Path
import sys
import numpy as np
from point_masks import X0, X1, centers, read_images

N = X1-X0+1

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def write(p, labels, rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        c = csv.writer(f)
        c.writerow(labels.split())
        for row in rows:
            assert len(row)==len(labels.split())
            c.writerow(row)

def predict(h, fit):
    # 只用图 7 的分位数拟合。A、D 的纵轴范围分别为 0.5–4.5 及 0–14 ms。
    return (float(fit['斜率'])*(.5+4*h/733)+float(fit['截距_ms']))*733/14

def shifted(allowed, xs):
    """每行对应一个 A 点或列，列对应 D 中符合高度条件的候选位置。
    移动 D 时保持同列或右一列的查询规则，所有 912 个位移都进入比较。
    """
    mask = allowed | np.roll(allowed,-1,axis=1)
    ii = (xs[:,None]-X0+np.arange(N))%N
    return mask[np.arange(len(xs))[:,None],ii].sum(axis=0)

def upper(a,d,fit,eps=1):
    # 高于 A 图中蓝绿两条重叠序列的表均值 1.215、1.268 ms，不以匹配结果选取 A 点。
    yy,ii = np.where(a.forced & ((.5+4*a.h[:,None]/733)>1.268))
    f = predict(a.h[yy],fit)
    near = abs(d.h[None,:]-f[:,None]) <= eps
    first = X0-d.x[0]
    options = np.array([d.forced[row,first:first+N].any(0) for row in near])
    lags = shifted(options,a.x[ii])
    matches = []
    for y,i,target,mask in zip(yy,ii,f,near):
        heights,dxs = np.where(d.forced[:,i:i+2]&mask[:,None])
        for j,dx in zip(heights,dxs):
            matches.append([a.x[i],a.h[y],*a.cover_witness(i,y),round(target,8),
                            d.x[i+dx],d.h[j],*d.cover_witness(i+dx,j),
                            dx,round(d.h[j]-target,8)])
    return lags, matches

def lower(folder):
    # 沿用原下沿独立判据，和同时考虑下沿内孔的全点阵判据分开。
    rows = read(folder/'下沿条件核验.csv')
    x,ha,ia,hd,id_ = np.array([[int(r[k]) for k in
        ('网格列','A中心高度下界','A是否确定达到下界','D中心高度下界','D是否确定达到下界')]
        for r in rows]).T
    assert np.array_equal(x,np.arange(X0,X1+1))
    a = (ia==1)&(ha<=75)
    d = (id_==1)&(hd==240)
    assert x[a].max()<X1
    same, right = d[a],np.roll(d,-1)[a]
    z = np.broadcast_to(d,(a.sum(),N))
    lags = shifted(z,x[a])
    # 有序相邻二选一的最大单射，按从左至右、先同列再右列贪心。
    used = set()
    detail = []
    for u,h,m0,m1 in zip(x[a],ha[a],same,right):
        k = u if m0 and u not in used else (u+1 if m1 and u+1 not in used else '')
        if k!='':
            used.add(k)
        detail.append([u,h,int(m0),int(m1),k])
    stats = [int(a.sum()),int(d.sum()),int((d|np.roll(d,-1)).sum()),
             int((same&~right).sum()),int((~same&right).sum()),int((same&right).sum()),len(used)]
    assert (ha[(x>=766)&(x<=770)]==[78,79,79,78,77]).all()
    assert (hd[(x>=137)&(x<=141)]==[242,243,242,241,242]).all()
    return lags, detail, stats

def check_reversal(a,d):
    # 全点阵规则核对旧表的较松下界，容许配对点任意横移两列。
    assert a.forced[76-a.h[0],139-a.x[0]] and d.forced[240-d.h[0],768-d.x[0]]
    for grid,x,floor in ((a,768,77),(d,139,241)):
        assert not grid.possible[grid.h<floor,:][:,abs(grid.x-x)<=2].any()

def drift(high, low, width, bias):
    # 检查两个相近横轴宽度是否能容纳配对。不从此反推真实消息编号。
    i = np.arange(1,12001,dtype=np.int64)
    x = (width*i+bias)//12000
    z = ((width+1)*i+bias)//12000
    count = np.bincount(1000*x+z,minlength=935000)
    hi = sum(count[1000*r[0]+r[5]]>0 for r in high)
    lo = sum((count[1001*u]*m0+count[1001*u+1]*m1)>0 for u,_,m0,m1,_ in low)
    return hi,lo

def profile(lag):
    return [lag[0],lag[1:].min(),np.median(lag[1:]),lag[1:].max(),lag[2:-1].max(),lag[3:-2].max()]

def endpoint(a,d):
    """由两图各自的必有中心高度最小值与最大值定直线。保留前后相邻列内的最高点。
    另检查全部 A 中心是否至少有一个可能的 D 位置。各点相容性不代表同一全局解。
    """
    yy,ii = np.where(a.forced)
    zz,jj = np.where(d.forced)
    ha,hd = a.h[yy],d.h[zz]
    xa = a.x[ii]
    amin,amax,dmin,dmax = ha.min(),ha.max(),hd.min(),hd.max()
    H,K = amax-amin,dmax-dmin
    num = (ha-amin)*K
    assert not ((2*num)%(2*H)==H).any()
    expected = dmin+(2*num+H)//(2*H)
    upper_mask = .5+4*ha/733 > 1.268
    first = X0-d.x[0]
    strongest = np.where(d.forced,d.h[:,None],0).max(0)[first:first+N]
    high = np.maximum(strongest,np.roll(strongest,-1))
    pos = (xa[:,None]-X0+np.arange(N))%N
    peaks = high[pos]
    at_top = (peaks==expected[:,None])[upper_mask].sum(0)
    # 横向实际比较不卷绕时另检查边界，错位对照则统一以 912 为周期。
    right = ii+1
    assert np.array_equal(a.x,d.x)
    assert not (xa==X1).any()
    all_mandatory = d.forced[expected-d.h[0],first:first+N]
    all_possible = d.possible[expected-d.h[0],first:first+N]
    hits = shifted(all_mandatory,xa)
    can = shifted(all_possible,xa)
    details = []
    for y,i,v,e in zip(yy,ii,ha,expected):
        k = e-d.h[0]
        m = d.forced[k,i:i+2].astype(int)
        ok = d.possible[k,i:i+2].astype(int)
        details.append([a.x[i],v,e,*m,*ok,high[a.x[i]-X0]])
    # 把斜率单独列出，端点变化时不重新寻找其他 D 中心。
    h = ha[upper_mask]
    k = peaks[upper_mask,0]
    rates = [((k-dmin-.5)/(h-amin)).max(), ((k-dmin+.5)/(h-amin)).min()]
    checks = []
    for di in [-1,0,1]:
        for dj in [-1,0,1]:
            slope = (K+dj)/(H+di)
            check = np.floor(dmin+slope*(h-amin)+.5).astype(int)
            checks.append([di,dj,round(slope,10),int((check==k).sum())])
    return (at_top,hits,can,details,[amin,amax,dmin,dmax,len(yy),len(zz)],rates,checks)

def free_monotone(a,d):
    """每个循环位移独立优化任意非降整数映射。相同 A 高度只能取同一目标高度。"""
    y,i=np.where(a.forced)
    use=.5+4*a.h[y]/733>1.268
    h,x=a.h[y[use]],a.x[i[use]]
    cols=(x[:,None]-X0+np.arange(N))%N
    first=X0-d.x[0]
    k=np.unique(d.h[np.where(d.forced)[0]])
    levels=np.arange(k.min(),k.max()+1)
    grid=d.forced[levels-d.h[0],first:first+N].T
    any_pair=grid|np.roll(grid,-1,axis=0)
    peak=np.where(any_pair,levels,0).max(axis=1)
    def dp(matches):
        # best[s,j] 为位移 s 下，已处理的各组都映到不高于 levels[j] 时最多命中数。
        best=np.zeros((N,len(levels)),int)
        for height in np.unique(h):
            best=np.maximum.accumulate(best+matches[h==height].sum(axis=0),axis=1)
        return best[:,-1]
    return dp(peak[cols,None]==levels),dp(any_pair[cols])


def main(source, folder, out):
    out.mkdir(exist_ok=True,parents=True)
    image_a,image_d = read_images(source)
    main_fit = next(r for r in read(folder/'shape190.csv')
                    if (r['第一组'],r['第二组'])==('a_none','d_SHA-1'))
    fits = read(folder/'shape_sensitivity.csv')
    assert all((r['第一组'],r['第二组'])==('a_none','d_SHA-1') for r in fits)
    ll,low,stats = lower(folder)
    write(out/'图6低点配对.csv','A列 A中心高度 D同列有240 D右一列有240 单射示例D列',low)
    summary = ['下沿 A列数 D列数 可命中起列数 仅同列 仅右一列 同时 单射最大值',
               ' '.join(map(str,stats))]
    tests = []
    for tol in [2.,1.5,3.,4.]:
        a,d = centers(image_a,'A',tol),centers(image_d,'D',tol)
        check_reversal(a,d)
        ul,high = upper(a,d,main_fit)
        h = a.h[np.where(a.forced)[0]]
        assert len(high)==len({(r[5],r[6]) for r in high})==ul[0]==(h>=141).sum()
        ep,must,can,details,ends,rates,checks = endpoint(a,d)
        summary.append(f'灰度容差 {tol} 对应 A低高、D低高、A与D必有中心数、高点最高者精确命中数、全域可能命中数 '+
                       ' '.join(map(str,ends+[ep[0],can[0]])))
        mono,flex=free_monotone(a,d)
        assert mono[0]==flex[0]==21 and (mono>=ep).all() and (flex>=mono).all()
        summary.append(f'容差 {tol}，自由非降映射错位最多命中，取最高和任取 {mono[1:].max()} {flex[1:].max()}')
        if tol==2:
            base = high
            high_extra = {(r[0],r[1]):[r[2],r[7]] for r in details}
            write(out/'图6高点配对.csv',
                  'A列 A高度 A独占墨格列 A独占墨格高度 图7预测D高度 D列 D高度 D独占墨格列 D独占墨格高度 D列减A列 D高度减图7预测 端点预测D高度 D两列最高',
                  [r+high_extra[r[0],r[1]] for r in high])
            write(out/'图6全部必有中心.csv',
                  'A列 A高度 端点预测D高度 D同列必有 D右一列必有 D同列可能 D右一列可能 D两列最高必有高度_无则0',details)
            write(out/'图6高低点错位.csv',
                  'D查询位置偏移_模912 图7上部命中数 下沿命中列数 端点上部最高命中 端点上部与下沿合计 全域必有 全域可能 自由单调取最高 自由单调任取',
                  zip(np.arange(N),ul,ll,ep,ep+ll,must,can,mono,flex))
            summary.append('高点同列、右一列 '+str(sum(r[9]==0 for r in high))+' '+str(sum(r[9]==1 for r in high)))
            summary.append('下一层与高点最小高度 '+str(h[h<141].max())+' '+str(h[h>=141].min()))
            summary.append('错位对照各列为原位、其余最小、中位、最大、排除±1后最大、排除±2后最大')
            for name,lag in [('图7高点',ul),('下沿',ll),('端点高点',ep),('端点高点与下沿之和',ep+ll),
                             ('全域必有',must),('全域可能',can),('自由单调最高',mono),('自由单调任取',flex)]:
                summary.append(name+' '+' '.join(map(str,profile(lag))))
            for eps in [.5,.75,1.,1.5,2.]:
                r,_ = upper(a,d,main_fit,eps)
                summary.append('高点容许纵差、命中点、错位最高、排除±1后最高 '+
                               ' '.join(map(str,[eps,r[0],r[1:].max(),r[2:-1].max()])))
            for width in (930,931):
                for bias in (0,6000):
                    hi,lo = drift(high,low,width,bias)
                    summary.append(f'横轴宽 {width}/{width+1} 取整前加 {bias/12000} 相容高点、下沿列 {hi} {lo}')
            summary.append('固定最小值时 21 个上方中心可精确命中的斜率区间 '+str(rates[0])+' '+str(rates[1]))
            summary.append('A上端偏移、D上端偏移、斜率、精确命中数')
            summary.extend(' '.join(map(str,r)) for r in checks)
        else:
            assert high==base
        for fit in fits:
            lag,m = upper(a,d,fit)
            tests.append([tol,fit['颜色阈值'],fit['中心方法'],fit['最低百分位'],fit['步长'],
                          fit['斜率'],fit['截距_ms'],lag[0],lag[1:].max(),lag[2:-1].max(),
                          len(m),len(set((r[5],r[6]) for r in m))])
    write(out/'图6高点稳健性.csv',
          '反解灰度容差 颜色阈值 中心方法 最低百分位 步长 斜率 截距_ms 原位命中 其余最大 排除正负一后最大 配对数 不同D中心',tests)
    summary += [f'图7拟合数 {len(fits)}，交叉核对数 {len(tests)}',
                '全体拟合原位命中数范围 '+str(min(t[7] for t in tests))+' '+str(max(t[7] for t in tests)),
                '全体拟合错位最大值、排除±1后最大值 '+str(max(t[8] for t in tests))+' '+str(max(t[9] for t in tests)),
                'A(139,76)、D(768,240) 及允许横移两列的相反次序通过四种灰度容差核对。']
    report = '\n'.join(summary)+'\n'
    (out/'图6中心复核.txt').write_text(report,encoding='utf-8')
    print(report,end='')

if __name__=='__main__':
    if len(sys.argv) not in (3,4):
        raise SystemExit('用法 python3 point_check.py 论文目录或文献4PDF 旧版复算值目录 [输出目录]')
    main(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)==4 else Path(sys.argv[2])/'逐点核对')
