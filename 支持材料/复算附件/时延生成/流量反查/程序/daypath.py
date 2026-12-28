"""文献 [6] 图 5 第 121 至 276 期。
python3 -B daypath.py 项目根目录
依赖 NumPy、Pillow、pypdf、SciPy。只打印结果，不改动输入文件。
"""
from itertools import product
from math import ceil, floor
import numpy as np
from scipy.optimize import linear_sum_assignment
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from daymatch import root, z, H, d, ink, G, src, select, E, B

S = np.arange(121,277)
L = 5000
W = len(z)-L+1
FOLDER = root/'支持材料/复算附件/时段与门限/五档'
MASKS = {
    '滑动': np.ones(len(S)-4, bool),
    '每五期': np.arange(len(S)-4)%5==0,
    '不碰旧49期': np.lib.stride_tricks.sliding_window_view(
        ~np.isin(S,np.r_[199:222,234:260]),5).all(1),
}
def read(name):
    tab = np.loadtxt(FOLDER/name,delimiter=',',skiprows=1)
    rows = tab[np.searchsorted(tab[:,0],S)]
    assert np.array_equal(rows[:,0],S)
    r,b = (1-(rows[:,-2:]/10000-14.2)/1844).T
    return b,np.rint((r-b)*100)/100

obs,gaps = read('相容示例.csv')
half,_ = read('半列示例.csv')

def paths(obs,w,eps):
    """先匹配前四项。第五项只用百分位，不用细读数。返回每次匹配的完整源序号。
    第五项缺失记 len(w)，防止越过窗口后再舍弃歧义。
    """
    bins = np.floor(obs*100).astype(int)
    pos = {k:np.flatnonzero((w>=k/100)&(w<(k+1)/100)) for k in np.unique(bins)}
    out=[]
    for i in range(len(obs)-4):
        j=pos[bins[i]]
        js=j[abs(w[j]-obs[i])<=eps/1844,None]
        for r in range(1,5):
            pool=pos[bins[i+r]]
            p=np.searchsorted(pool,js[:,-1],side='right')
            ix=np.full(len(js),len(w),np.int32)
            valid=p<len(pool)
            ix[valid]=pool[p[valid]]
            js=np.column_stack((js,ix))
            if r<4:
                js=js[valid]
                js=js[abs(w[js[:,-1]]-obs[i+r])<=eps/1844]
        out.append(js)
    return out

def hits(obs,w,eps,raw):
    """允许事后任选前四项相容的起点。达到命中的窗数是唯一预测命中数的上界。"""
    q=[]
    for i,js in enumerate(raw):
        v=js[js[:,-1]<len(w)]
        q.append(v[abs(w[v[:,-1]]-obs[i+4])<=eps/1844])
    return q

def forecast(obs,w,eps,raw):
    pred=np.full(len(raw),-1,int)
    for i,js in enumerate(raw):
        j=np.unique(js[:,-1])
        if len(j)==1 and j[0]<len(w):
            pred[i]=j[0]
    for name,mask in MASKS.items():
        keep=(pred>=0)&mask
        err=1844*abs(w[pred[keep]]-obs[4:][keep])
        mid=(np.floor(obs[4:][keep]*100)+.5)/100
        print(name,'总数、可报、误差不超过容差、半像素内、用区间中点达标',
              mask.sum(),len(err),(err<=eps).sum(),(err<=.5).sum(),
              (1844*abs(mid-obs[4:][keep])<=eps).sum())
    return pred

def eligible(obs,w,eps,raw):
    """对每组相同的第五源号，求命中且预测唯一的所有块起点。
    同一窗的候选首号、第四号、第五号均不降。公式和端点见说明。
    """
    result=[]
    for i,js in enumerate(raw):
        if not len(js):
            result.append(([],[]))
            continue
        a,b,c=js[:,0],js[:,3],js[:,4]
        f=np.r_[0,np.flatnonzero(c[1:]!=c[:-1])+1]
        l=np.r_[f[1:]-1,len(js)-1]
        ok=c[f]<len(w)
        f=f[ok]; l=l[ok]
        ok=abs(w[c[f]]-obs[i+4])<=eps/1844
        f=f[ok]; l=l[ok]
        lo=np.maximum(c[f]-L+1,np.r_[-1,a][f]+1)
        hi=np.minimum(a[l],np.r_[b,len(w)][l+1]-L)
        ok=lo<=hi
        result.append((lo[ok],hi[ok]))
    return result

def all_starts(intervals):
    count=np.zeros(W+1,np.int32)
    for start,end in intervals:
        if len(start):
            count[start]+=1
            count[end+1]-=1
    return np.cumsum(count[:W])

def controls(obs,eps,means):
    sigmas=[a*j for a,j in product((.005,.01,.02,.03,.05,.10,.15,.20,.25),(1,-1))]
    maxima={k:(-1,None) for k in MASKS}
    for mu,s in product(means,sigmas):
        w=mu+s*z
        fit=eligible(obs,w,eps,paths(obs,w,eps))
        for name,mask in MASKS.items():
            n=all_starts([q for q,k in zip(fit,mask)if k])
            if mu==.75 and s==.15:
                where=np.flatnonzero(n==n.max())+1
                print(name,'目标首段命中、余下不相交起点最高、最高分首末起点及个数',
                      n[0],n[L:].max(),where[0],where[-1],len(where))
            elif n.max()>maxima[name][0]:
                maxima[name]=(int(n.max()),(round(float(mu),3),s,int(n.argmax())+1))
    print('其他位置尺度组合数',len(means)*len(sigmas)-1,'每组起点数',W,'各项最高值与一例',maxima)

def permute():
    """负对照只换同一百分位区间内部的值，所有去下一期的索引保持原样。
    为给乱序留足余地，只要有一条路径能连中五次就计入，允许歧义。
    """
    w=H[:L].copy()
    groups=np.floor(obs*100).astype(int)
    by={k:np.flatnonzero((w>=k/100)&(w<(k+1)/100)) for k in np.unique(groups)}
    rows=[];times=[]
    for i in range(len(S)-4):
        js=by[groups[i]][:,None]
        for r in range(1,5):
            jj=by[groups[i+r]]
            ptr=jj.searchsorted(js[:,-1],side='right')
            ok=ptr<len(jj)
            js=np.column_stack((js[ok],jj[ptr[ok]]))
        rows.append(js);times.extend([i]*len(js))
    ids=np.concatenate(rows)
    times=np.asarray(times)
    truth=np.lib.stride_tricks.sliding_window_view(obs,5)[times]
    def score():
        sel=abs(w[ids[:,0]]-truth[:,0])<=1/1844
        for k in range(1,5):
            j=np.flatnonzero(sel)
            sel[j]&=abs(w[ids[j,k]]-truth[j,k])<=1/1844
        return len(np.unique(times[sel]))
    original=score()
    rng=np.random.Generator(np.random.PCG64(20261228))
    results=[]
    for i in range(9999):
        for g in by.values():
            w[g]=rng.permutation(H[g])
        results.append(score())
    print('区间内乱序，原序允许歧义命中、乱序最高、乱序从零起各计数',
          original,max(results),np.bincount(results))

def runs():
    """在 0.75 像素内，将下一步源号仍然相同的五期链拼接。去掉被更长时间段包含的短段。"""
    w=H[:L]
    groups=[]
    for i,paths5 in enumerate(hits(obs,w,.75,paths(obs,w,.75))):
        for row in paths5:
            match=next((r for r in groups if r[0]+len(r[1])==i+4 and
                        r[1][-4:]==row[:-1].tolist()),None)
            if match is None:
                groups.append([i,row.tolist()])
            else:
                match[1].append(int(row[-1]))
    kept=[(i,a) for i,a in groups if not any(
          j<=i and j+len(b)>=i+len(a) and len(b)>len(a) for j,b in groups)]
    fixed={}
    for i,row in kept:
        print('起讫期号、源项、[4] 时延号',S[i],S[i+len(row)-1],row[0]+1,row[-1]+1,
              np.searchsorted(src,row[0])+1,np.searchsorted(src,row[-1])+1)
        for k,j in enumerate(row):
            assert i+k not in fixed
            fixed[i+k]=j
            l=np.searchsorted(src,j)
            assert src[l]==j
            if k:
                # 各段第一项后，逐期用同一个百分位区间检查五位时延也取到相同源项。
                band=int(np.floor(obs[i+k]*100))
                after=G[np.searchsorted(src,row[k-1])+1:l+1]
                cand=(after>=band/100)&(after<(band+1)/100)
                assert cand[-1] and cand.sum()==1
    assert len(fixed)==91 and np.all(np.diff(list(fixed.values()))>0)
    return fixed

def assign(fixed):
    """其余各期为相容性补配，按纵坐标与序号偏差作不重复的最小费用指派。"""
    j=np.full(len(S),-1,int)
    for i,k in fixed.items():
        j[i]=k
    choices=np.setdiff1d(np.arange(L),j)
    rest=np.flatnonzero(j<0)
    dy=1844*abs(obs[rest,None]-H[choices])
    dj=choices+1-30*(S[rest,None]-120)
    cost=np.where(dy<=1,dy*dy+(dj/1000)**2,np.inf)
    rows,cols=linear_sum_assignment(cost)
    j[rest[rows]]=choices[cols]
    assert np.min(j)>=0 and len(np.unique(j))==len(j)
    return j

def picture(h,detail=True,periods=S,offsets=gaps):
    """两条线同时反查，防止错把另一条线当作未覆盖的笔画。"""
    x=81+91*periods/32
    I,J=np.mgrid[93:591,ceil(x[0])+6:floor(x[-1])-5]
    cover=np.zeros(I.shape,bool)
    centers=[];arms=[];lines=[]
    def hit(u,v,l,r,a,b):
        return int(d[ceil(v+a):floor(v+b)+1,ceil(u+l):floor(u+r)+1].max())
    for color,y in [('蓝',14.2+1844*(1-h)),('红',14.2+1844*(1-h-offsets))]:
        for i,(u,v) in enumerate(zip(x,y)):
            centers.append(hit(u,v,-1,1,-1,1))
            scores=[hit(u,v,l,r,a,b) for l,r in [(-7,-1),(1,7)]
                    for a,b in [(-6,-2),(2,6)]]
            arms.extend(scores)
            if detail and (centers[-1]<100 or min(scores)<50):
                print('未过处',color,periods[i],centers[-1],scores)
            near=(J>=u-5.5)&(J<=u+5.5)
            cover|=near&(abs(I-v)<=5.5)
            if i+1==len(x):
                break
            p,q=np.maximum(u,J-2),np.minimum(x[i+1],J+2)
            r=v+(p-u)*(y[i+1]-v)/(x[i+1]-u)
            s=v+(q-u)*(y[i+1]-v)/(x[i+1]-u)
            cover|=(p<=q)&(np.minimum(r,s)-2<=I)&(np.maximum(r,s)+2>=I)
            mn=255
            for j in range(floor(u),ceil(x[i+1])):
                ss=(np.array([max(j,u),min(j+1,x[i+1])])-u)/(x[i+1]-u)
                lo,hi=sorted(v+ss*(y[i+1]-v))
                for row in range(floor(lo),ceil(hi)):
                    mn=min(mn,int(d[row:row+2,j:j+2].max()))
            lines.append(mn)
    grid=ink[I,J]
    print('中心、臂、连线的数量和最低色深，中心未过、臂未过、深色格、漏格、漏盖最高',
          len(centers),min(centers),len(arms),min(arms),len(lines),min(lines),
          (np.array(centers)<100).sum(),(np.array(arms)<50).sum(),
          (grid>=50).sum(),((grid>=50)&~cover).sum(),grid[~cover].max())

if __name__=='__main__':
    for b,eps,title in [(obs,1,'相容示例'),(obs,.75,'相容示例'),(half,1,'半列示例')]:
        print('读数和像素容差',title,eps)
        forecast(b,H[:L],eps,paths(b,H[:L],eps))
        controls(b,eps,np.arange(70,83)/100 if b is obs and eps==1 else [.75])
    permute()
    f=runs()
    j=assign(f)
    ix=np.searchsorted(src,j)
    assert np.array_equal(src[ix],j)
    print('156 个源号',j+1)
    err=1844*abs(obs-H[j])
    print('与相容示例的像素差最大、平均，改用五位时延带来的最大变化',
          err.max(),err.mean(),1844*abs(H[j]-G[ix]).max())
    picture(H[j])
    print('改用文献 [4] 的同一批五位时延')
    picture(G[ix],False)
    # 前文的 49 期位置另作保留原解的对照。标出与补配不同的期号。
    locked=dict(f)
    early=np.r_[[2229,2271,2238,2418,2482],np.delete(select(H,2497,E),[13,15])]
    late=select(H,3427,B)
    late[[10,11]]=late[[11,10]]
    for first,seq in ((199,early),(234,late)):
        for k,v in enumerate(seq):
            pos=first-121+k
            assert pos not in locked or locked[pos]==v
            locked[pos]=v
    j0=assign(locked)
    print('保留原 49 期位置，变化的期号和原解源号',S[j!=j0],j0[j!=j0]+1)
    picture(H[j0],False)
