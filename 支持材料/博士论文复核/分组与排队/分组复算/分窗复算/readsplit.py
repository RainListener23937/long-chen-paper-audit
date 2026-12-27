"""分开运行 select、predict、read。select 仅读左区，predict 只补右上黑方，read 最后打开右下红圆。"""
from itertools import product
from pathlib import Path
import numpy as np
import csv,sys,json
from exact import search,F
from minimax import winner

def load(file,shape):
    y=np.load(file,allow_pickle=False)
    assert y.shape==shape
    return y.astype(int)

def save(file,head,rows):
    with file.open('w',encoding='utf-8-sig',newline='')as g:
        w=csv.writer(g);w.writerow(head.split());w.writerows(rows)
def tick(seq,ids,guess,offset,k=-1):
    u=[]
    for center in guess:
        pos=np.arange(len(seq))+offset
        idx=np.flatnonzero(abs(pos-center)<=2)
        u.append(np.average(pos[idx],weights=(seq[idx]-10).clip(0)))
    keep=np.arange(len(ids))!=k
    return np.polyfit(ids[keep],np.asarray(u)[keep],1).tolist()
def calibration(y):
    # 原图窗口 608:992、464:832。横轴七条网格和纵轴七条网格只用左区。
    xx=np.arange(7)*20;yy=np.arange(7)*50
    sx,bx=tick(np.median(y[80:88,:],0),xx,477.3+2.668*xx,464)
    cs=[tick(np.median(y[:,48:56],1),yy,985.3-1.0224*yy,608,k)for k in range(-1,7)]
    return sx,bx,cs
def markers(y,x0,sx,bx,cut=150):
    t=y>=cut
    hit=(t[:-3]&t[1:-2]&t[2:-1]&t[3:]).any(0)
    x=np.flatnonzero(hit)+x0
    blocks=np.split(x,np.flatnonzero(np.diff(x)>1)+1)
    centers=[(z[0]+z[-1])/2 for z in blocks if len(z)>=4]
    n=np.rint((np.asarray(centers)-bx)/sx).astype(int)
    return n.tolist(),list(map(float,centers))

def candidates(y,n,sx,bx,sy,by,level,stop=832):
    X=bx+sx*np.asarray(n)
    z=None
    for l,r in zip(X,X[1:]):
        a,b=np.triu_indices(351,1)
        for x in range(int(np.ceil(l)),min(int(np.ceil(r)),stop)):
            t=(x-l)/(r-l)
            row=np.rint(by+sy*((1-t)*a+t*b)).astype(int)
            ok=y[row-608,x-464]>=level
            a,b=a[ok],b[ok]
        if z is None:z=list(zip(a.tolist(),b.tolist()))
        else:z=[q+(int(v),) for q in z for u,v in zip(a,b)if q[-1]==u]
    return z
def select(left,out):
    out.mkdir(parents=True,exist_ok=True)
    y=load(left,(384,368))
    sx,bx,cal=calibration(y)
    sy,by=cal[0]
    hidden=y[626-608:981-608,485-464:].copy()
    hidden[:60,:180]=0   # 图例
    hidden[740-626:,824-485:]=0   # 第 824 列起只用上方黑方定位横轴
    n,centers=markers(hidden,485,sx,bx)
    assert len(n)==6
    # 逐段只查左部六档之间的所有整数列。横轴边界处辨色只需末标记的中心深度。
    xx=bx+sx*np.array(n); x=round(xx[-1])
    print('左区标记',centers,n,'定标',sx,bx,sy,by,'查线列号',int(np.ceil(xx[0])),int(np.ceil(xx[-1]))-1, '末中心列',x)
    refs={s:int(y[r-608,521-464])for s,r in [('F',639),('L',663),('Q',616)]}
    print('图例参考深度',refs)
    alt=[]
    for level in (40,45,48,49,50,51,52):
        curves=candidates(y,n,sx,bx,sy,by,level)
        vv={}
        for z in curves:
            observed=int(y[round(by+sy*z[-1])-608,x-464])
            tag=min(refs,key=lambda s:abs(refs[s]-observed))
            alt.append([level,*z,observed,tag])
            if z[0]==0:continue
            if level==50:assert tag not in vv
            vv[tag]=z
        if level==50:
            assert len(curves)==3
            print('左区 50 以上的全部路径',curves)
            assert set(vv)==set(refs)
            V=vv
    save(out/'左区路径.csv','亮度差 1 2 3 4 5 6 末点深度 曲线',alt)
    # 将 130 项红蓝标记所在的整块拿掉，留下上方黑方定横坐标。改到较早的第四档认色。
    masked=y.copy()
    masked[736-608:,816-464:]=0
    dark=masked[626-608:981-608,485-464:].copy()
    dark[:60,:180]=0
    assert calibration(masked)==(sx,bx,cal)
    n2,_=markers(dark,485,sx,bx)
    assert n2==n
    short_paths=candidates(masked,n2,sx,bx,sy,by,50,816)
    assert len(short_paths)==3
    col=round(bx+sx*n2[3])
    altlabels={}
    for path in short_paths:
        depth=masked[round(by+sy*path[3])-608,col-464]
        tag=min(refs,key=lambda s:abs(refs[s]-depth))
        altlabels[tag]=path
    assert altlabels==V
    print('只查至 815 列，在第',col,'列分色，解不变',altlabels)
    # 第一法只比最大绝对偏差。每个竞争配法输出一条严格高于胜者的下界。
    long,lower=winner(n,V)
    print('最小最大误差',long)
    save(out/'逐配法下界.csv','未归一误差下界 X Y t p q 消元向量 加权和 除以权重和的下界',
        [[v,*rr,' '.join(map(str,w)),' '.join(map(str,z)),u]for v,rr,w,z,u in lower])
    # 第二法将截距限为整数，另两系数取十分位。按归一均方排序。
    ranks=search(n,V)
    assert ranks[0][0]<ranks[1][0] and len({r[1]for r in ranks})==210
    short=ranks[0]
    top={}
    for row in ranks:top.setdefault(row[1],row)
    print('十分位首选',short,'其他配法首选',list(top.values())[1])
    save(out/'十分位拟合.csv','归一均方 X Y t p q a b c 各处残差',
        [[v,*rr,j,k,h,' '.join(map(str,w))]for v,rr,j,k,h,w in top.values()])
    assert long[1]==short[1]
    abc={label:[str(x)for x in rr[2:5]]for label,rr in [('最小最大法',long),('十分位法',short)]}
    note={'n':n,'V':V,'rule':long[1],'abc':abc,'sx':sx,'bx':bx,'cal':cal}
    (out/'selected.json').write_text(json.dumps(note,indent=2))

def predict(selection,ticks,out):
    s=json.loads(selection.read_text())
    z=load(ticks,(48,112))
    tail,mids=markers(z,896,s['sx'],s['bx'])
    print('另读右上角黑方中心',mids,'请求数',tail)
    assert len(tail)==2
    x,y,t,p,q=s['rule']
    if t!=2:raise ValueError('首选无法由已知六档推两处后续值')
    vals=[]
    for label,coef in s['abc'].items():
        a,b,c=map(F,coef)
        for i,u in zip((4,5),tail):
            v=s['V'][y][i]
            f=(a+b*i+c*(u-s['n'][i])-q*v)/p
            vals.append([label,x,u,y,s['n'][i],v,f,float(f),int(f+F(1,2))])
    save(out/'先行预测.csv','方法 目标线 目标请求数 来源线 来源请求数 已知分值 预测值分数 预测值小数 舍入后',vals)
    print('预测',vals)
    # 下一步只提供刻度与请求数，不提供所预测的分数。
    (out/'axis.json').write_text(json.dumps({'n':tail,**{k:s[k]for k in ('sx','bx','cal')}},indent=2))

def recover(y,x,n,h,shift,frac):
    # 红圆中部应有连续多行原生深度接近 179。以此自动定位，再分别量其上、下沿。
    col=x-896
    center=y[:,col-1:col+2].mean(1)
    idx=np.flatnonzero((center>=150)&(center<=200))
    groups=np.split(idx,np.flatnonzero(np.diff(idx)>1)+1)
    chosen,=[g for g in groups if len(g)>=4]
    mid=round(float(np.mean(chosen)))
    a=y[:,col+shift-h:col+shift+h+1].mean(1)
    zs=[]
    for side in (-1,1):
        t=mid+7*side
        bg=a[t] if n%20==0 else 0
        cut=bg+frac*(179-bg)
        js=mid+side*np.arange(8)
        u=a[js]-cut
        j,=np.flatnonzero((u[:-1]>=0)&(u[1:]<0))
        z=704+js[j]+side*u[j]/(u[j]-u[j+1])
        zs.append(float(z))
    return zs
def read(axis,right,out):
    s=json.loads(axis.read_text())
    y=load(right,(160,112))
    rows=[]
    for n in s['n']:
        x=round(s['bx']+s['sx']*n)
        v=[]
        for h,dx,frac in product(range(3),(-1,0,1),(.4,.5,.6)):
            z=recover(y,x,n,h,dx,frac)
            for j,(sy,by)in enumerate(s['cal'],-1):
                score=(np.mean(z)-by)/sy
                v.append(score)
                if (h,dx,frac,j)==(1,0,.5,-1):print('目标',n,'中心列',x,'上下沿',z,'实读',score)
                rows.append([n,x,1+2*h,dx,frac,j,*z,score,round(score)])
        print(n,'216 组范围',min(v),max(v),'最近整数',sorted(set(map(round,v))))
    save(out/'后验标记.csv','请求数 中心列 宽度 横移 阈值比例 删网格 上沿 下沿 实读分数 最近整数',rows)
if __name__=='__main__':
    {'select':select,'predict':predict,'read':read}[sys.argv[1]](*map(Path,sys.argv[2:]))
