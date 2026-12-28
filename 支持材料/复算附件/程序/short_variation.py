"""静态图上扣除局部直线趋势后再比较。筛查用的区间已看过原图。
在其他脚本已生成 edge667.csv 后运行，参数为核心论文包。"""
import csv
import numpy as np
from check_p6 import trace
from scatter_detail import p, xleft, ybottom, lo, hi, colors, table

def write(name,head,arr):
    with open(name+'.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(head.split())
        for row in arr:
            w.writerow([round(float(x),8) if isinstance(x,(np.floating,float)) else x for x in row])

def compare(course, target, a, b, order):
    # 从 1 数起，闭区间。对照窗允许重叠，不把起点数当独立样本。
    n=b-a+1
    y=np.diff(course[a-1:b],n=order)
    x=np.lib.stride_tricks.sliding_window_view(np.diff(target,n=order),n-order)
    assert x.shape==(len(target)-n+1,n-order)
    u=y-y.mean()
    v=x-x.mean(axis=1,keepdims=True)
    r=(v*u).sum(1)/np.sqrt((u*u).sum()*(v*v).sum(1))
    assert np.isclose(r[a-1],np.corrcoef(y,x[a-1])[0,1])
    idx=np.arange(len(r))!=a-1
    z=1+np.argmax(np.where(idx,r,-np.inf))
    return [r[a-1],len(r),1+int((r>r[a-1]).sum()),z,r[z-1],np.max(abs(r[idx]))]

def fig5():
    out=[]
    for g,d in [(205,30),(160,40),(220,20)]:
        for method in ['weighted','median']:
            L,D=trace(g,d,method)
            for a,b,gap in [(10,60,.10),(100,135,.13),(150,195,.10),(205,255,.13)]:
                delta=L[a-1:b]-D[a-1:b]-gap
                rmse=np.sqrt(np.mean(delta**2))
                good=int((np.abs(delta)<=.001).sum())
                for k in (1,2):
                    for label,cur,tar in [('DECLINE',L,D),('DISCOVER',D,L)]:
                        res=compare(cur,tar,a,b,k)
                        out.append([g,d,method,a,b,gap,good,rmse,k,label,*res])
                        if (g,method,k,label)==(205,'weighted',2,'DECLINE'):
                            print(a,b,good,round(rmse,6),*res)
    write('时段局部起伏','max_G min_delta method first last gap count_within_001 rmse order fixed same_r placements rank best_other_start best_other_r max_abs_other_r',out)
    for a in (10,100,150,205):
        rows=np.array([r[10:] for r in out if r[3]==a and r[8]==2])
        print('settings2',a, 'r_minmax',rows[:,0].min(),rows[:,0].max(),'maxabsother',rows[:,-1].max(),'maxrank',rows[:,2].max())

def fig6():
    with open('edge667.csv',encoding='utf-8-sig') as fh:
        pairs=np.array([[float(z[c]) for c in ['A下沿','D下沿']] for z in csv.DictReader(fh)])
    rows=[]
    for i in range(4):
        # 都取 166 列，余数 3 并至末段
        a=1+166*i
        b=a+165 if i<3 else 667
        for k in (1,2):
            for name,cur,tar in [('A',*pairs.T),('D',*pairs.T[::-1])]:
                rows.append([a+7,b+7,k,name,*compare(cur,tar,a,b,k)])
                if k==2:print('P4 lower',rows[-1])
    write('时延下沿分段','first_x last_x order fixed same_r placements rank best_other_x_index best_other_r max_abs_other_r',rows)

def all_series():
    data=[np.asarray(im.image.convert('RGB'),int) for im in p]
    rows=[]
    for th in (20,50,120,200):
        tab=[];labels=[]
        for i in range(4):
            im=data[i]
            y=np.indices(im.shape[:2])[0]
            v=lo[i]+(ybottom[i]-y)*(hi[i]-lo[i])/537.
            for j,c in enumerate(colors):
                col=im[:,:,c].min(axis=2)-im[:,:,~c].max(axis=2)
                m=(col>th)&(abs(v-table[i,j])<1.05)
                q=v[:,xleft[i]+182:xleft[i]+680];s=m[:,xleft[i]+182:xleft[i]+680]
                top=np.max(np.where(s,q,-np.inf),axis=0);bottom=np.min(np.where(s,q,np.inf),axis=0)
                for arr in [top,bottom]:
                    arr[~np.isfinite(arr)]=np.nanmedian(np.where(np.isfinite(arr),arr,np.nan))
                tab.append([top,bottom]);labels.append(f'{"abcd"[i]}_{["none","Whirlpool","SHA1","basic128","basic256"][j]}')
        for e in (0,1):
            for k in range(3):
                v=np.diff(np.array(tab)[:,e,:],n=k)
                cc=np.corrcoef(v);i,j=np.triu_indices(20,1)
                c=cc[i,j]
                ix=np.flatnonzero((i==0)&(j==17))[0]
                rank=1+int((c>c[ix]).sum())
                other=np.argmax(np.where(np.arange(len(c))!=ix,c,-np.inf))
                rows.append([th,['top','bottom'][e],k,c[ix],rank,c[other],labels[i[other]],labels[j[other]],np.max(abs(np.delete(c,ix)))])
                if th==50:print('190',*rows[-1])
    write('时延图差分筛查','threshold edge order A_D_r rank other_best_r other_1 other_2 max_abs_other_r',rows)

def regular_windows():
    out=[]
    for g,d in [(205,30),(160,40),(220,20)]:
        for method in ['weighted','median']:
            L,D=trace(g,d,method)
            for n in [12,24,36,48]:
                for a in range(1,289,n):
                    b=a+n-1
                    for label,cur,tar in [('DECLINE',L,D),('DISCOVER',D,L)]:
                        res=compare(cur,tar,a,b,2)
                        out.append([g,d,method,n,a,b,label,*res])
    write('时段等长复核','max_G min_delta method block_size first last fixed same_r placements rank best_other_start best_other_r max_abs_other_r',out)
    for n in (12,24,36,48):
        for a in range(1,289,n):
            x=np.array([r[7:] for r in out if r[3]==n and r[4]==a])
            if n==48 or (x[:,2]==1).all():
                print('equal segments',n,a,a+n-1,'r',round(x[0,0],4),'minmax',round(x[:,0].min(),4),round(x[:,0].max(),4),'worst_rank',int(x[:,2].max()),'greatest_alt',round(x[:,-1].max(),4))

if __name__=='__main__':
    fig5()
    fig6()
    all_series()
    regular_windows()
