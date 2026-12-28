"""图 6 的探索性对照。峰顶是可见颜色像素的上沿，与原始观测不同。
使用 check_p4_scatter 中的原图与轴位置。零基坐标。"""
from check_p4_scatter import A,D,p
import numpy as np
import csv
a=A.copy(); d=D.copy(); a[:162]=d[:162]=0  # 图例和上方其他系列
def peaks(cut=440,th=50,rad=1,shift=0):
 y,x=np.where(a[:cut]>th)
 cols=np.unique(x)
 runs=np.split(cols,np.flatnonzero(np.diff(cols)>1)+1)
 xy=np.array([(float(np.mean(q)),min(y[np.isin(x,q)])) for q in runs if len(q)])
 top=np.where(d>th,np.arange(d.shape[0])[:,None],np.inf).min(axis=0)
 dist=np.abs((np.arange(683)[None,:]-shift-xy[:,0,None]+341.5)%683-341.5)
 vals=np.min(np.where(dist<=rad,top,np.inf),axis=1)
 good=np.isfinite(vals)
 xx,yy=xy[good].T; vv=vals[good]
 k,b=np.polyfit(yy,vv,1)
 err=vv-(k*yy+b)
 return (len(xy),len(vv),k,b,np.corrcoef(yy,vv)[0,1],np.sqrt(np.mean(err**2)),np.max(abs(err))),zip(xx,yy,vv,err)
def writepeaks():
 with open('scatter24.csv','w',encoding='utf-8',newline='') as f:
  w=csv.writer(f);w.writerow(['rel_x_A','y_A_px','y_D_px','residual_px'])
  stats,rows=peaks();w.writerows(rows); print('24',stats)
 with open('scatter_sensitivity.csv','w',encoding='utf-8',newline='') as f:
  w=csv.writer(f);w.writerow(['cut','contrast','rad','A_count','matched','slope','intercept','r','rmse','max_abs_err'])
  for cut in [415,420,430,440,445,450,455,460]:
   for th in [5,20,30,50,80,120,150,180,210,240,254]:
    for rad in [1,2]:
     stats,_=peaks(cut,th,rad)
     w.writerow([cut,th,rad,*stats])
     if cut==440 and th==50:print('radius',rad,stats)
 with open('scatter_shifts.csv','w',encoding='utf-8',newline='') as f:
  w=csv.writer(f); w.writerow(['shift','A_count','matched','slope','intercept','r','rmse','max_abs_err'])
  rs=[]
  for h in range(-341,342):
   stats,_=peaks(shift=h)
   w.writerow([h,*stats])
   if abs(h)>5: rs.append(stats[4])
   if h in [-5,5]:print('offset',h,'r',stats[4])
  print('shift |h|>5',np.min(rs),np.median(rs),np.max(rs))
lo=[.5,1,1,0];hi=[4.5,6,10,14]; xleft=[55,57,54,49];ybottom=[554,548,552,554]
table=np.array([[1.052,1.215,1.268,2.648,3.473],[1.265,1.736,1.859,3.839,5.164],[1.684,2.485,2.659,5.914,8.627],[2.179,4.387,4.753,8.647,12.304]])
colors=np.array([[1,0,0],[0,0,1],[0,1,0],[0,1,1],[1,0,1]],bool)
def pairs(th=50):
 tab=[];labels=[]
 for i in range(4):
  im=np.array(p[i].image.convert('RGB'),int)
  y=np.indices(im.shape[:2])[0]
  v=lo[i]+(ybottom[i]-y)*(hi[i]-lo[i])/537.
  for j,c in enumerate(colors):
   col=im[:,:,c].min(axis=2)-im[:,:,~c].max(axis=2)
   m= (col>th)&(abs(v-table[i,j])<1.05)
   q=v[:,xleft[i]+182:xleft[i]+680];s=m[:,xleft[i]+182:xleft[i]+680]
   top=np.max(np.where(s,q,-np.inf),axis=0);bottom=np.min(np.where(s,q,np.inf),axis=0)
   for arr in [top,bottom]: arr[~np.isfinite(arr)]=np.nanmedian(np.where(np.isfinite(arr),arr,np.nan))
   tab.append([top,bottom]);labels.append(f'{"abcd"[i]}_{["none","Whirlpool","SHA1","basic128","basic256"][j]}')
 with open('scatter190pairs.csv','w',encoding='utf-8',newline='') as f:
  w=csv.writer(f);w.writerow(['edge','order','series1','series2','r'])
  for edge in [0,1]:
   r=np.corrcoef(np.array(tab)[:,edge,:]);ix=np.triu_indices(20,1)
   for rank,k in enumerate(np.argsort(r[ix])[::-1],1):
    i,j=ix[0][k],ix[1][k]
    row=[['top','bottom'][edge],rank,labels[i],labels[j],r[i,j]]
    if rank<=2:print(*row)
    w.writerow(row)
if __name__=='__main__':writepeaks();pairs()
