"""Estimate the centers of visible probability densities in Figure 7.
No inference of original sample values. Usage: python check_p4.py [PDF folder].
Requires numpy>=2, pillow and pypdf.
"""
from pathlib import Path
import csv
import sys
import numpy as np
from pypdf import PdfReader

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('核心论文包')
pdf=PdfReader(next(root.glob('文献4*.pdf')))
panels=[np.asarray(im.image.convert('RGB'),dtype=float) for p in (8,9) for im in pdf.pages[p].images]
assert [im.shape[:2] for im in panels]==[(599,763),(593,751),(596,757),(597,755)]
labels=['none','Whirlpool','SHA-1','basic128rsa15','basic256']
table=np.array([[1.052,1.215,1.268,2.648,3.473],[1.265,1.736,1.859,3.839,5.164],[1.684,2.485,2.659,5.914,8.627],[2.179,4.387,4.753,8.647,12.304]])
colors=np.array([[1,0,0],[0,0,1],[0,1,0],[0,1,1],[1,0,1]],bool)
# Distances in pixels from the top left of each embedded bitmap. A weighted center
# of the dark gray axis line is rounded to the nearest tenth of one pixel.
origins=[(57.2,551.2),(54.2,550.2),(55.2,550.2),(54.2,550.2)]
limits=[(.5,5,4),(1,6,3.5),(1,10,3),(0,14,3)]
width,height=682.9,537.4

def curves(panel,threshold=30,mode='median'):
 a=panels[panel]
 x0,y0=origins[panel]
 xmin,xmax,ymax=limits[panel]
 Y,X=np.mgrid[:a.shape[0],:a.shape[1]]
 xt=xmin+(X[0]-x0)*(xmax-xmin)/width
 for i,c in enumerate(colors):
  high=a[:,:,c].min(axis=2)
  low=a[:,:,~c].max(axis=2)
  alpha=high-low
  mask=(alpha>threshold)&(high>245)&~((X>565)&(Y<120))
  # Suppress mixed blue pixels created at the crossing between cyan and magenta.
  if i==1:mask&=(X<[270,300,320,350][panel])
  if i==4:mask&=(X>360)
  if i==3:mask&=(X>260)
  xp=np.where(mask.sum(axis=0)>0)[0]
  yy=[]
  for j in xp:
   centers=Y[mask[:,j],j]
   if mode=='mean': v=np.average(centers,weights=alpha[mask[:,j],j])
   else: v=np.median(centers)
   yy.append(max(0,(y0-v)*ymax/height))
  y=np.interp(X[0],xp,yy,left=0,right=0)
  area=np.trapezoid(y,xt)
  mean=np.trapezoid(y*xt,xt)/area
  h=.5
  crossings=[]
  for k in np.where(np.diff(y>h))[0]:
   crossings.append(xt[k]+(xt[k+1]-xt[k])*(h-y[k])/(y[k+1]-y[k]))
  yield [mean,area,crossings[0],crossings[-1]]
if __name__=='__main__':
 with open('fig7_AppliedSciences.csv','w',encoding='utf-8',newline='') as f:
  w=csv.writer(f)
  w.writerow(['panel','bytes','profile','table_ms','approx_visible_center_ms','difference_ms','difference_px','center_min_ms','center_max_ms','area_min','area_max','approx_x_left_density_0.5','approx_x_right_density_0.5'])
  for p in range(4):
   estimates=np.array([list(curves(p,threshold=th,mode=md)) for th in [30,5,60,120] for md in ['median','mean']])
   for i in range(5):
    key,area,left,right=estimates[0,i]
    ref=table[p,i]
    delta=key-ref
    dx=delta*width/(limits[p][1]-limits[p][0])
    lo,hi=estimates[:,i,0].min(),estimates[:,i,0].max()
    a1,a2=estimates[:,i,1].min(),estimates[:,i,1].max()
    row=[chr(97+p),[1024,4096,8192,16384][p],labels[i],ref,*[round(float(v),5) for v in [key,delta,dx,lo,hi,a1,a2,left,right]]]
    print(*row)
    w.writerow(row)
