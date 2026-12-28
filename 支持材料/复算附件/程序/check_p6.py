"""Recover approximate plotted traces from Figure 5 and compare the printed decisions in Table 1.
The windows are selected visually after inspection. The correlations are descriptive only.
Usage: python check_p6.py [PDF folder]. Requires numpy, pillow and pypdf.
"""
from pathlib import Path
import csv
import sys
import numpy as np
from pypdf import PdfReader

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('核心论文包')
pdf=PdfReader(next(root.glob('文献6*.pdf')))
rgb=np.asarray(pdf.pages[10].images[0].image.convert('RGB')).astype(float)
assert rgb.shape[:2]==(717,921)
R,G,B=rgb.transpose(2,0,1)
Y,X=np.mgrid[:G.shape[0],:G.shape[1]]
n=(X[0]-81.7)*288/(900.6-81.7)
windows=[(10,60),(100,135),(150,195),(205,255)]
def trace(g=205,delta=30,method='weighted'):
  masks=[(R-G>delta)&(R-B>delta/3)&(G<g)&(Y>95)&(Y<343),
         (B-G>delta)&(B-R>delta)&(G<g)&(Y>270)&(Y<580)]
  curves=[]
  for m in masks:
   ix=np.where(m.sum(axis=0)>0)[0]
   heights=[]
   for j in ix:
    ys=Y[m[:,j],j]
    if method=='weighted': heights.append(np.average(ys,weights=255-G[m[:,j],j]))
    else: heights.append(np.median(ys))
   h=1-(np.array(heights)-14.5)*.35/(659.5-14.5)
   curves.append(np.interp(np.arange(1,289),n[ix],h))
  return np.array(curves)
if __name__=='__main__':
 L,D=trace()
 with open('fig5_RISTI_trace.csv','w',encoding='utf-8',newline='') as out:
  w=csv.writer(out)
  w.writerow(['interval','approx_H_DISCOVER','approx_H_DECLINE','approx_decline_minus_discover','selected_range'])
  for i in range(1,289):
   label=next((f'{a}-{b}' for a,b in windows if a<=i<=b),'')
   w.writerow([i,round(D[i-1],6),round(L[i-1],6),round(L[i-1]-D[i-1],6),label])
 with open('fig5_RISTI_summary.csv','w',encoding='utf-8',newline='') as out:
  w=csv.writer(out)
  w.writerow(['max_G','min_delta','method','first','last','median_gap','sd_gap_population','first_difference_pearson','median_gap_px','sd_gap_px'])
  for g,delta in [(205,30),(160,40),(220,20)]:
   for method in ['weighted','median']:
    L,D=trace(g,delta,method)
    for a,b in windows:
     l,d=L[a-1:b],D[a-1:b]
     med,sd=np.median(l-d),np.std(l-d)
     r=np.corrcoef(np.diff(l),np.diff(d))[0,1]
     row=[g,delta,method,a,b,*[round(float(v),6) for v in [med,sd,r,med*645/.35,sd*645/.35]]]
     print(*row)
     w.writerow(row)
 # Public table, in the displayed row order.
 obs=np.array([[.7099,.6718,.6947,.6385,.6689,.6427,.5582,.6295,.5941],
               [.8572,.7694,.7906,.8791,.7508,.8152,.6593,.6084,.6497]])
 static=np.array([.65,.78])[:,None]
 dynamic=np.tile([[.7935,.6796,.7167],[.8997,.8031,.8212]],(1,3))
 printed=np.array([[0,0,0,1,0,1,1,1,1],[1]*9])
 assert printed.sum()==14 and (obs<static).sum()==10 and (obs<dynamic).sum()==18
 print('Traditional mismatches in table row numbers:',1+np.flatnonzero(printed!=(obs<static)))
 # Counterexample to attributing positive-only performance uniquely to dynamics.
 # A fixed threshold equal to the largest reported value per class suffices on the published positive cases.
 print('Counts at the two class-specific maximum thresholds, held constant across all intervals:',(obs<dynamic.max(axis=1)[:,None]).sum())
 with open('RISTI18.csv','w',encoding='utf8',newline='') as f:
  w=csv.writer(f);w.writerow(['row','class','group','time','H','traditional_threshold','traditional_printed','traditional_recalc','match','dynamic_threshold','dynamic_printed','dynamic_recalc','fixed_max_recalc'])
  for j in range(2):
   for k in range(9):
    v=obs[j,k];u=static[j,0];z=dynamic[j,k];q=printed[j,k]
    w.writerow([9*j+k+1,('DISCOVER','DECLINE')[j],1+k//3,[50,100,200][k%3],v,u,q,int(v<u),int((v<u)==q),z,1,int(v<z),int(v<dynamic[j].max())])
