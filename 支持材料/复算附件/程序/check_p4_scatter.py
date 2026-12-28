"""Compare visible high-latency traces across two scatter panels in Applied Sciences, Fig. 6.
This is exploratory image comparison after seeing the figures, not a test or a recovery of 12,000 samples.
Usage: python check_p4_scatter.py [PDF folder].
"""
from pathlib import Path
import csv
import sys
import numpy as np
from pypdf import PdfReader

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('核心论文包')
pdf=PdfReader(next(root.glob('文献4*.pdf')))
p=pdf.pages[7].images
R,G,B=np.asarray(p[0].image.convert('RGB')).astype(float).transpose(2,0,1)
r,g,b=np.asarray(p[3].image.convert('RGB')).astype(float).transpose(2,0,1)
assert R.shape==(600,765) and r.shape==(603,759)
# Both original panels use the same horizontal range (0 to 12000), drawn across 683 pixels.
# Relative x-coordinates 0...682 are counted from the near edge of each y-axis.
A=(R-np.maximum(G,B))[:,55:738]
D=(g-np.maximum(r,b))[:,49:732]

def centers(contrast,th,cut):
 mask=contrast>th
 mask[:17,:]=False
 mask[:130,:180]=False  # legend
 mask[cut:,:]=False
 cols=np.where(mask.any(axis=0))[0]
 runs=np.split(cols,np.flatnonzero(np.diff(cols)>1)+1)
 return np.array([part.mean() for part in runs if len(part)])

def compare(x,y,tol=2):
 shifts=np.arange(-341,342)
 dist=np.abs((x[None,:,None]-y[None,None,:]-shifts[:,None,None]+341.5)%683-341.5)
 counts=np.sum(np.min(dist,axis=2)<=tol,axis=1)
 elsewhere=counts[abs(shifts)>5]
 return [counts[341],counts[336],counts[346],np.median(elsewhere),np.max(elsewhere)]
if __name__=='__main__':
 with open('fig6_AppliedSciences.csv','w',encoding='utf-8',newline='') as f:
  w=csv.writer(f)
  w.writerow(['crop','contrast_min_exclusive','row_a_max_exclusive','row_d_max_exclusive','a_runs','d_runs','matched_2px','matched_1px','if_shift_-5','if_shift_+5','median_if_shift_gt5','max_if_shift_gt5','centers_a','centers_d'])
  for note,cutA,cutD in [('wide',420,351),('upper',418,349),('upper_minus_1row',417,348),('upper_plus_1row',419,350),('wide_minus_1row',419,350),('wide_plus_1row',421,352)]:
   for th in (50,20,30,80,120,180,254):
    x,y=centers(A,th,cutA),centers(D,th,cutD)
    m,neg,pos,mid,hi=compare(x,y)
    n=compare(x,y,tol=1)[0]
    row=[note,th,cutA,cutD,len(x),len(y),m,n,neg,pos,mid,hi,' '.join(map(str,x)),' '.join(map(str,y))]
    w.writerow(row)
    if th==50: print(*row)
