"""Recover approximate plotted values from vector geometry, not original logs. Usage: python check_p5.py [PDF folder]."""
import csv
from pathlib import Path
import sys
import pdfplumber

d=Path(sys.argv[1]) if len(sys.argv)>1 else Path('核心论文包')
doc=pdfplumber.open(next(d.glob('文献5*.pdf')))
p=doc.pages[11]
q=doc.pages[12]
# Figure 7. The top and bottom coordinates of each y-axis correspond to the explicitly labeled values.
axes=[l for l in p.lines if l['width']==0 and l['height']>109]
assert len(axes)==4
tops=[l for l in p.lines if 17<l['width']<18 and l['height']==0]
assert len(tops)==32
with open('fig7_IJCCC.csv','w',encoding='utf-8',newline='') as out:
 w=csv.writer(out)
 w.writerow(['panel','access','block_size','drive','operation','axis_top_pt','axis_bottom_pt','axis_max','bar_top_pt','approx_MB_s'])
 for no,(ax,top,ac,sz) in enumerate(zip(axes,[6,60,5,40],['sequential']*2+['random']*2,['512B','64KB']*2)):
  print('panel',chr(97+no),'axis',ax['top'],ax['bottom'],'max',top)
  ordered=sorted(tops[8*no:8*no+8],key=lambda l:l['x0'])
  vals=[]
  for i,b in enumerate(ordered):
   v=(ax['bottom']-b['top'])*top/ax['height']
   vals.append(v)
   drive=['Xen','eCryptfs','dm-crypt','TCCVSS'][i//2]
   op=['read','write'][i%2]
   w.writerow([chr(97+no),ac,sz,drive,op,round(ax['top'],5),round(ax['bottom'],5),top,round(b['top'],5),round(v,4)])
   print(drive,op,'top',round(b['top'],5),'value',round(v,3))
  print('TCCVSS relative to eCryptfs read/write and dm-crypt read/write',*[round((vals[-2+i%2]/vals[i]-1)*100,3) for i in range(2,6)])
axes=[l for l in q.lines if l['width']==0 and l['height']>109]
assert len(axes)==2
xen=[r for r in q.rects if r['stroke'] and 2.3<r['width']<2.6 and r['top']>116]
red=[c for c in q.curves if c['stroke'] and 2.8<c['width']<3.0]
# Ignore legend elements in the bounding boxes of the legend
xen=[r for r in xen if not (r['x0']<145 and r['top']<122)]
assert len(xen)==len(red)==22,(len(xen),len(red))
with open('fig8_IJCCC.csv','w',encoding='utf-8',newline='') as out:
 w=csv.writer(out)
 w.writerow(['panel','operation','block_size','axis_top_pt','axis_bottom_pt','axis_max','Xen_y_pt','TCCVSS_y_pt','approx_Xen_KB_s','approx_TCCVSS_KB_s','approx_gap_KB_s','approx_loss_pct'])
 for j,(ax,op,top) in enumerate(zip(axes,['write','read'],[14000,12000])):
  print(op)
  for i,sz in enumerate(['16KB','32KB','64KB','128KB','256KB','512KB','1MB','2MB','4MB','8MB','16MB']):
   k=i+11*j
   assert abs((xen[k]['x0']+xen[k]['x1'])-(red[k]['x0']+red[k]['x1']))<0.02
   yb,yr=[(r['top']+r['bottom'])/2 for r in (xen[k],red[k])]
   b,r=[(ax['bottom']-y)*top/ax['height'] for y in (yb,yr)]
   loss=100*(b-r)/b
   print(sz,round(b),round(r),round(b-r),round(loss,2))
   w.writerow([chr(97+j),op,sz,round(ax['top'],5),round(ax['bottom'],5),top,round(yb,5),round(yr,5),round(b,1),round(r,1),round(b-r,1),round(loss,3)])
