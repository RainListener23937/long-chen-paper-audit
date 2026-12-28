"""运行前依次生成 fig8_IJCCC.csv、check_p6.py，全部仅复核公开论文中的呈现。"""
import csv
import numpy as np
from check_p6 import trace
from check_p4_followup import trace as density_trace, labels, calibrations
def io():
 with open('fig8_IJCCC.csv',encoding='utf8') as f: data=list(csv.DictReader(f))
 with open('paired_IO.csv','w',encoding='utf8',newline='') as f:
  w=csv.writer(f);w.writerow(['series','block_size','write','read','absdiff','relative_to_write_pct','finer_lower','finer_upper','common_integer_min','common_integer_max'])
  for s in ['Xen','TCCVSS']:
   for a,b in zip(data[:11],data[11:]):
    estimates=[]; errors=[]
    for t in [a,b]:
     y=float(t['axis_bottom_pt'])-float(t[s+'_y_pt'])
     scale=float(t['axis_max'])/(float(t['axis_bottom_pt'])-float(t['axis_top_pt']))
     estimates.append(scale*y);errors.append(scale*.06912/2)
    x,z=estimates
    l=max(v-e for v,e in zip(estimates,errors));h=min(v+e for v,e in zip(estimates,errors))
    row=[s,a['block_size'],*[round(v,4) for v in [x,z,abs(x-z),100*abs(x-z)/x,l,h]],int(np.ceil(l)) if np.ceil(l)<=h else '',int(np.floor(h)) if np.ceil(l)<=h else '']
    w.writerow(row)
    if s=='TCCVSS':print(*row)
 for j in [0,11]:
  for s in ['Xen','TCCVSS']:
   c=[(float(t['axis_bottom_pt'])-float(t[s+'_y_pt']))/.06912 for t in data[j:j+11]]
   print(j,s,'grid residual in pitches',np.round(np.subtract(c,np.round(c)),3))
def curves():
 L,D=trace()
 with open('risti_24h.csv','w',encoding='utf8',newline='') as f:
  w=csv.writer(f);w.writerow(['maxG','minDelta','method','first','last','gap_median','gap_sd','diff_r','screen'])
  for g,delta in [(205,30),(160,40),(220,20)]:
   for method in ['weighted','median']:
    L,D=trace(g,delta,method); rows=[]
    for i in range(0,288,12):
     l,d=L[i:i+12],D[i:i+12]
     med,sd=np.median(l-d),np.std(l-d)
     r=np.corrcoef(np.diff(l),np.diff(d))[0,1]
     if r>.9 and sd<.001: rows.append(i//12+1)
     w.writerow([g,delta,method,i+1,i+12,round(med,7),round(sd,7),round(r,7),int(r>.9 and sd<.001)])
    print(g,delta,method,len(rows),rows)
def density():
 with open('density_tail.csv','w',encoding='utf8',newline='') as f:
  w=csv.writer(f);w.writerow(['panel','series','above_5ms_visible_integral_fraction','lower','upper'])
  for p in range(4):
   settings=list(calibrations(p))
   for j,lab in enumerate(labels):
    a=[]
    for th in (30,5,60,120):
     for mode in ('median','weighted'):
      x0,y0=density_trace(p,j,th,mode)
      for x,base,sy in settings:
       y=np.interp(np.arange(x.size),x0,np.maximum(0,(base-y0)*sy),left=0,right=0)
       xt=np.r_[5.,x[x>5]]; yt=np.interp(xt,x,y)
       a.append(np.trapezoid(yt,xt)/np.trapezoid(y,x))
    row=[chr(97+p),lab,round(a[0],6),round(min(a),6),round(max(a),6)]
    w.writerow(row)
    if p==3 and j<3:print(*row)
if __name__=='__main__':io();curves();density()
