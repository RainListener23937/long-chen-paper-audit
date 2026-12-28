"""Numerical audit of the published, static Figure 5 and Table 1.
Run in an empty work folder. Pass the article PDF or a folder containing 文献6*.pdf.
Requires pypdf, Pillow, numpy. No network I/O and no data generation.
"""
from pathlib import Path
import csv
import sys
from itertools import product
import numpy as np
from pypdf import PdfReader

root = Path(sys.argv[1])
pdf = PdfReader(root if root.is_file() else next(root.glob('文献6*.pdf')))
im = pdf.pages[10].images[0].image
assert im.size == (921,717)
R,G,B = np.asarray(im.convert('RGB'), dtype=float).transpose(2,0,1)
depth = 255-G
rows,cols = np.indices(G.shape)
slots = np.arange(1,289)
sy = 645/.35
def X(t): return 81.7 + (818.9/288)*t
def H(y): return 1-(y-14.5)/sy
def Y(h): return 14.5+(1-h)*sy
def write_csv(filename,header,data):
    with open(filename+'.csv','w',newline='',encoding='utf8') as out:
        writer = csv.writer(out)
        writer.writerow(header.split())
        writer.writerows(data)
def cosine(parts,a,b):
    left=round(X(a-.5))
    right=round(X(b+.5))
    c,u,v=parts[...,left:right].sum(-1)
    return c/np.sqrt(np.maximum(1,u*v))

# Separate the strokes in blank space, relying on no assumed vertical shift.
lim = np.interp(cols[0],[0,295,352,824,900],[210,210,417,417,210])
red = (rows>=97)&(rows<lim)
blue = (rows>=lim)&(rows<580)
offsets=np.arange(150,271)
def register(cut,dx):
    a = (np.maximum(0,depth-cut)*red)[96:344]
    b = np.roll(np.maximum(0,depth-cut)*blue,-dx,axis=1)
    out=np.empty((3,len(offsets),depth.shape[1]))
    out[1]=(a*a).sum(axis=0)
    for j,k in enumerate(offsets):
        b32=b[96+k:344+k]
        out[0,j]=(a*b32).sum(axis=0)
        out[2,j]=(b32*b32).sum(axis=0)
    return out

def summary():
    blocks=[(10,60),(73,88),(97,138),(100,135),(140,145),(141,145),(147,198),
            (150,195),(199,204),(205,255),(205,260),(263,275),(278,285)]
    windows=[]
    details=[]
    for cut in (0,20,40):
        for dx in (0,-3,3):
            parts=register(cut,dx)
            for a,b in blocks:
                scores=cosine(parts,a,b)
                best=int(offsets[np.argmax(scores)])
                windows.append([cut,dx,a,b,best,round(best/sy,6),round(max(scores),6)])
            if dx==0:
                for t in slots:
                    scores=cosine(parts,t,t)
                    best=int(offsets[np.argmax(scores)])
                    details.append([cut,t,best,round(best/sy,6),round(max(scores),6)])
    write_csv('windows','cut dx first last optimal_vertical_px corresponding_H cosine',windows)
    write_csv('per_slot','cut slot optimal_vertical_px corresponding_H cosine',details)
    for row in windows:
        if row[:2]==[20,0]:print(*row)

thresholds={50:[.7935,.8997],100:[.6796,.8031],200:[.7167,.8212]}
classes=['DISCOVER','DECLINE']
def measurements():
    pts=[]
    for t,v in thresholds.items():
        for label,th in zip(classes,v):
            xx,yy=X(t),Y(th/.95)
            x,y=round(xx),round(yy)
            # Four diagonal arms. Keep the least of the four local peak intensities.
            diag=min(depth[y+i-1:y+i+2,x+j-1:x+j+2].max() for i,j in product([-3,3],repeat=2))
            pts.append([t,label,th,round(th/.95,7),round(xx,3),round(yy,3),
                        x,y,int(R[y,x]),int(G[y,x]),int(B[y,x]),int(depth[y,x]),int(diag)])
    write_csv('six_points','slot class printed_threshold forecast_implied x_px y_px x_rounded y_rounded R G B depth min_diag_depth',pts)
    for row in pts:print(*row)
    table=[]
    for g,delta in [(205,30),(160,40),(220,20)]:
        masks=[(B-G>delta)&(B-R>delta)&(G<g)&(rows>270)&(rows<580),
               (R-G>delta)&(R-B>delta/3)&(G<g)&(rows>95)&(rows<343)]
        for meth in ('weighted','median'):
            for j,m in enumerate(masks):
                ix=np.flatnonzero(m.any(axis=0))
                yy=[np.average(rows[m[:,k],k],weights=depth[m[:,k],k]) if meth=='weighted'
                    else np.median(rows[m[:,k],k]) for k in ix]
                h=np.interp(X(slots),ix,H(np.array(yy)))
                forecast=[h[0]]
                for current in h:
                    forecast.append(.65*current+.35*forecast[-1])
                for t,v in thresholds.items():
                    table.append([t,classes[j],g,delta,meth,v[j],round(h[t-1],7),round(.95*forecast[t-1],7),
                                  round(.95*h[t-1],7),round(.95*forecast[t],7)])
    write_csv('thresholds','slot class max_G min_delta method printed H_centerline threshold_from_prior threshold_from_same_raw threshold_after_current',table)
    for row in table[:6]:print(*row)

def shifted_counts():
    records=[]
    for minimum,arm_minimum in [(40,25),(70,30),(90,40),(110,50)]:
        for shift in range(-49,89):
            count=0
            for t,theta in thresholds.items():
                for j,q in enumerate(theta):
                    x,y=round(X(t+shift)),round(Y(q/.95))
                    diag=min(depth[y+i-1:y+i+2,x+k-1:x+k+2].max() for i,k in product([-3,3],repeat=2))
                    color=(R[y,x]>B[y,x]) if j else (B[y,x]>R[y,x])
                    count+=int(depth[y,x]>=minimum and diag>=arm_minimum and color)
            records.append([minimum,arm_minimum,shift,count])
    write_csv('offset_check','min_depth min_diag_depth common_horizontal_shift_slots matches_out_of_6',records)

def bound():
    # At 190...199 the uppermost dark pixels in the entire panel are on
    # the red line, and all other strokes are included as potential candidates.
    # Weak center + arm criteria are necessary only under a stated reading model.
    summaries=[]; detail=[]
    def anynear(y,x):
        return np.maximum.reduce([np.roll(depth,(y+dy,x+dx),axis=(0,1))
                                  for dy,dx in product((-1,0,1),repeat=2)])
    diag=np.minimum.reduce([anynear(dy,dx) for dy,dx in product((-3,3),repeat=2)])
    for level,arms in [(40,25),(60,0),(70,0),(80,0),(90,0),(100,0)]:
        mask=(depth>=level)&(diag>=arms)&(rows>=25)&(rows<=650)
        for xerr in (1.,1.5,2.,2.5):
            top=[]
            for t in range(199,189,-1):
                yy=np.nonzero(mask&(np.abs(cols-X(t))<=xerr))[0]
                y=int(yy.min())
                top.append(y)
                detail.append([level,arms,xerr,t,round(X(t),4),y,round(H(y-3),8),round(.65*.35**(199-t),10)])
            top=np.array(top)
            for margin in (1,2,3,4,5):
                upper=.95*(.65*.35**np.arange(10)@H(top-margin)+.35**10)
                summaries.append([level,arms,xerr,margin,round(upper,8),int(upper<.82115)])
    write_csv('upper_200','min_depth min_diag_depth x_tol_px vertical_margin_px threshold_upper below_lower_rounding_edge',summaries)
    write_csv('upper_200_pixels','min_depth min_diag_depth x_tol_px slot x_px first_visible_y upper_H_at_3px weight',detail)
    for r in summaries:
        if r[2]==1.5 and r[3]==3: print(*r)
if __name__=='__main__':
    measurements()
    shifted_counts()
    bound()
    summary()
