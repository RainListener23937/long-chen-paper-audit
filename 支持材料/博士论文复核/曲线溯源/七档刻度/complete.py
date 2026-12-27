"""图 6-3 原图七档共用整数刻度。运行 python3 -B complete.py 项目根目录。"""
from raw import *
import csv
im,rgb,d,c,cal=raw()
n=np.array([7,30,70,100,130,160,190])
x=np.arange(497,985)
V=np.array([[30,130,330,555,880,1355,1980],[30,105,355,755,1655,2455,3855],[30,105,380,655,1455,2255,3555]])
from collections import defaultdict
from itertools import chain,product
from check_fig63 import segments,edges
from math import gcd,isqrt
def init(level,cal,mod=1,skip=-1):
    sx,bx,sy,by,gx=cal
    ax=bx+sx*n,sy,by
    vis=d>=level
    samples=[]
    for x,t,sy,by in segments(ax):
        take=x%mod!=skip
        samples.append((x[take],t[take],sy,by))
    early=tuple(edges(vis,s) for s in samples[:3])
    late=[]
    for hue in [(abs(c)<=5)&(np.arange(len(c))[:,None]>=1500)&(np.arange(len(c))[:,None]<1665),c>0,c<0]:
        mask=vis&hue
        late.append(tuple(edges(mask,s) for s in samples[3:]))
    return early,late
def possible(E,h,res):
    out=[[(a,b) for a in e if a%h==res for b in e[a] if b%h==res] for e in E]
    return out
def extend(q):
    b=[(a,b) for a,b in q[0]]
    for p in q[1:]:
        b=[r+(j,) for r in b for i,j in p if i==r[-1]]
    return b
def div(g):
    return set(chain.from_iterable([(i,g//i) for i in range(1,isqrt(g)+1) if g%i==0]))
def solve(E,Y,minimum=17):
    def options(a):
        A,B,C=a
        sets=set()
        for i in A:
          for j in A[i]:
            for k in B.get(j,()):
                g=gcd(j-i,k-j)
                if g<minimum:continue
                for l in C.get(k,()):
                    G=gcd(g,l-k)
                    if G<minimum:continue
                    for h in div(G):
                        if h>=minimum:sets.add((h,i%h))
        return sets
    keys=set.intersection(*(options(y) for y in Y))
    out={}
    for h,q in sorted(keys):
        p=[extend(possible(E+y,h,q)) for y in Y]
        if all(p):out[h,q]=p
    return keys,out
def points(v,C):
    sx,bx,sy,by,_=C
    y=np.array([np.rint(by+sy*np.interp(x,sx*n+bx,line)).astype(int) for line in v])
    Q=d[y,x]
    hue=c[y,x]
    good=np.array([(abs(hue[0])<=5)&(y[0]>=1500)&(y[0]<1665),hue[1]>0,hue[2]<0])
    good[:,x<745]=True
    return Q,good,y,hue
def save(fn,rows):
    with open(fn,'w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(rows)
def validate():
    u=V-1
    for i in [104,129]:
        u[1,1]=i
        q,g,y,c=points(u,cal)
        print('step25 residue4 F30=',i,'early D>=40',int((q[:,x<745]>=40).sum()),'missed',[(str('QFL'[k]),int(x[j])) for k,j in zip(*np.where(q<40))])
    q,g,y,hue=points(V,cal)
    assert g.all() and (q>=35).all()
    save('all1464.csv',[['line','column','row','D','red_minus_blue','color_if_required','D35','D40']]+[['QFL'[k],x[j],y[k,j],q[k,j],hue[k,j],int(g[k,j]),int(q[k,j]>=35),int(q[k,j]>=40)] for k in range(3) for j in range(len(x))])
    cases=[]
    gray=255-rgb.mean(axis=2)
    for last in [3830,3855]:
        vv=V.copy();vv[1,-1]=last
        for omit in range(-1,18):
            frame=axes(gray,omit,page=89)
            q,g,_,_=points(vv,frame)
            cases.append([last,omit,int(g.sum()),q.min(),*map(int,[((q>=t)&g).sum() for t in [30,35,40,45,50]])])
        print(last,'base',cases[-19], 'all',sum(r[5]==1464 for r in cases[-19:]),'min',min(r[5] for r in cases[-19:]))
    save('calibration.csv',[['F190','omit','hue_ok','min_D','D30','D35','D40','D45','D50']]+cases)
def tests():
    record=[['D','step','residue','series','7','30','70','100','130','160','190']]
    alt=[['D','modulus','skip','kept_grids','max_step','largest_grids']]
    for level in range(30,46):
        E,Y=init(level,cal)
        prior,out=solve(E,Y,minimum=19)
        print(level,'h>=19',len(prior),'full',len(out),'max',max(out) if out else '-')
        for (h,r),p in out.items():
            for k,paths in enumerate(p):
                for trace in paths:record.append([level,h,r,'QFL'[k],*trace])
        if level==35:
            assert max(out)==(25,5) and [len(y) for y in out[25,5]]==[1,2,1]
        if level==40:
            assert list(out)==[(19,15)]
    save('integer.csv',record)
    for t in (35,40):
        for m in (2,3,4,5):
            for i in range(m):
                _,o=solve(*init(t,cal,m,i),minimum=19)
                h=max(o)[0]
                alt.append([t,m,i,len(o),h,' '.join(str(r) for z,r in o if z==h)])
    save('holdback.csv',alt)
if __name__=='__main__':
    validate();tests()
