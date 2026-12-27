"""Affine matching with interval uncertainty. Input data are graph readings or published tables, never raw observations."""
import csv,sys,os,itertools,math,hashlib
from pathlib import Path
import numpy as np
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
A=P/'支持材料/复算附件/复算值'
D=P/'支持材料/博士论文复核/复核'
def csvread(fn):
    with open(fn,encoding='utf-8-sig') as f:return list(csv.reader(f))[1:]
def save(fn,data):
    with open(fn,'w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(data)
def inputs(outer):
    sets={}
    def put(name,x,y,err):
        sets[name]=np.array(x,dtype=float),np.array(y,dtype=float),np.broadcast_to(err,len(y)).copy()
    B=csvread(D/'读数/图6-4全线候选.csv')
    names=['QoSbased','FCFS','LCFS']
    for k,name in enumerate(names):
       val=[int(q) for row in B if row[0]==name for q in row[1:9]]
       put('S'+str(k),[7,30,50,70,110,130,160,190],val,[1.5]+[.5]*7)
       lo,hi=outer[k]
       put('T'+str(k),[7,30,70,100,130,160,190],(lo+hi)/2,(hi-lo)/2)
    extra=csvread(A/'extra.csv')
    for f in range(1,6):
        for k,s in enumerate(['MEMBLB','TTVBLB','GABLB','single curve']):
            rows=[row for row in extra if int(row[1])==f and row[3]==s and row[0].startswith('569')]
            if not rows:continue
            put(f'E{f}.{k}',[row[2] for row in rows],[row[6] for row in rows],[.19,.0008,.0039,1.4,.12][f-1])
    L=csvread(A/'tables.csv')
    for i in ['1','2']:
        rows=[row for row in L if row[0]=='3' and row[2]==i]
        for j in (5,7):put('load'+i+'.'+str(j),range(1,6),[row[j] for row in rows],0.)
    for name,y in (('u',[15,12,5,7,9,4,1]),('v',[13,8,7,5,12,5,3]),('w',[13,8,7,5,12,5,2]),('d',[180,82,4,20,61,5,20]),('e',[180,82,4,20,61,5,29])):
        put('knn'+name,range(1,8),y,0.)
    return sets
def affine(s,t,scale=1):
    # For a>=0, pairwise constraints for a*x+b=y with independent input and output errors.
    _,u,eu=s;_,v,ev=t
    i,j=np.triu_indices(len(u),1)
    q=(v[i]-v[j])-scale*(ev[i]+ev[j])
    def possible(sgn):
        h=sgn*(u[i]-u[j])+scale*(eu[i]+eu[j])
        g=sgn*(u[i]-u[j])-scale*(eu[i]+eu[j])
        r=(v[i]-v[j])+scale*(ev[i]+ev[j])
        h=np.r_[h,-g]; w=np.r_[q,-r]
        if np.any((h==0)&(w>0)):return None
        lo=max(0,np.max(w[h>0]/h[h>0],initial=-np.inf))
        hi=np.min(w[h<0]/h[h<0],initial=np.inf)
        if hi<=0 or lo>hi+1e-11:return None
        return (sgn*lo,sgn*hi)
    return possible(1) or possible(-1)
def matches(s,t,k):
    a,b=len(s[0]),len(t[0])
    for i,j in itertools.product(range(a-k+1),range(b-k+1)):
        for reverse in (0,1):
            ss=tuple(w[i:i+k] for w in s)
            tt=tuple(w[j:j+k][::-1] if reverse else w[j:j+k] for w in t)
            if any(np.ptp(v[1])<=2*np.max(v[2]) for v in (ss,tt)):continue
            z=affine(ss,tt)
            yield i,j,reverse,z
def same(s,t):
    w,i,j=np.intersect1d(s[0],t[0],return_indices=True)
    return tuple(v[i] for v in s),tuple(v[j] for v in t)
