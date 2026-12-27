from build import *
import numpy as np
import csv
def rank(length,small):
    scores=[]
    for rule in choices():
        d,x,y,p,q=rule
        if small and not (group(rule)&1):continue
        cs=zip(C[d],coeff(rule))
        best=max(R(abs(b+sum(i*j for i,j in zip(a,F))),n)for r,(n,b,*a) in cs if not any(r[length-d:]))
        scores.append((best,rule))
    raw=sorted(scores)
    norm=sorted((b/(rule[-2]+abs(rule[-1])),rule) for b,rule in scores)
    print(length,len(scores),'raw',raw[:4])
    print(length,len(scores),'scale',norm[:4])
for n in (6,7,8):
    for sm in(True,False):rank(n,sm)
cpath=Path(__file__).resolve().parents[4]/'复核/读数/图6-4全线候选.csv'
a=list(csv.reader(cpath.open(encoding='utf-8-sig')))
assert list(map(int,a[0][1:9]))==N
for x,row in zip(('FCFS','LCFS','QoSbased'),(F,L,Q)):
    assert list(map(int,next(v for v in a if v[0]==x)[1:9]))==row
# Exact rational minimax equation via 4x4 row reduction with residual pattern (-1,+1,+1,-1)
obs=[F[i+2]+2*L[i] for i in range(6)]
A=[[R(1),R(i),R(N[i+2]-N[i]),R(k),R(y)] for i,(k,y) in enumerate(zip([-1,1,1,-1],obs))]
for j in range(4):
    assert A[j][j]
    A[j]=[r/A[j][j] for r in A[j]]
    for i in range(4):
        if j!=i:A[i]=[r-A[i][j]*s for r,s in zip(A[i],A[j])]
a,b,c,e=[k[-1] for k in A]
print('intercept slope gap error',a,b,c,e)
pred=[a+b*i+c*(N[i+2]-N[i])-2*L[i] for i in range(6)]
print('Fhat',pred,'residual',[86*(f-z) for f,z in zip(F[2:],pred)])
# All 240 tails, all rules, no prefilter.
V=np.array([F[:6]+list(t) for t in product(*options[-2:])],dtype=np.int64)
mins=[(R(10**9),())]*len(V)
for rule in choices():
    M=np.array(list(coeff(rule)),dtype=np.int64)
    test=abs(V@M[:,2:].T+M[:,1])
    # Find an upper ratio by direct integer comparison, no floating comparison.
    tau=test[:,0]; norm=np.full(len(V),M[0,0],np.int64)
    for i in range(1,M.shape[0]):
        upd=test[:,i]*norm>tau*M[i,0]
        tau[upd]=test[upd,i]
        norm[upd]=M[i,0]
    mins=[min(old,(R(int(t),int(z)),rule)) for old,t,z in zip(mins,tau,norm)]
with open('tails.csv','w',newline='') as out:
    w=csv.writer(out)
    for v,(r,q) in zip(V,mins):w.writerow([v[-2],v[-1],r,*q])
print('best tails',sorted((r,tuple(map(int,v[-2:])),q) for v,(r,q) in zip(V,mins))[:10])

