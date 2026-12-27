"""Construct all minimal supports by rational elimination, enumerate rules independently."""
from pathlib import Path
from fractions import Fraction as R
from itertools import combinations,product
import math,os
from functools import reduce
A=Path.cwd()
N=[7,30,50,70,110,130,160,190]
F=[12,28,58,110,140,167,184,205]
L=[11,32,65,98,136,173,198,220]
Q=[14,74,115,154,235,264,305,330]
T=[f+l for f,l in zip(F,L)]
options=[[r for r in range(q) if 0<=t-r<q and abs(r-(t-r))<=15] for t,q in zip(T,Q)]
assert all(max(b)<min(c) for b,c in zip(options,options[1:]))
def nullspace(cols):
    m=len(cols)
    a=[[R(x) for x in v] for v in zip(*cols)]
    piv=[];i=0
    for j in range(m):
        for k in range(i,len(a)):
            if a[k][j]:break
        else:continue
        a[i],a[k]=a[k],a[i]
        a[i]=[v/a[i][j] for v in a[i]]
        for k in range(len(a)):
            if k!=i:a[k]=[x-a[k][j]*y for x,y in zip(a[k],a[i])]
        piv.append(j);i+=1
    if i!=m-1:return None
    j=next(k for k in range(m) if k not in piv)
    f=[R(1)]*m
    for r,p in enumerate(piv):f[p]=-a[r][j]
    if not all(f):return None
    z=math.lcm(*(x.denominator for x in f))
    f=[int(r*z) for r in f]
    n=math.gcd(*f)*(1 if f[0]>0 else -1)
    return [i//n for i in f]
def circuit(d):
    rows=[]
    for r in range(2,5):
        for I in combinations(range(8-d),r):
            u=nullspace([(1,j,N[j+d]-N[j]) for j in I])
            if u:
                a=[0]*8
                for j,v in zip(I,u):a[j]=v
                rows.append(tuple(a))
    return sorted(rows)
C=list(map(circuit,range(3)))
def choices():
    for d in range(3):
        for x,y in product(range(3),repeat=2):
            if x==y or (not d and x>y):continue
            for p,q0 in product(range(1,9),repeat=2):
                if math.gcd(p,q0)!=1:continue
                for q in [-q0,q0]:yield d,x,y,p,q
def coeff(rule):
    d,x,y,p,q=rule
    for row in C[d]:
        a=[0]*8;b=0
        for j,w in enumerate(row[:8-d]):
            for color,k,t in ((x,j+d,p*w),(y,j,q*w)):
                if color==0:a[k]+=t
                elif color==1:a[k]-=t;b+=t*T[k]
                else:b+=t*Q[k]
        yield [sum(map(abs,row)),b,*a]
def group(rule):
    d,x,y,p,q=rule
    return 16+(1 if max(p,abs(q))<=4 and (p==1 or abs(q)==1) else 0)+(256 if rule==(2,0,1,1,2) else 0)
def fit(v,rule):
    return max(R(abs(b+sum(j*k for j,k in zip(v,a))),n) for n,b,*a in coeff(rule))
if __name__=='__main__':
    print('lengths',list(map(len,options)),math.prod(map(len,options)))
    print('bounds',[(q[0],q[-1]) for q in options])
    inp=iter((A/'base.in').read_text().splitlines())
    for row in (F,L,Q):assert list(map(int,next(inp).split()))==row
    for r in C:
        m=int(next(inp));assert sorted([tuple(map(int,next(inp).split())) for _ in range(m)])==r
    print('exact minimal support matches',list(map(len,C)))
    with open('inequalities.txt','w') as file:
        for vals in options:print(vals[0],vals[-1],file=file)
        rules=list(choices())
        print(len(rules),file=file)
        for i,r in enumerate(rules):
            a=list(coeff(r))
            print(group(r),len(a),file=file)
            for v in a:print(*v,file=file)
    print('group counts',[sum((group(r)>>i)&1 for r in rules)for i in (0,4,8)])
    score=sorted((fit(F,r),r) for r in rules)
    print('best',score[:6])
    r=(2,0,1,1,2)
    for row,(n,b,*v)in zip(C[2],coeff(r)):
        print('certificate',row,abs(b+sum(j*k for j,k in zip(F,v))),n)

