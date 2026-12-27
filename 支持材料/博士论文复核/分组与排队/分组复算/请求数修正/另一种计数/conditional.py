from build import *
import csv
from itertools import permutations
def sign(x):return int(x>0)-int(x<0)
def keepgap():
    for even in set(permutations((4,12,4,6,14))):
        for odd in ((7,15),(15,7)):
            v=(1,even[0],odd[0],*even[1:],odd[1])
            for signs in product([-1,1],repeat=8):
                yield tuple((n+i*d)//2 for n,i,d in zip(T,signs,v))
def bend(a,b,c):return sign(a+c-2*b)
def kink(v=()):
    j=len(v)
    if j==8:
        yield v;return
    for r in options[j]:
        if sign(2*r-T[j])!=sign(F[j]-L[j]):continue
        if j>=2:
            if bend(v[-2],v[-1],r)!=bend(F[j-2],F[j-1],F[j]):continue
            if bend(T[j-2]-v[-2],T[j-1]-v[-1],T[j]-r)!=bend(L[j-2],L[j-1],L[j]):continue
        yield from kink(v+(r,))
def alt():
    return product(*(opts if j%2==0 else (F[j],) for j,opts in enumerate(options)))
def fixed():
    return product(*(opts if j>=6 else (F[j],) for j,opts in enumerate(options)))
def exactgap():
    return product(*[(f,l) for f,l in zip(F,L)])
if __name__=='__main__':
    with open('audit.in','w') as out:
        for i,f in enumerate([keepgap,kink,fixed,alt,exactgap]):
            v=list(f())
            print(f.__name__,len(v))
            assert len(set(v))==len(v)
            for a in v:
                assert all(r in opts for r,opts in zip(a,options))
                print(i,*a,file=out)

