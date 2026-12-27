from itertools import product,permutations
from collections import Counter
A=[(13,10,15,13,12),(10,11,15,16,11),(11,11,17,15,9)]
B=[(12,11,11,14,15),(12,11,12,17,11),(8,15,12,14,14)]
M=[[1,3,2,2,2],[2,2,2,2,2],[2,2,2,3,2],[2,2,2,2,2],[1,2,2,2,2]]
def subsets(k):
 r=[a-sum(m) for a,m in zip(A[k],M)]
 c=[b-sum(m) for b,m in zip(B[k],zip(*M))]
 def rec(i,s):
  if i==5:
   if sum(c)==0:yield tuple(s)
   return
  for z in product(*[range(min(m,v)+1) for m,v in zip(M[i],c)]):
   if sum(z)!=r[i]:continue
   for j,a in enumerate(z):c[j]-=a
   yield from rec(i+1,s+[z])
   for j,a in enumerate(z):c[j]+=a
 return list(rec(0,[]))
def jobs(a,b,c):
 return [(i+1,j+1,1+(v<a[i][j]),1+(v<b[i][j]),1+(v<c[i][j])) for i in range(5) for j in range(5) for v in range(M[i][j])]
if __name__=='__main__':
 ff=[subsets(k) for k in range(3)]
 print([len(v) for v in ff])
 for z in product(*ff):
  j=jobs(*z);ids=Counter(x[2:] for x in j)
  if len(ids)==8:
   print(ids);print(z);break
