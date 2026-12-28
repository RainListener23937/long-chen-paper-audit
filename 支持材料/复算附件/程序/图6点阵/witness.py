from bounds import *
def setup(tol=2):
 A,X,x,y,lo,hi,ok=problem(tol)
 n=np.bincount(np.arange(1,12001)*931//12000)
 peak=np.full(932,0)
 np.minimum.at(peak,x,y)
 c=y-peak[x]
 print('target',-12000*733*.684/9-n@peak,'n at edges',n[:8],n[-8:])
 return A,X,x,y,c,n,peak
def witnesses(p,mod=0,sl=5,bias=1,verbose=False):
 A,X,x,y,c,n,peak=p
 rows=np.arange(A.shape[0])
 B=A.tocsc()
 picked=(c==0).astype(int)
 nr=n.copy()-X@picked
 used=A@picked
 remaining=np.diff(A.indptr)
 uniq=np.where((used==0)&(remaining==1))[0]
 choices=np.unique(A.indices[A.indptr[uniq]])
 picked[choices]=1
 nr=n.copy()-X@picked
 used=A@picked
 if verbose:print('forced',picked.sum(),(used>0).sum(),c@picked,nr.min())
 # 中段用满足同余式的中心覆盖密集区域，同一菱形内 13 个点对应不同余数。
 tile=((x+sl*y)%13==mod)
 for col in np.where(tile)[0]:
  indices=B.indices[B.indptr[col]:B.indptr[col+1]]
  if np.sum(used[indices]==0)>=12 and nr[x[col]]>0:
   picked[col]+=1
   used[indices]+=1
   nr[x[col]]-=1
 if verbose:print('seeded',picked.sum(),(used>0).sum(),c@picked,nr.min())
 # 优先处理覆盖选择较少的像素
 for row in np.argsort(remaining,kind="stable"):
  if used[row]:continue
  opt=A.indices[A.indptr[row]:A.indptr[row+1]]
  opt=opt[nr[x[opt]]>0]
  if not len(opt):
   if verbose:print('out of candidates')
   return None
  if len(opt)==1:best=opt[0]
  else:
   scores=[]
   for col in opt:
    inds=B.indices[B.indptr[col]:B.indptr[col+1]]
    cnt=np.sum(used[inds]==0)
    scores.append((cnt**bias)/(c[col]+.001))
   best=opt[np.argmax(scores)]
  picked[best]+=1
  used[B.indices[B.indptr[best]:B.indptr[best+1]]]+=1
  nr[x[best]]-=1
 if verbose:print('greedy',picked.sum(),(used>0).sum(),c@picked,nr.min())
 for col in np.argsort(-c,kind="stable"):
  if not picked[col] or c[col]==0:continue
  inds=B.indices[B.indptr[col]:B.indptr[col+1]]
  if np.min(used[inds])>=2:
   picked[col]-=1
   used[inds]-=1
   nr[x[col]]+=1
 assert np.min(used)>=1 and np.min(nr)>=0
 if verbose:print('final',picked.sum(),(used>0).sum(),c@picked,nr.min(),1-9*(n@peak+c@picked)/12000/733)
 return picked
