from render import *
from scipy.ndimage import binary_dilation,binary_erosion
from scipy.sparse import coo_matrix,csr_matrix
params=fit()
s0=params[:2]
b0=params[2:]
D=(abs(np.arange(-2,3)[None,:])+abs(np.arange(-2,3)[:,None])<=2)
def basis():
 x=np.arange(-3,935); y=np.arange(-100,-10)
 X=np.arange(-2,686); Y=np.arange(-70,-10)
 W,H=[weights(p[:,None],b+s*g[None,:],s) for p,g,b,s in zip([X,Y],[x,y],b0,s0)]
 return x,y,X,Y,W,H
def decode(tol=2,verbose=True):
 x,y,X,Y,W,H=basis()
 a=images[2][(Y+y0s[2])[:,None],(X+x0s[2])[None,:],:]
 red=contrast(a,0).astype(float)
 valid=(X[None,:]>=-2)&(X[None,:]<=685)&(Y[:,None]>=-67)&(Y[:,None]<=-11)
 N=len(y)*len(x)
 from scipy.sparse import kron
 A=kron(csr_matrix(H),W,format='csr')
 A=A[valid.ravel()]
 keep=A.data>1e-10
 A.data[~keep]=0
 A.eliminate_zeros()
 target=red[valid]
 minmask=np.zeros(N,np.uint8); maxmask=np.ones(N,np.uint8)
 groups=[]
 for k in np.unique(np.diff(A.indptr)):
  ix=np.where(np.diff(A.indptr)==k)[0]
  starts=A.indptr[ix,None]+np.arange(k)
  ids=A.indices[starts]; vals=A.data[starts]*255
  patterns=((np.arange(2**k)[:,None] >> np.arange(k)[None,:])&1).astype(np.uint8)
  possible=abs(vals@patterns.T-target[ix,None])<=tol
  if verbose: print('k',k,'count',len(ix),'zero',np.sum(~possible.any(1)),'unique',np.sum(possible.sum(1)==1))
  groups.append((ids,patterns,possible))
 it=0
 while True:
  it+=1
  before=(minmask!=maxmask).sum()
  for ids,patterns,possible in groups:
   # 剔除与已知状态不相容的局部解
   choices=2**np.arange(patterns.shape[1])
   must=minmask[ids]@choices
   can=maxmask[ids]@choices
   ind=np.arange(len(patterns))
   possible &= ((can[:,None] & ind[None,:]) == ind[None,:]) & ((must[:,None]&ind[None,:])==must[:,None])
   if np.any(~possible.any(1)):
    print('conflicting',np.sum(~possible.any(1)))
    raise ValueError('pixel mask incompatible')
   allat=possible.astype(np.int32)@patterns.astype(np.int32)
   np.maximum.at(minmask,ids,(allat==possible.sum(1)[:,None]).astype(np.uint8))
   np.minimum.at(maxmask,ids,(allat>0).astype(np.uint8))
  if verbose:print('it',it,'undecided',np.sum(minmask!=maxmask),'left > right',np.sum(minmask>maxmask))
  if np.sum(minmask!=maxmask)==before:break
 def arr(w):return w.reshape(len(y),len(x))
 lo,hi=arr(minmask),arr(maxmask)
 # 假设各红色标记仅在可见带内，除纵向轴线外没有其他层遮挡。两条纵轴所在列的红色覆盖由轴线遮住。
 hi[:,(x==0)|(x==931)]=1
 ok=binary_erosion(hi,D)&(x[None,:]>=0)&(x[None,:]<=931)&(y[:,None]>=-90)&(y[:,None]<=-20)
 support=binary_dilation(ok,D)
 if verbose:
  print('red source pixels',lo.sum(),'indeterminate',np.sum((lo!=hi)&support),'unreachable',np.sum((lo>0)&(~support)))
 return lo,hi,ok,x,y
