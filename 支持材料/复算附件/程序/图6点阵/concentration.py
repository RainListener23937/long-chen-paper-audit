from witness import *
def prepare(A,x,y,n):
 order=np.argsort(x)
 counts=np.bincount(x)
 ind=np.arange(len(x))-np.repeat(np.r_[0,np.cumsum(counts)[:-1]],counts)
 mat=np.full((len(counts),counts.max()),len(x),dtype=int)
 mat[x[order],ind]=order
 return mat
def assignment(dual,A,y,mat,n,k,mu):
 # 每个中心前 k 次按调整成本选取。若允许支付固定附加费而多选，则超过 k 次的最便宜位置取本列最小值。
 yp=y-A.T@dual
 costs=np.r_[yp,1000.][mat]
 idx=np.argsort(costs,axis=1)[:,:13]
 i=np.take_along_axis(mat,idx,axis=1)
 v=np.take_along_axis(costs,idx,axis=1)
 take=(np.minimum(k,np.maximum(0,n[:,None]-np.arange(13)[None,:]*k))*(v<v[:,0,None]+mu))
 extra=n-take.sum(1)
 take[:,0]+=extra
 value=float(np.sum(v*take)+mu*extra.sum()+dual.sum())
 sol=np.bincount(i.ravel(),weights=take.ravel(),minlength=len(y)+1)[:-1]
 return value,sol,extra.sum()
def update(A,x,y,n,rows,k=3,mu=8,steps=200):
 mat=prepare(A,x,y,n)
 dual=np.maximum(rows+54,0)/13
 best=-1e9
 for t in range(steps):
  val,sol,extra=assignment(dual,A,y,mat,n,k,mu)
  if val>best:
   best=val
   bestdual=dual.copy()
  inc=1-A@sol
  lr=(.15/(1+t*.06)**.65)*(1-t/steps)**.5
  dual=np.maximum(0,dual+lr*inc)
 return best,bestdual
