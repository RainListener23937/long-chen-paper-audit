from reverse import *
def problem(tol=2):
 lo,hi,ok,x,y=decode(tol,False)
 assert not np.sum(lo&~binary_dilation(ok,D))
 iy,ix=np.where(ok)
 counts=np.zeros_like(lo,dtype=int)
 counts[lo>0]=np.arange((lo>0).sum())+1
 u,v=np.where(D)
 near=counts[iy[None,:]+u[:,None]-2,ix[None,:]+v[:,None]-2]
 rows,cols=np.where(near>0)
 covers=coo_matrix((np.ones(len(cols)),(near[rows,cols]-1,cols)),shape=(counts.max(),len(iy))).tocsr()
 xgroups=coo_matrix((np.ones(len(ix)),(x[ix],np.arange(len(ix)))),shape=(932,len(ix))).tocsr()
 print('n cells',len(iy),counts.max(),'required min max weights',np.min(covers.sum(1)),np.max(covers.sum(1)))
 return covers,xgroups,x[ix],y[iy],lo,hi,ok
