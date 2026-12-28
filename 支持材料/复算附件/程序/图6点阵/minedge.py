"""检验 6(a) 红色与 6(d) 绿色的下边界在网格化与菱形点扩展后能否兼容同一个仿射变换。"""
from reverse import *
from scipy.sparse import kron


def read(i,j,ystart,yend,tol=2):
 x=np.arange(-3,935)
 y=np.arange(int((ystart-y0s[i])/s0[1])-4,int((yend-y0s[i])/s0[1])+6)
 X=np.arange(2,682); Y=np.arange(ystart,yend+1)-y0s[i]
 W,H=[weights(p[:,None],b+s*g[None,:],s) for p,g,b,s in zip([X,Y],[x,y],b0,s0)]
 a=images[i][(Y+y0s[i])[:,None],(X+x0s[i])[None,:],:]
 r,g,b=a.astype(float).transpose(2,0,1)
 white=(r+g+b-255)/2
 data=[r-white,b-white,g-white][j]

 A=kron(csr_matrix(H),W,format='csr')
 A.data[A.data<1e-10]=0
 A.eliminate_zeros()
 N=len(y)*len(x)
 minmask=np.zeros(N,np.uint8); maxmask=np.ones(N,np.uint8)
 groups=[]
 target=data.ravel()
 for k in np.unique(np.diff(A.indptr)):
  ix=np.where(np.diff(A.indptr)==k)[0]
  starts=A.indptr[ix,None]+np.arange(k)
  ids=A.indices[starts]; vals=A.data[starts]*255
  patterns=((np.arange(2**k)[:,None] >> np.arange(k)[None,:])&1).astype(np.uint8)
  possible=abs(vals@patterns.T-target[ix,None])<=tol
  if (~possible.any(1)).any():print('incompatible',k,np.sum(~possible.any(1)))
  groups.append((ids,patterns,possible))
 while True:
  before=(minmask!=maxmask).sum()
  for ids,patterns,possible in groups:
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
  if np.sum(minmask!=maxmask)==before:break
 lo=minmask.reshape(len(y),len(x))
 hi=maxmask.reshape(len(y),len(x))
 assert np.array_equal(lo[6:-6,8:-8],hi[6:-6,8:-8])
 edge=np.max(np.where(lo,y[:,None],-9999),axis=0)

 # 给中心的最大行号，由一枚菱形不能超出底端边缘的条件决定。
 E=np.stack([np.roll(edge,d)-2+abs(d)for d in range(-2,3)])
 cap=E.min(0)
 # 边缘上的每个底部墨点至少需要一个相距不超过 2 列的点中心达到相应的界。
 needed=np.stack([edge-2+abs(d)for d in range(-2,3)])
 opts=np.stack([np.roll(cap,d)for d in range(-2,3)])
 possible=opts>=needed
 assert possible.any(0)[12:-12].all()
 return x,edge,cap,needed,possible

def force(p):
 x,e,c,n,m=p
 u=np.where((m.sum(0)==1)&(x>=10)&(x<=921))[0]
 ix=u-m[:,u].argmax(0)+2
 return np.unique(ix)

if __name__=='__main__':
 for tol in [1.5,2.,3.,4.]:
  a=read(0,0,481,509,tol)
  d=read(3,2,366,385,tol)
  x,ea,ca,na,pa=a
  _,ed,cd,nd,pd=d
  f=force(a)
  g=force(d)
  i=np.flatnonzero(x==139)[0]
  j=np.flatnonzero(x==595)[0]
  assert i in f and j in g
  assert ca[i]>ca[j] and cd[i]<cd[j]
  print(tol,'A 139,595',-ca[i],-ca[j],'D 139,595',-cd[i],-cd[j])
  if tol==2.:
   write('下沿条件核验.csv','网格列 A下沿高度 A中心高度下界 A是否确定达到下界 D下沿高度 D中心高度下界 D是否确定达到下界',[(x[t],-ea[t],-ca[t],int(t in f),-ed[t],-cd[t],int(t in g))for t in np.flatnonzero((x>=10)&(x<=921))])
