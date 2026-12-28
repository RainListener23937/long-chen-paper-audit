from templates import *
from scipy.optimize import least_squares

def weights(pos,center,scale):
 return np.maximum(np.minimum(pos+.5,center+scale/2)-np.maximum(pos-.5,center-scale/2),0)
def samples():
 o,w=all_templates()
 mask=(abs(o[:,-1]-7)<.03)
 o,w=o[mask],w[mask]
 xy0=np.array([x0s,y0s]).T[o[:,0].astype(int)]
 px=o[:,2:4]-xy0
 ij=np.round((px+o[:,4:6]-np.array([.303345925,4/15]))/[.733555118,11/15]).astype(int)
 return o,w,px,ij
def predict(px,ij,coeff):
 s,b=coeff[:2],coeff[2:]
 x,y=weights(px.T[:,:,None,None]+np.arange(-2,3)[None,None,:,None],(ij.T[:,:,None,None]+np.arange(-2,3)[None,None,None,:])*s[:,None,None,None]+b[:,None,None,None],s[:,None,None,None])
 m=(abs(np.arange(-2,3)[None,:])+abs(np.arange(-2,3)[:,None])<=2).astype(float)
 return 255*(y@m@x.transpose(0,2,1))
def fit():
 o,w,px,ij=samples()
 guess=np.array([.733555118,11/15,.303345925,4/15])
 train=~((o[:,0]==2)&(o[:,1]==0))
 def err(c):return (predict(px[train],ij[train],c)-w[train]).ravel()
 p=least_squares(err,guess,xtol=1e-13).x
 return p
