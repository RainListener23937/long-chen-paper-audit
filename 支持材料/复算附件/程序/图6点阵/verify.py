"""从文献 [4] 图 6(c) 构造两种不同均值、相同红色覆盖图的计数例。全程不读取图 7。
用法  python verify.py [论文包目录或文献4 PDF] [输出目录]
本程序刻意构造相容性反例，只保留各网格位置的重叠次数，不代表实测样本。
"""
from concentration import *
def calibration():
 o,w,px,ij=samples()
 E=abs(predict(px,ij,params)-w).max((1,2))
 write('孤立标记.csv','图 组别 图中列 图中行 色差面积_像素 模型横坐标 模型纵坐标 最大绝对色差',
       [('abcd'[int(a[0])],names[int(a[1])],int(a[2]),int(a[3]),a[-1],*b,e)for a,b,e in zip(o,ij,E)])
 print('grid',params,'markers',len(w),'max <1',sum(E<1),'max',E.max(),'test',E[(o[:,0]==2)&(o[:,1]==0)])
def assign(p,picked,target):
 # 将各列剩余计数补在已经完全涂满的菱形上，调整整数格号之和到给定目标，维持每列次数。
 A,X,x,y,c,n,peak=p
 high=peak
 low=np.array([y[x==j].max()for j in range(932)])
 rem=(n-X@picked).astype(int)
 minsum=picked@y+rem@high
 maxsum=picked@y+rem@low
 need=target-minsum
 assert 0<need<maxsum-minsum
 z=picked.copy()
 # 先均匀分配各列应补的高度差，尾差按各列可用网格补齐。
 free=maxsum-minsum
 for j in np.argsort(low-high,kind='stable')[::-1]:
  idx=np.flatnonzero(x==j)
  cost=c[idx]
  for _ in range(rem[j]):
   avg=need*cost[-1]/max(free,1)
   choices=np.where(cost<=need)[0]
   k=choices[np.argmin(abs(cost[choices]-avg))]
   z[idx[k]]+=1
   need-=cost[k]
   free-=cost[-1]
 if need:
  for j in range(932):
   idx=np.flatnonzero(x==j)
   freeidx=idx[z[idx]>picked[idx]]
   for k in freeidx:
    opts=idx[(y[idx]-y[k]>0)&(y[idx]-y[k]<=need)]
    if len(opts):
     z[k]-=1
     z[opts[-1]]+=1
     need-=y[opts[-1]]-y[k]
    if need==0:break
   if need==0:break
 assert need==0 and z@y==target and z.sum()==12000 and (X@z==n).all() and (A@z>=1).all()
 return z
def validate(p,lo,z):
 # 与求解过程分开，按中心直接重绘二值格，压缩之后逐像素与原图中红色分量比对。
 A,X,x,y,c,n,peak=p
 xx,yy,u,v,W,H=basis()
 img=np.zeros((len(yy),len(xx)),bool)
 for dx,dy in zip(*np.where(D)):
  img[y[z>0]+dy-2-yy[0],x[z>0]+dx-2-xx[0]]=True
 img[:,(xx==0)|(xx==931)]=False
 assert np.array_equal(img,lo)
 rr=255*(H@img@W.T)
 a=images[2][(v+y0s[2])[:,None],(u+x0s[2])[None,:],:]
 r=contrast(a,0)
 # 直接比较整个原生图的红色带，不截掉边缘。列 52 至 739，行 482 至 541 均含在内。
 assert not contrast(images[2][482:542,:52],0).any()
 assert not contrast(images[2][482:542,740:],0).any()
 e=abs(rr-r)
 print('red mask',img.sum(),'pixels',r.size,'nonzero',np.sum(r>0),'max',e.max(),'mae',e.mean(),'<=1',np.sum(e<=1))
 assert e.max()<1.5
 return rr
def certificate(A,x,y,n,lo):
 redrows=np.where(lo)[0]-100
 rows=[]
 for k,mu in [(1,12),(2,12),(3,21),(4,55),(13,8)]:
  _,dual=update(A,x,y,n,redrows,k,mu,steps=300)
  # 用非负整数字段复核下界，以下算术不依赖优化能否收敛。
  unit=1000
  d=np.rint(dual*unit).astype(np.int64)
  assert np.min(d)>=0
  costs=unit*y-A.astype(np.int64).T@d
  L=d.sum()
  for j,nj in enumerate(n):
   opt=costs[x==j]
   pool=np.r_[np.repeat(opt,k),np.full(nj,opt.min()+mu*unit)]
   L+=np.sort(pool)[:nj].sum()
  # 以 1.6835 ms 作为约至小数点后三位的保守下沿。容许每条记录偏高一格。
  # (1.6835 - 1) * 12000 * 733/9 = 668007 + 1/3。
  def minrepeat(total):
   z=3*L+unit*total
   return max(0,-(-z//(3*mu*unit)))
  more=minrepeat(3*668496)
  relaxed=minrepeat(3*668496-1466-36000)
  print('bound',k,mu,L,1-L*9/733/12000/unit,more,relaxed)
  rows.append([k,mu,L,1-L*9/733/12000/unit,more,relaxed])
 write('条件约束.csv','每格免费次数 额外次数成本 下界_千分之一格 若不超次数的均值上限_ms 达到1.684至少额外次数 允许一格误差及表值舍入至少额外次数',rows)
def main():
 calibration()
 A,X,x,y,lo,hi,ok=problem(2)
 for tol in [1,3]:
  m,_,centers,xx,yy=decode(tol,False)
  print('tol',tol,'mask difference',np.sum(lo!=m),'candidates difference',np.sum(ok!=centers))
  assert np.array_equal(m,lo) and np.array_equal(ok,centers)
 p=setup()
 z=witnesses(p,verbose=True)
 rep=[]
 for target in [-492576,-668496]:
  w=assign(p,z,target)
  print('test',target,'mean',1-w@y*9/733/12000,'distinct occupied centers',sum(w>0),'max count',w.max())
  r=validate(p,lo,w)
  if rep:assert np.array_equal(rep[0][1],r)
  rep.append((w,r))
 s,t=rep[0][0],rep[1][0]
 ids=np.where(s+t>0)[0]
 ids=ids[np.lexsort((y[ids],x[ids]))]
 write('构造反例_非实测.csv','网格列 离下轴高度_格 例甲1.504的次数 例乙1.684的次数', [(x[j],-y[j],s[j],t[j])for j in ids])
 certificate(A,x,y,p[5],lo)
if __name__=='__main__':main()
