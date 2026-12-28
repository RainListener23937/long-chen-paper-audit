"""图 6 的时序对照。对纵向各行沿横轴去均值，检查两幅点带的水平纹理能否按相同横坐标对应。"""
from templates import *
from itertools import combinations
def obtain(left=185,right=675,threshold=.04):
 ranges=[
 [(392,510),(363,488),(361,485),(160,324),(20,231)],
 [(448,544),(382,496),(380,479),(146,307),(16,182)],
 [(481,546),(415,491),(394,476),(178,298),(21,154)],
 [(431,496),(364,407),(326,391),(166,267),(34,121)]]
 for i,a in enumerate(images):
  for j,(a0,a1) in enumerate(ranges[i]):
   # 原图下半区用白、红、绿、蓝分量反演同一像素内该色的面积，假设没有灰色文字或轴线。
   # 上半区假设使用白、青、品红。横向去掉图例覆盖区及左右轴框。
   r,g,b=a[a0:a1,x0s[i]+left:x0s[i]+right].transpose(2,0,1).astype(float)
   w=(r+g+b-255)/2
   ink=[r-w,b-w,g-w,255-r,255-g][j].clip(0,255)/255
   if j<3:ink[w<-.01]=0
   # 舍弃同色标记完全覆盖、全空或只有个别点的行，以免极少数点支配评分。
   avg=ink.mean(1)
   ok=(avg>threshold)&(avg<1-threshold)
   z=ink[ok]; y=np.flatnonzero(ok)+a0
   e=np.where(ink>.5,np.arange(len(ink))[:,None],np.nan)
   z=(z-z.mean(1,keepdims=True))/z.std(1,keepdims=True)
   yield 'abcd'[i]+'_'+names[j],z,y,np.stack([np.nanmin(e,axis=0),np.nanmax(e,axis=0)])
def calc():
 series=list(obtain())
 n=series[0][1].shape[1]
 peaks=[]
 # 计算各对数据在相同横坐标下的行间相关矩阵，并按能量归一化汇总，附上全部循环错位的最大值。
 Fs=[]
 for name,z,ys,edges in series:
  print(name,z.shape)
  # 行内标准化后，比较彩色碎点随消息编号出现或消失的模式。每行平移前后对齐。
  K=z.T@z/len(z)
  a=np.arange(n)
  offsets=np.stack([K[a,(a+i)%n] for i in range(n)])
  F=np.fft.rfft(offsets,axis=1)
  Fs.append(F)
 for i,j in combinations(range(20),2):
  sa,A,ya,ea=series[i]
  sb,B,yb,eb=series[j]
  pair=A@B.T/n
  r,c=np.unravel_index(np.abs(pair).argmax(),pair.shape)
  score=np.fft.irfft((Fs[i]*np.conj(Fs[j])).sum(0),n=n)/(n*n)
  assert np.isclose(score[0],np.mean(pair**2))
  scores=np.sqrt(np.clip(score,0,None))
  ref=scores[6:-5]
  top=np.corrcoef(ea[0],eb[0])[0,1]
  bot=np.corrcoef(ea[1],eb[1])[0,1]
  peaks.append([sa,sb,scores[0],np.median(ref),np.max(ref),scores[0]/np.median(ref),scores[0]/np.max(ref),np.argmax(scores),pair[r,c],ya[r],yb[c],top,bot])
 peaks.sort(key=lambda row:-row[5])
 write('pairs190.csv','序列一 序列二 同列均方根 错位中位数 错位最大 同列比中位数 同列比最大 最大所在移位 最高绝对相关行的系数 行一 行二 上沿相关 下沿相关',peaks)
 return peaks
def test():
 rows=[]
 for start,end,th in [(185,675,.04),(185,675,.02),(185,675,.08),(185,430,.04),(430,675,.04)]:
  table=list(obtain(start,end,th))
  for i,j in [(0,17),(0,16),(1,19)]:
   name,Z,ya,a=table[i]
   label,T,yb,b=table[j]
   for restrict in ([False,True] if j==16 else [False]):
    keep=(yb>=381) if restrict else np.ones(len(yb),bool)
    if not keep.any():continue
    Y=T[keep]
    n=end-start
    pair=Z@Y.T/n
    ref=[]
    for h in range(6,n-5):
     q=Z@np.roll(Y,h,axis=1).T/n
     ref.append(np.sqrt(np.mean(q*q)))
    score=np.sqrt(np.mean(pair*pair))
    rows.append([name,label,start,end-1,th,int(restrict),score,np.median(ref),max(ref),score/max(ref),pair.min(),pair.max()])
 write('pairs_check.csv','序列一 序列二 起列 末列 最低平均色强 剔除蓝绿交界 同列均方根 错位中位数 错位最大 同列比最大 最低相关 最高相关',rows)
if __name__=='__main__':
 peaks=calc()
 print('zero shift exceeds all offsets',sum(q[6]>1 for q in peaks))
 test()
