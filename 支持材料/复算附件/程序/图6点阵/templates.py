"""文献 [4] 原图的载入、颜色分离和孤立标记估计。文件路径与输出目录由命令行参数指定。"""
from pathlib import Path
import sys, csv
import numpy as np
from pypdf import PdfReader
source=Path(sys.argv[1]) if len(sys.argv)>1 else Path('核心论文包')
out=Path(sys.argv[2]) if len(sys.argv)>2 else Path.cwd()
out.mkdir(parents=True,exist_ok=True)
pdf=PdfReader(next(source.glob('文献4_*.pdf')) if source.is_dir() else source)
images=[np.array(im.image.convert('RGB'),np.int16) for im in pdf.pages[7].images]
x0s=[55,57,54,49]
y0s=[554,548,552,554]
low=np.array([.5,1,1,0])
high=np.array([4.5,6,10,14])
colors=np.array([[1,0,0],[0,0,1],[0,1,0],[0,1,1],[1,0,1]],bool)
names=['none','Whirlpool','SHA1','basic128','basic256']
def contrast(arr,k):
 c=colors[k]
 return (arr[:,:,c].min(2)-arr[:,:,~c].max(2)).clip(min=0)
def write(name,heads,rows):
 with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f)
  w.writerow(heads.split())
  for row in rows:
   assert len(row)==len(heads.split())
   w.writerow([round(float(v),8) if isinstance(v,(float,np.floating)) else v for v in row])
def isolate(arr,k,x0):
 # 中心附近按局部色差取质心，剔除与其他标记接触的邻域
 M=contrast(arr,k)
 yy,xx=np.where(M==255)
 keep=(xx>x0+6)&(xx<x0+676)&(yy>12)&(yy<554)&((xx>x0+183)|(yy>124))
 yy,xx=yy[keep],xx[keep]
 d=np.arange(-4,5)
 yy0,xx0=np.meshgrid(d,d,indexing='ij')
 w=M[yy[:,None,None]+yy0,xx[:,None,None]+xx0]
 live=(w[:,[0,1,7,8],:].sum((1,2))==0)&(w[:,:,[0,1,7,8]].sum((1,2))==0)
 w,yy,xx=w[live,2:7,2:7],yy[live],xx[live]
 n=w.sum((1,2))
 cy=(w*yy0[2:7,2:7]).sum((1,2))/n
 cx=(w*xx0[2:7,2:7]).sum((1,2))/n
 keep=(abs(cx)<=.5)&(abs(cy)<=.5)
 return np.array([xx[keep],yy[keep],cx[keep],cy[keep],n[keep]/255]).T,w[keep]
def all_templates():
 obs=[]; ws=[]
 for i,a in enumerate(images):
  for j in range(5):
   o,w=isolate(a,j,x0s[i])
   if len(w):
    obs.append(np.column_stack((np.full(len(w),i),np.full(len(w),j),o)))
    ws.append(w)
 return np.vstack(obs),np.concatenate(ws)
