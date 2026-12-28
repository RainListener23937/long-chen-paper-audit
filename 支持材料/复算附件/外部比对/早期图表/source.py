"""仅从原版 PDF 嵌图取像素，坐标均从左上角的 0 开始。"""
from pathlib import Path
import numpy as np, pymupdf as fitz
import sys, csv
from PIL import Image
from io import BytesIO
if len(sys.argv)!=4:
    raise SystemExit('请指定早期原刊目录、文献3的文件路径和输出目录。')
base,p3,target=map(Path,sys.argv[1:])
target.mkdir(parents=True,exist_ok=True)
s=fitz.open(base/'sun2007.pdf')
z=fitz.open(p3)
def fetch(pdf,p,idx,typ):
 return np.asarray(Image.open(BytesIO(pdf.extract_image(pdf[p].get_image_info(xrefs=True)[idx]['xref'])['image'])).convert(typ))
sun={k:fetch(s,2 if k==1 else 3,0,'L') for k in (1,2,3,4)}
ent={k:np.vstack([fetch(z,p,i,'RGB')for i in idx])for k,p,idx in [(1,14,range(5)),(2,14,range(5,11)),(3,15,range(5))]}
assert all(a.shape==(2338,1653) for a in sun.values())
def save(fn,header,rows):
 with (target/fn).open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.writer(f)
  w.writerow(header.split())
  for row in rows:
   assert len(header.split())==len(row)
   w.writerow([round(float(j),7) if isinstance(j,(float,np.floating))else j for j in row])
if __name__=='__main__':
 for k in (1,2,3,4):
  print(k,sun[k].shape,sun[k].min(),sun[k].max(),len(np.unique(sun[k])))
  if k in ent:print(k,ent[k].shape)
