import sys
"""Compare embedded RGB samples, without editing or rendering the source artwork."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import csv
import pymupdf
from PIL import Image
from io import BytesIO
root=Path(sys.argv[1])
d={'P'+str(n):next(root.glob('文献'+str(n)+'*.pdf')) for n in (1,2,3,4,5,6)}
d.update({'RISTI-E9':Path(sys.argv[2])/'issues-ristie9.pdf','Post2009':Path(sys.argv[2])/'post.pdf','Buragohain2015':Path(sys.argv[2])/'ijca.pdf'})
rows=[]
for doc,p in d.items():
 f=pymupdf.open(p)
 cache={}
 for n,page in enumerate(f,1):
  for k,info in enumerate(page.get_images(full=True),1):
   xref,w,h=info[0],info[2],info[3]
   if min(w,h)<150:continue
   if xref not in cache:
    pix=pymupdf.Pixmap(f,xref)
    if pix.colorspace is None:continue
    if pix.colorspace.n!=3:pix=pymupdf.Pixmap(pymupdf.csRGB,pix)
    if pix.alpha:pix=pymupdf.Pixmap(pix,0)
    cache[xref]=sha256(pix.samples).hexdigest()
   rows.append([doc,n,k,w,h,cache[xref]])
 print(doc,len(f),len(cache),flush=True)
with open('image_records.csv','w',encoding='utf8',newline='') as out:
 c=csv.writer(out); c.writerow('doc page image width height rgb_digest'.split()); c.writerows(rows)
for doc,n,k,w,h,key in rows:
 if not (doc=='P4' and n in (8,9,10) or doc=='P6' and n==11):continue
 match=[(dd,nn,kk) for dd,nn,kk,ww,hh,digest in rows if (ww,hh,digest)==(w,h,key) and (doc,n,k)!=(dd,nn,kk)]
 print(doc,n,k,w,h,match)
print('Total images', len(rows),'unique contents',len({tuple(x[3:]) for x in rows}))
