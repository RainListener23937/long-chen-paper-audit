import pymupdf as f
import sys
from pathlib import Path
from hashlib import sha256
root=Path(sys.argv[1])
papers={n:next(root.glob('文献'+str(n)+'*.pdf')) for n in (2,3,4,5,6)}
for di,fn,k in [(6,'issues-ristie9.pdf',308),(5,'ijccc5.pdf',0),(3,'mdpi3.pdf',0),(4,'mdpi4.pdf',0)]:
 v=Path(sys.argv[2])/fn
 if not v.exists() or v.read_bytes()[:4]!=b'%PDF': continue
 print('local',papers[di].name,'external',fn,'hash match',v.read_bytes()==papers[di].read_bytes())
 a,b=f.open(papers[di]),f.open(v)
 print('page count',len(a),len(b))
 for i,x in enumerate(a):
  y=b[k+i]; cmp=[z.get_pixmap(dpi=144).digest for z in [x,y]]
  print(i+1,k+i+1,cmp[0]==cmp[1],x.get_text()==y.get_text(),cmp[0].hex())
