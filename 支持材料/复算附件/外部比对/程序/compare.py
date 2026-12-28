import sys
from pathlib import Path
from pypdf import PdfReader
from hashlib import sha256
import re
d=Path(sys.argv[1])
v=Path(sys.argv[2])
def hashfile(p):return sha256(p.read_bytes()).hexdigest()
def page_data(p):
 text=re.sub(r'\s+','',p.extract_text())
 return (len(text),sha256(text.encode()).hexdigest(),[(im.image.size,sha256(im.image.convert('RGB').tobytes()).hexdigest()) for im in p.images])
for n,ext,start in [('4','mdpi4.pdf',0),('6','issues-ristie9.pdf',308)]:
 p=next(d.glob('文献'+n+'*.pdf')); q=v/ext
 print(n,'same_file',hashfile(p)==hashfile(q),hashfile(p),hashfile(q))
 a=PdfReader(p);b=PdfReader(q)
 for i,page in enumerate(a.pages):
  x=page_data(page);y=page_data(b.pages[start+i])
  print(n,i+1,start+i+1,x==y,x,'' if x==y else y)
