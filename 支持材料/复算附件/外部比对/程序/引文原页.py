from pathlib import Path
import pymupdf as f
import sys
root=Path(sys.argv[1])
s=f.open(sys.argv[2]);i=f.open(next(root.glob('文献2*pdf')))
folder=Path(sys.argv[3])
folder.mkdir(exist_ok=True,parents=True)
for k,p,box in [('seed64',s[0],(485,489,886,568)),('seed68',s[4],(484,1017,884,1058)),('old12',i[1],(91,140.9,514,178.2)),('old19',i[8],(91,149.4,516,170.6))]:
 r=f.Rect(box)
 if k.startswith('seed'):r=f.Rect(*(x*p.rect.width/962 for x in box))
 p.get_pixmap(dpi=245,clip=r,colorspace=f.csGRAY,alpha=False).save(folder/(k+'.png'))
