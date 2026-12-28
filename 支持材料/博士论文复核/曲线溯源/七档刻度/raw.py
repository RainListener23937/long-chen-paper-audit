from pathlib import Path
from io import BytesIO
import numpy as np
import pypdf, sys, os, hashlib
from PIL import Image
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
PDF=next((P/'论文与专利').glob('文献1_*.pdf'))
assert hashlib.sha256(PDF.read_bytes()).hexdigest()=='047427af3179b48af66e1686d1562173a94dbd3fd1efb8bb0295299d268beeb9'
A=P/'支持材料/复算附件/复算值'
D=P/'支持材料/博士论文复核/复核'
sys.path.insert(0,str(D))
from first64 import axes
def raw(page=89):
    pg=pypdf.PdfReader(PDF).pages[page-1]
    obj=next(iter(pg['/Resources']['/XObject'].get_object().values())).get_object()
    im=Image.open(BytesIO(obj.get_data())).convert('RGB')
    assert im.size==(1440,2036)
    rgb=np.asarray(im,dtype=np.int32)
    r,g,b=rgb.transpose(2,0,1)
    gray,d,c=255-rgb.mean(axis=2),(255000-299*r-587*g-114*b)/1000,r-b
    cal=axes(gray,page=page)
    return im,rgb,d,c,cal
