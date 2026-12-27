"""从 PDF 第 90 页原生亮度取三个互不重叠的窗口。复核时允许指定其中一份 PDF 或论文文件夹。"""
from pathlib import Path
from io import BytesIO
import sys
import numpy as np
from pypdf import PdfReader
from PIL import Image

def image(path):
    if path.is_dir():path,=path.glob('文献1_*.pdf')
    obj,=PdfReader(path).pages[89]['/Resources']['/XObject'].get_object().values()
    im=Image.open(BytesIO(obj.get_object().get_data()))
    assert im.size==(1440,2036)and im.format=='JPEG'
    assert im.layer[0][1:3]==(2,2)
    return im

def source(path):
    im=image(path)
    im.draft('YCbCr',im.size)
    assert im.mode=='YCbCr'
    return 255-np.asarray(im)[:,:,0]

def run(pdf,out):
    out.mkdir(parents=True,exist_ok=True)
    y=source(pdf)
    windows={'left':(608,992,464,832),'ticks':(640,688,896,1008),'right':(704,864,896,1008)}
    used=set()
    for name,(a,b,c,d)in windows.items():
        assert all(t%16==0 for t in [a,b,c,d])
        blocks={(r//8,x//8)for r in range(a,b,8)for x in range(c,d,8)}
        assert not used&blocks
        used.update(blocks)
        crop=y[a:b,c:d].copy()
        np.save(out/(name+'.npy'),crop,allow_pickle=False)
        print(name, '行',a,b-1,'列',c,d-1,'原生亮度块数',len(blocks))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
