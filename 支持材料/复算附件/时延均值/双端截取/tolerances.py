"""用 1.5、2、4 三级灰度容差重读原图，比较强制中心和全部后续几何输入。"""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(ROOT/'支持材料'/'复算附件'/'时延范围'))
from majority import make_input
from grid import images,decode
import verify_be,verify_cm

def main(path):
    raw=images(path)
    for tag in ('BE','CM'):
        reader=verify_be if tag=='BE' else verify_cm
        orig=reader.decode
        cache=[]
        try:
            for t in (2.,1.5,4.):
                decoded=[]
                def with_tolerance(*args):
                    lo,hi,h=decode(*args,tol=t)
                    decoded.append((lo[10:-10].copy(),h[10:-10].copy()))
                    return lo,hi,h
                reader.decode=with_tolerance
                stream=make_input(tag,path,raw)
                if not cache:
                    cache=decoded
                    ref=stream
                assert len(cache)==len(decoded)==6
                assert all(np.array_equal(x,y) for a,b in zip(cache,decoded) for x,y in zip(a,b))
                assert stream==ref
                print(tag,t,'六个位图通道、可选中心和必有中心均一致')
        finally:
            reader.decode=orig
if __name__=='__main__':main(ROOT/'论文与专利')
