"""对照文献 [4] 图 6 的四个原嵌图和表 1。使用 Python 3.12，见说明.md。"""
from pathlib import Path
import sys
import re
import hashlib

import numpy as np
from pypdf import PdfReader

from replay import (normal5, samples, panel6, LENGTHS, PROFILES, MU, BLOCK,
                    N, CODES, X, H, SIG, CUT)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'程序'/'时延同源'))
from grid import X0, Y0, SX, SY, BX, BY, area, decode

SHA256 = '997ea21629504da6f5bd0214822e02f389867051d9a223c8ca5452c8ca2d8b78'
COLS, UP = np.arange(-2,686), np.arange(538)
WX = area(COLS,BX,SX,X)
WY = area(-UP,BY,SY,-H)
# 去掉接触图例的像素。列相对于左轴，行从下轴往上。
VISIBLE = ~(((WX[:,(11<=X)&(X<=230)]>0).any(axis=1))[None,:] &
            ((WY[:,(592<=H)&(H<=723)]>0).any(axis=1))[:,None])
# 保留两侧最外点伸出边框的两个格。
SLOTS = (X[None,:]>=-2)&(X[None,:]<=933)&~(
    (X[None,:]>=11)&(X[None,:]<=230)&(H[:734,None]>=592)&(H[:734,None]<=723))


def document(path):
    if path.is_dir():
        if (path/'论文与专利').is_dir():
            path = path/'论文与专利'
        path, = path.glob('文献4_*.pdf')
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError('PDF 版本与复核用文件不同，请使用项目论文目录中的文献 4。')
    return PdfReader(path)


def project(pic):
    """按面积交叠把三个颜色通道从绘图格投影到论文的像素。"""
    assert np.allclose(WX.sum(1),1) and np.allclose(WY.sum(1),1)
    return np.stack([255 * ((WY @ ((pic & (1<<k)) > 0)) @ WX.T)
                     for k in range(3)],axis=2)


def recover(img,p):
    """逐通道从原图单独读格。生成的时延、散点、表列均值均不参与。"""
    u, v = np.arange(-3,687), np.arange(-542,6)
    src = img[Y0[p]+v[:,None],X0[p]+u,:]
    ref = np.zeros((734,len(X)),np.uint8)
    for ch in range(3):
        lo,hi,y = decode(src[:,:,ch],v+554,u,X,1)
        take = (y>=0)&(y<=733)
        assert np.array_equal(lo[take][SLOTS],hi[take][SLOTS]), '反投影有歧义'
        ref += lo[take].astype(np.uint8) << ch
    return ref


def verify(path, detailed):
    # 第一步只从固定参数生成数据和全部四幅散点图。
    z = normal5(27*N)
    runs = [samples(z,i) for i in range(20)]
    panels = [panel6(p,[t for t,_ in runs[5*p:5*p+5]]) for p in range(4)]
    # 第二步才打开 PDF。均值一律按表中精度核查。
    pdf = document(path)
    cells = re.findall(r'(?<![\d.])(\d+\.\d{3})\s*ms\b',pdf.pages[8].extract_text())
    assert len(cells) >= 20
    values = np.array(cells[:20]).reshape((5,4)).T.flatten()
    means = [f'{t.mean():.3f}' for t,ix in runs]
    print('与表 1 相同的变换中心和重建均值数',sum(f'{m:.3f}'==s for m,s in zip(MU,values)),sum(values==means))
    print('面板 配置 块号 中心 尺度 截点 读到的源序号 组均值 表1')
    for i,(t,ix) in enumerate(runs):
        print('abcd'[i//5],PROFILES[i%5],BLOCK[i],MU[i],SIG[i],CUT[i],
              ix[-1]+1,f'{t.mean():.9f}',values[i])
    for i,j in [(0,17),(5,18),(10,19)]:
        common = np.intersect1d(runs[i][1],runs[j][1],assume_unique=True)
        print(LENGTHS[i//5],PROFILES[j%5],'相同源序号',common.size,'两边各自独有',N-common.size)
    print('全部源序号去重后',np.unique(np.concatenate([ix for t,ix in runs])).size)
    ncolor = 0
    for p,pic in enumerate(panels):
        img = np.asarray(pdf.pages[7].images[p].image.convert('RGB'),float)
        raw = img[Y0[p]-UP[:,None],X0[p]+COLS,:]
        diff = np.abs(project(pic)-raw)[VISIBLE]
        print('abcd'[p],'原图像素',len(diff),'三个通道差的最大值',f'{diff.max():.9f}',
              '任一通道差达到 1 的像素',int((diff.max(axis=1)>=1).sum()))
        assert diff.max()<1
        if detailed:
            ref = recover(img,p)
            counts = [int(np.count_nonzero(ref[SLOTS]==c)) for c in CODES]
            ncolor += sum(counts)
            mismatch = (ref[SLOTS]!=pic[:734][SLOTS])
            print('五色可见格',counts,'合计',sum(counts),'全部网格差异',int(mismatch.sum()),flush=True)
            assert not np.any(mismatch)
    print('总对照像素',4*int(VISIBLE.sum()))
    if detailed:
        print('含空白和刻度的核对格',4*int(SLOTS.sum()),'有色笔画格',ncolor)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('path',type=Path,help='项目根目录、论文目录或文献 4 的 PDF')
    ap.add_argument('--cells',action='store_true',help='另做逐色逆投影，所需时间较长')
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError('请启用断言并去掉 -O 选项。')
    verify(args.path,args.cells)
