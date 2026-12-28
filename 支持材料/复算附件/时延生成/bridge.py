"""两篇论文各自能看见哪些波动。检查改动 72 个数的后果，另可生成报告中的蓝线。
在项目根目录运行 python3 -B 支持材料/复算附件/时延生成/bridge.py . [--tex 新路径]
"""
from pathlib import Path
import argparse
import numpy as np
from pypdf import PdfReader

from check6 import document, recover, SLOTS
from replay import normal5, samples, panel6
from density7 import canvas, line, knots, decode, raw_images
import grid


def save_chart(path, h):
    """左图用期刊原图，右图用五位有效数字的时延画折线，保存矢量坐标。"""
    u = 81+819*np.arange(1,73)/288
    v = 14.2+1844*(1-h)
    # 图像左上像素中心为 (0,0)。按 [82,287) × [282,336) 的裁片对齐。
    xy = np.stack((u-81.5, 335.5-v), axis=1)
    coords = [' '.join(f'({x:.5f},{y:.5f})' for x, y in row) for row in np.split(xy,12)]
    tex = r"""% 用时延生成/bridge.py 生成。两幅共用第 82 至 286 列、第 282 至 335 行。
\newcommand{\nightoriginal}{%
\includegraphics[viewport=82bp 381bp 287bp 435bp,clip,width=\linewidth]{figs/risti5.png}}
\newcommand{\nightmodel}{%
\resizebox{\linewidth}{!}{%
\begin{tikzpicture}[x=.04cm,y=.04cm]
\path[use as bounding box] (0,0) rectangle (205,54);
\clip (0,0) rectangle (205,54);
\draw[blue!82!black,line width=.8pt,line join=round]
 plot[mark=x,mark size=3.7pt,mark options={line width=.86pt}] coordinates {
""" + '\n'.join(coords) + r"""
};
\end{tikzpicture}}}
\newcommand{\nightcompare}{%
\noindent\begin{minipage}[c]{.485\linewidth}
\centering{\small\bfseries 校园网蓝线原图}\par\vspace{3pt}
\nightoriginal
\end{minipage}\hfill
\begin{minipage}[c]{.485\linewidth}
\centering{\small\bfseries 从时延重建值换算}\par\vspace{3pt}
\nightmodel
\end{minipage}\par}
"""
    with path.open('x', encoding='utf-8') as out:
        out.write(tex)


def main(root, tex):
    z = normal5(27*12000)
    groups = [samples(z, i)[0] for i in range(5)]
    t = groups[1]
    j = np.arange(2149,2450)
    j = j[(t[j]>1.183) & (t[j]<1.247)]
    assert len(j)==72 and j[49]==2346
    new = t[2450:]
    new = new[(new>1.183) & (new<1.247)][:72]
    if tex:
        save_chart(tex, .84+(t[j]-1.215)/3.2)

    doc = document(root)
    pdf, = (root/'论文与专利').glob('文献4_*.pdf')
    scatter = recover(np.asarray(doc.pages[7].images[0].image.convert('RGB'),float),0)
    density = decode(0,next(raw_images(pdf,grid)),grid,1)
    article, = (root/'论文与专利').glob('文献6_*.pdf')
    depth = 255-np.asarray(PdfReader(article).pages[10].images[0].image.convert('RGB'))[:,:,1]
    x = 81+819*np.arange(1,73)/288
    print('操作，图 6(a) 异格，图 7(a) 异格，[6] 只查蓝线中心命中数')
    cases = [('原序',t[j]), ('循环左移',np.roll(t[j],-1)), ('逆序',t[j][::-1]),
             ('全改为中心',1.215), ('改用后续72项',new)]
    for key, values in cases:
        v = t.copy()
        v[j] = values
        gs = [groups[0],v,*groups[2:]]
        diff6 = (panel6(0,gs)[:734] != scatter) & SLOTS
        diff7 = canvas(0,[line(knots(a,0)[0])[0] for a in gs])[0] != density
        # 单独查看 pypdf 的 RGB 解码。两种解码、叉臂和线段的完整核对见 night72.py。
        y = 14.2+1844*(1-(.84+(v[j]-1.215)/3.2))
        count = sum(int(depth[int(np.ceil(q-1)):int(np.floor(q+1))+1,
                              int(np.ceil(p-1)):int(np.floor(p+1))+1].max()>=100)
                    for p,q in zip(x,y))
        print(key,int(diff6.sum()),int(diff7.sum()),count)
        if key == '原序':
            assert not diff6.any() and not diff7.any() and count==72
        if key == '全改为中心':
            assert diff6.sum()==1 and diff6[128,186+5] and diff7.sum()==117
        if key == '逆序':
            assert diff6.sum()==1 and not diff7.any() and count==18


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--tex',type=Path)
    args = parser.parse_args()
    main(args.root,args.tex)
