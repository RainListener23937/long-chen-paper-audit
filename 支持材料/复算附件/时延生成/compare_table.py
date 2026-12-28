"""在图 6 中段推算和两端核验完成后，读取文献 [4] 的表 1 作比较。"""
from argparse import ArgumentParser
from pathlib import Path
import csv
import re
import find_starts as fs
import numpy as np
from pypdf import PdfReader


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def table_values(paper):
    if (paper/'论文与专利').is_dir():
        paper = paper/'论文与专利'
    if paper.is_dir():
        paper = next(paper.glob('文献4_*.pdf'))
    text = PdfReader(paper).pages[8].extract_text()
    block = text.split('Table 1. Experiment results.',1)[1].split('From this table',1)[0]
    values = re.findall(r'(\d+\.\d{3})\s*ms\b',block)
    assert len(values)==20
    return [values[4*i+j] for j in range(4) for i in range(5)]


def compare(paper,out):
    # 先读出图 6 单独推算的 20 个数及两端通过的 20 套方案，再打开表 1。
    estimates = rows(out/'图面推算.csv')
    eligible = [r for r in rows(out/'两端复验.csv') if r['两段漏点']=='0']
    predicted = [r[p] for p in 'abcd' for r in estimates]
    assert [r['通道'] for r in eligible]==fs.LABELS
    assert [f"{float(r['中心']):.3f}" for r in eligible]==predicted
    actual = table_values(paper)
    fields = [[fs.LABELS[i],a,b,int(a==b)] for i,(a,b) in enumerate(zip(predicted,actual))]
    fs.save(out,'表1核对.csv','通道 图面位置参数 表列平均时延 三位小数相同',fields)
    print('图面推算与表列值相同',sum(r[-1] for r in fields),'/',len(fields))
    # 仅对不同处代回表值。尺度和截点仍固定，先查原起点，再遍查所有窗口。
    wrong = []
    z = fs.read_stream()
    train = fs.read_centers(paper,fs.TRAIN)
    for i,(label,m,b,match) in enumerate(fields):
        if match:
            continue
        r = eligible[i]
        k,s,c = int(r['跳过块数']),float(r['尺度']),float(r['截点'])
        y,idx = fs.raw(i,z,float(b),s,c)
        alt = fs.counts_at_all(y,train[i])
        trial = [label,b,m,s,c,len(train[i]),alt[np.searchsorted(idx,k*fs.N)],alt.max()]
        wrong.append(trial)
        print('改回表值',*trial)
    fs.save(out,'按原表值.csv','通道 表值 所得中心 尺度 截点 中段中心 直接代回命中 允许全部连续起点最高',wrong)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('paper',type=Path,help='论文目录或文献 4 的 PDF')
    parser.add_argument('out',type=Path,help='find_starts.py 完整复算的输出目录')
    parser.add_argument('--grid',type=Path,help='可选，原附件 grid.py 所在目录')
    args = parser.parse_args()
    fs.support_path(args.paper,args.grid)
    compare(args.paper,args.out)
