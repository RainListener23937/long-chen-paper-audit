"""从匹配表生成海报与报告共用的矢量坐标。用法 python plot_cm.py 第二对104点.csv 输出.tex"""
from pathlib import Path
import sys,csv
def make(rows):
    cx,mx,lag=[],[],[]
    for row in rows:
        x,h=map(int,row[:2])
        if not row[2]:
            assert x==622 and h==70
            continue
        u,v=map(int,row[2:4])
        cx.append((x,h-68))
        mx.append((u*833/860,v-672))
        lag.append((x,u-x))
    assert len(cx)==len(mx)==len(lag)==103
    out=['% 直接由第二对104点.csv生成。C 高度减去 68，M 高度减去 672。']
    for key,xy in [('Cpoints',cx),('Mpoints',mx),('GapPoints',lag)]:
        txt=','.join(f'{x:.4f}/{y}'for x,y in xy)
        out.append('\\def\\'+key+'{'+txt+'}')
    return '\n'.join(out)+'\n'
if __name__=='__main__':
    with Path(sys.argv[1]).open(encoding='utf-8-sig') as f:
        rows=list(csv.reader(f))[1:]
    Path(sys.argv[2]).write_text(make(rows),encoding='utf-8')
