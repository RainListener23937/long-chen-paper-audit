"""复算频率表和同批调度构造。
python3 recompute.py 论文目录 输出目录
需可用的 C++17 编译器，另需 pypdf、Pillow 和 numpy 供 counterexample.py 核对原图。
每次只运行一个单线程进程。模拟和逆推构造保持分开。
"""
from pathlib import Path
import csv
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
GROUPS=['1','1_25','2','3','4','5','6','6_25']


def combine(source,out):
    out.mkdir(exist_ok=True,parents=True)
    four=[]
    seven=[]
    means=[['scenario','round','row','mean100','mean130','mean160','mean190']]
    for key in GROUPS:
        def read(name):
            with (source/name).open(newline='',encoding='utf-8') as f:
                return list(csv.reader(f))
        main=read('case'+key+'.csv')
        extra=read('seven'+key+'.csv')
        mean=read('case'+key+'.csv.means')
        assert len(main)==13 and len(extra)==9 and len(mean)==3
        assert main[0][6:]==['1pqr','12pq','1223','pair','triple','AP','bothPair','bothTriple','bothAP','all_F_above_L']
        assert extra[0][6:]==['pair','triple','AP','seven','sevenAP','gapPair','gapTriple','gapAP','gapSeven','gapSevenAP']
        for row in main[1:]:
            assert all(0<=int(x)<=int(row[3]) for x in row[6:-1])
            for a,b in [(6,7),(7,8),(9,10),(10,11),(12,13),(13,14),(8,12)]:
                assert int(row[a])>=int(row[b])
        for row in extra[1:]:
            assert all(0<=int(x)<=int(row[3]) for x in row[6:])
            for i in (6,11):
                for a,b in [(0,1),(1,2),(1,3),(2,4),(3,4)]:
                    assert int(row[i+a])>=int(row[i+b])
            if row[2]=='direct' and row[4]=='60':
                reference,=[x for x in main[1:] if x[2]=='direct' and x[5]==row[5]]
                assert row[6:9]==reference[9:12] and row[11:14]==reference[12:15]
        four+=main[1:] if four else main
        seven+=extra[1:] if seven else extra
        means+=mean
    for name,content in [('四档模拟.csv',four),('七档模拟.csv',seven),('各场景末四档均值.csv',means)]:
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            csv.writer(f).writerows(content)


def simulate(out):
    compiler=os.environ.get('CXX','c++')
    with TemporaryDirectory() as td:
        work=Path(td)
        for name in ('queue','seven'):
            exe=work/name
            subprocess.run([compiler,'-std=c++17','-O3','-ffp-contract=off',str(HERE/(name+'.cpp')),'-o',str(exe)],check=True,cwd=work)
            for t in range(1,7):
                subprocess.run([str(exe),str(t),'25000' if t==6 else '100000'],check=True,cwd=work)
        combine(work,out)


if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('python3 recompute.py 论文目录 输出目录')
    out=Path(sys.argv[2]).resolve()
    subprocess.run([sys.executable,'-B',str(HERE/'counterexample.py'),str(Path(sys.argv[1]).resolve()),str(out/'构造核对')],check=True)
    simulate(out)
