"""重算固定总分的分组对照。临时程序与中间表保存在系统临时目录。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import filecmp
import platform
import subprocess as sp
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
sys.path.append(str(BASE/'曲线溯源'/'满意度'))
sys.path.append(str(BASE/"复核"))
from compare64 import inputs
from learn import run as learn, N
from tables import stats

def run(out):
    out.mkdir(exist_ok=True,parents=True)
    n,P=inputs(BASE/'复核'/'读数')
    assert list(n)==list(N)
    assert P.shape==(3,8)
    print('Python',platform.python_version(),'NumPy',np.__version__,flush=True)
    data=''.join(' '.join(map(str,row))+'\n' for row in P).encode()
    learn(P.tolist(),out)
    with TemporaryDirectory()as td:
        tmp=Path(td)
        for src,target in [('unlock','unlock.csv'),('independent','independent.csv'),
                           ('halves','halves.csv'),('shapes','denoms')]:
            exe=tmp/src
            sp.run(['c++','-std=c++17','-O3',str(HERE/(src+'.cpp')),'-o',str(exe)],check=True)
            with (tmp/target).open('wb') as f:sp.run([str(exe)],input=data,stdout=f,check=True)
        if not filecmp.cmp(tmp/'unlock.csv',tmp/'independent.csv',shallow=False):
            raise ValueError('两套全段和分段筛选清单不同')
        stats(P,tmp,out)
        print('分段与整档复核通过')

if __name__=='__main__':
    run(Path(sys.argv[1])if len(sys.argv)>1 else HERE/'读数')

