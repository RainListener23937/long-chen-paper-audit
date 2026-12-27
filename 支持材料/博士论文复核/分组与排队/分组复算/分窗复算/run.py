"""复算全部分窗证据。用法为 python3 -B run.py 论文目录 新读数目录。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from subprocess import run
from collections import Counter
import csv,sys

def task(script,*args):
    path=Path(__file__).resolve().parent/script
    run([sys.executable,'-B',str(path),*map(str,args)],check=True)
def rows(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.reader(f))[1:]
def main(pdf,out):
    out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out)as folder:
        tmp=Path(folder)
        task('masks.py',pdf,tmp)
        # 三个进程的输入彼此分离。选式时没有后两档，预测时没有末两红圆，实测时不给预测值。
        task('readsplit.py','select',tmp/'left.npy',out)
        task('readsplit.py','predict',out/'selected.json',tmp/'ticks.npy',out)
        task('readsplit.py','read',out/'axis.json',tmp/'right.npy',out)
        forecasts=rows(out/'先行预测.csv')
        checks=rows(out/'后验标记.csv')
        for row in forecasts:
            observed=Counter(x[-1]for x in checks if x[0]==row[2])
            assert observed==Counter({row[-1]:216})
        task('sensitivity.py',tmp/'left.npy',out/'selected.json',out/'axis.json',out)
    # 另作两项精度检查。它们不能影响先前选式和预测。
    task('line_control.py',pdf,out/'selected.json',out/'axis.json',out)
    task('perturb.py',pdf,out/'selected.json',out/'axis.json',out)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
