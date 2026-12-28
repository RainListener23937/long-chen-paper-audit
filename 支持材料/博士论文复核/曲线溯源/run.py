"""从本目录定位论文及既有读数。只把结果写进新的目录。"""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

base = Path(__file__).resolve().parent
root = base.parents[2]
papers = root / '论文与专利'
prior = base.parent / '复核'
a, b, c = (base / part for part in ('七档刻度', '执行时间', '满意度'))
env = dict(os.environ, PYTHONPATH=str(prior), PYTHONDONTWRITEBYTECODE='1',
           OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
simulation = {'七档模拟.csv','四档模拟.csv','各场景末四档均值.csv','图6-4调度均值.csv','图6-4调度对照.csv'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path, help='空目录或新路径')
    p.add_argument('--full', action='store_true', help='同时重做两组调度模拟，需 C++17')
    opt = p.parse_args()
    out = opt.output.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        p.error('输出目录已有文件，请换一个空目录。')
    thesis, = papers.glob('文献1_*.pdf')
    if hashlib.sha256(thesis.read_bytes()).hexdigest() != '047427af3179b48af66e1686d1562173a94dbd3fd1efb8bb0295299d268beeb9':
        raise SystemExit('论文版本不符')
    oa, ob, oc = out/a.name/'读数', out/b.name, out/c.name/'读数'
    for sub in (oa, ob, oc):
        sub.mkdir(parents=True, exist_ok=True)

    def run(*args, cwd=out):
        print('运行', Path(args[2]).name if args[0] == sys.executable else Path(args[0]).name, flush=True)
        subprocess.run(list(map(str,args)), cwd=cwd, env=env, check=True)

    py = (sys.executable,'-B')
    if opt.full:
        run(*py, b/'recompute.py', papers, ob)
    else:
        run(*py, b/'counterexample.py', papers, ob/'构造核对')
    for script in ('rigorous.py', 'rp.py', 'complete.py'):
        run(*py, a/script, root, cwd=oa)
    run(*py, c/'lag64.py', papers, oc)
    run(*py, c/'other64.py', papers)
    for script in ('floor64.py', 'compare64.py', 'split64.py'):
        run(*py, c/script, prior/'读数', oc)
    if opt.full:
        with TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            exe = scratch/'sim64'
            run(os.environ.get('CXX','c++'), '-std=c++17','-O3','-ffp-contract=off', c/'sim64.cpp','-o',exe)
            for g in range(1,9):
                run(exe, g, scratch/f'{g}.dat')
            run(*py, c/'simstats64.py', prior/'读数', scratch, oc)
    expected = {f.relative_to(base) for f in base.rglob('*.csv') if opt.full or f.name not in simulation}
    actual = {f.relative_to(out) for f in out.rglob('*.csv')}
    delta = sorted(map(str,expected ^ actual))+sorted(str(f) for f in expected & actual
                                                     if (out/f).read_bytes() != (base/f).read_bytes())
    if delta:
        raise SystemExit('以下文件缺失、多出或有字节差异，请检查平台、依赖和数值精度\n'+'\n'.join(delta))
    print(f'核对完成，{len(actual)} 份 CSV 逐字节一致。')


if __name__ == '__main__':
    main()
