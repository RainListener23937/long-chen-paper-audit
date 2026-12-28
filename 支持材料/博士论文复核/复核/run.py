"""python3 -B run.py 新输出目录，推荐在项目外选择一个新目录。"""
from pathlib import Path
import argparse
import sys,subprocess,hashlib
base=Path(__file__).resolve().parent
root=base.parents[2]
parser=argparse.ArgumentParser(description='按博士论文原件复核主报告中的计算。输出目录需尚不存在。')
parser.add_argument('output',type=Path,help='新的输出目录')
parser.add_argument('--appendix-h',action='store_true',help='只核对主报告附录 H')
args=parser.parse_args()
out=args.output.resolve()
out.mkdir(parents=True,exist_ok=False)
src=root/'论文与专利'
pdf,=src.glob('文献1_*.pdf')
if hashlib.sha256(pdf.read_bytes()).hexdigest()!='047427af3179b48af66e1686d1562173a94dbd3fd1efb8bb0295299d268beeb9':
    raise ValueError('学位论文与本次使用版本不同，请重新核对图像页序。')
archive=base.parents[1]/'复算附件/复算值'
def execute(script,*args):
    subprocess.run([sys.executable,'-B',str(base/script),*args,str(out)],check=True)
if not args.appendix_h:
    for f in ('patent.py','recover5.py','invert.py','queue_tails.py','knn.py','chapter5.py'):execute(f)
    for f in ('check_fig63.py','shift.py','paired.py','continuous.py'):execute(f,src)
    execute('bounds.py',archive)

for script in ('curve_columns.py','line_gap.py','joint_grid.py','centers.py','shared_tail.py',
               'holdout.py','check_fig64.py','idle_start.py','first64.py'):
    execute(script,src)
for script in ('growth.py','makespan.py','class_input.py','rounding50.py','sharp44.py','range6.py'):
    execute(script)
for script in ('two_jobs.py','migration44.py'):
    subprocess.run([sys.executable,'-B',str(base/script)],check=True)

# 明列本附录的所有归档文件，避免少运行一个环节却核对通过。
appendix={
    '50项工作量比.csv',
    'FCFS跨规模上界.csv',
    '三线720处.csv',
    '三线定标检查.csv',
    '三线实数共同刻度.csv',
    '三线整数共同步长.csv',
    '两图局部笔画.csv',
    '两图直线中心.csv',
    '两条执行时间曲线的间距.csv',
    '两格各放宽半单位.csv',
    '允许迁移的44项界.csv',
    '分类缺项反例.csv',
    '图6-3两档边界.csv',
    '图6-3末档偏离整百.csv',
    '图6-4全线候选.csv',
    '图6-4判据变化.csv',
    '图6-4斜率复核.csv',
    '图6-4首档及资源数上界.csv',
    '完工时间单批上界.csv',
    '完工时间均值上界.csv',
    '完工时间逐机上界.csv',
    '末段外推与对照.csv',
    '红蓝间距敏感性.csv',
    '红蓝间距整数倍数比较.csv',
    '遮住末段后的238处.csv',
    '首段与坐标原点.csv',
}
reference=base/'读数'
required=appendix if args.appendix_h else (appendix|{p.name for p in reference.glob('*.csv')})
actual={p.name for p in out.glob('*.csv')}
diffs=sorted(name for name in required & actual
             if not (reference/name).is_file() or (out/name).read_bytes()!=(reference/name).read_bytes())
print('核对文件数',len(required),'缺少',sorted(required-actual),'多出',sorted(actual-required),'内容差异',diffs)
if actual!=required or diffs:
    raise SystemExit(1)
