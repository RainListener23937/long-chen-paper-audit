"""python 复算.py <核心论文包目录> <输出目录> [--plots]。不改原件。"""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--plots",action="store_true",help="同时由复算结果生成黑白图")
opt=parser.parse_args()
root=Path(__file__).resolve().parent
inputs=opt.source.resolve()
if (inputs/'核心论文包').is_dir(): inputs=inputs/'核心论文包'
out=opt.output.resolve()
if not inputs.is_dir():parser.error("找不到核心论文包目录")
if out==inputs or inputs in out.parents or out==root or root in out.parents:parser.error("请选择原件和随附结果之外的工作目录")
if out.exists() and (not out.is_dir() or any(out.iterdir())):parser.error('请选择新目录或空目录。')
out.mkdir(exist_ok=True,parents=True)
with open(root/'底稿/原件SHA256.txt',encoding='utf-8') as f:
    for line in f:
        code,fn=line.strip().split('  ',1)
        if fn.startswith('核心论文包/文献') and fn.endswith('.pdf'):
            fpath=inputs/Path(fn).name
            if not fpath.exists() or hashlib.sha256(fpath.read_bytes()).hexdigest()!=code:
                sys.exit('原件版本不一致，请核对文件 '+str(fpath))
entries='tables check_wording check_other23 cases qos resources strict_entropy terminal_bounds common_trace check190 extra earlier check_p4 check_p4_followup density_8192 relative_centres delay_limit check_p4_scatter scatter_detail review_panel check_p5 review_grid check_p6 risti_fig5 risti_counts review5 more_data short_variation 图6点阵/verify 图6点阵/scan 图6点阵/minedge'.split()
if opt.plots: entries.append('plots')
for name in entries:
    print(name,flush=True)
    r=subprocess.run([sys.executable,'-B',str(root/'程序'/f'{name}.py'),str(inputs)],cwd=out,stdout=subprocess.PIPE,check=True)
    if name!='plots':(out/f'{Path(name).name}.txt').write_bytes(r.stdout)
print('已生成',len(list(out.glob('*.csv'))),'份 CSV。')
def checksum(path):
    # 与原逐行核对一样，UTF-8 可带 BOM，CRLF、LF 视为同一换行。
    return hashlib.sha256(path.read_text(encoding='utf-8-sig').encode('utf-8')).hexdigest()


def verify_outputs(directory):
    manifest = (root/'底稿/复算表校验.txt').read_text(encoding='utf-8')
    expected = {line.split('  ',1)[1]:line.split('  ',1)[0] for line in manifest.splitlines()}
    if len(expected)!=75:
        sys.exit('校验清单应含 75 张表。')
    changes = []
    for name, digest in expected.items():
        table = directory / name
        if not table.is_file() or checksum(table)!=digest:
            changes.append(name)
        for saved in (root/'复算值'/name, root/'复算值/原图读数'/name):
            if saved.is_file() and checksum(saved)!=digest:
                changes.append(str(saved.relative_to(root)))
    if changes:
        sys.exit('以下文件缺失或与校验值不符，请检查依赖版本及浮点末位。'+'、'.join(changes))
    print('75 张 CSV 逐表校验通过。')


verify_outputs(out)
