"""分组核对外部原刊。依赖上级 requirements.txt。不会下载或改写原件。"""
from pathlib import Path
import argparse, csv, hashlib, subprocess, sys

def verify(p):
    if not p.is_file(): raise FileNotFoundError(p)
    return hashlib.sha256(p.read_bytes()).hexdigest()

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('core',type=Path,help='核心论文包或其上级目录')
ap.add_argument('editions',type=Path,help='按原刊版本.csv命名的外部PDF目录')
ap.add_argument('target',type=Path,help='单独的新输出目录')
ap.add_argument('--group',choices=['all','early','journals'],default='all',help='early 只重做早期曲线，journals 只比对刊本及嵌图')
args=ap.parse_args()
root=Path(__file__).resolve().parent
core,editions,target=map(lambda p:p.resolve(),(args.core,args.editions,args.target))
if (core/'核心论文包').is_dir():core=core/'核心论文包'
for base in [root,core,editions]:
    if target==base or base in target.parents:ap.error('请另选输出目录，勿写入原件或脚本目录。')
if target.exists() and any(target.iterdir()):ap.error('请选择新目录或空目录。')
with (root/'原刊版本.csv').open(encoding='utf-8-sig') as fh:
    rows=list(csv.DictReader(fh))
required={'early':['sun2007.pdf'],'journals':['mdpi3.pdf','mdpi4.pdf','ijccc5.pdf','issues-ristie9.pdf','post.pdf','ijca.pdf']}
mode=['early','journals'] if args.group=='all' else [args.group]
for info in rows:
    if not any(info['文件名'] in required[k] for k in mode):continue
    p=editions/info['文件名']
    if verify(p)!=info['SHA256']:sys.exit(f'外部文件版本有异，见原刊版本.csv 中的 {p.name}')
p3=None
for line in (root.parent/'底稿/原件SHA256.txt').read_text(encoding='utf-8').splitlines():
    digest,fn=line.split('  ',1)
    if fn.startswith('核心论文包/文献') and fn.endswith('.pdf'):
        if 'journals' in mode or fn.startswith('核心论文包/文献3'):
            p=core/Path(fn).name
            if verify(p)!=digest:sys.exit('原件版本有异 '+p.name)
            if fn.startswith('核心论文包/文献3'):p3=p
target.mkdir(exist_ok=True,parents=True)
def run(path,*args):
    print('核对',path,flush=True)
    cmd=[sys.executable,'-B',str(root/path),*map(str,args)]
    r=subprocess.run(cmd,cwd=target,stdout=subprocess.PIPE,check=True)
    fn='早期曲线' if path.startswith('早期') else Path(path).stem
    (target/(fn+'.txt')).write_bytes(r.stdout)
if 'early' in mode:
    run('早期图表/compare.py',editions,p3,target/'早期图表')
if 'journals' in mode:
    for t in ['compare','render','image_matches','check_issue']:
        run('程序/'+t+'.py',core,editions)
n=0
for p in sorted(target.rglob('*')):
    if p.is_file():
        n+=1
        q=root/'复核值'/p.relative_to(target)
        if q.exists() and q.read_text(encoding='utf-8-sig')!=p.read_text(encoding='utf-8-sig'):
            sys.exit('结果存在差别，请核对版本和浮点精度 '+str(q))
print('已完成，输出',n,'个文件。')

