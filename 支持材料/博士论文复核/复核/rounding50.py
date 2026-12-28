"""只用五台终值中的 10 和 15，两者各放宽半单位。
python3 -B rounding50.py 输出目录。所有判定使用整数或分数，浮点熵仅用于展示。
"""
from fractions import Fraction as F
from math import prod,log
from pathlib import Path
import sys,csv

def run(out):
    # 两个极值的比例至少为 29:21。组内二元熵最大发生在 21/50。
    assert (50*40)**50 < 79**50 * 21**21 * 29**29
    # 合并两格为权重 c，其余三格为 1，总权重至多 3+79/40。
    assert 3+F(79,40)==F(199,40)
    rows=[]
    for k in range(6):
        v=[41]*(5-k)+[50]*k
        t=sum(v)
        gap=(40*t)**t-199**t*prod(a**a for a in v)
        assert gap>0
        ent=log(t)-sum(a*log(a) for a in v)/t
        rows.append([k,*v,f'{ent:.12f}',f'{log(199/40):.12f}',int(gap>0)])
    r=F(41,50)
    base=F(28,5)
    cap=F(23,2)
    assert (1-r)*base>=1
    assert 4*base>cap
    # 最小终值至多 10.5，另四机按 11.5 截断，减去最高纪录 11.5。
    final=F(21,2)+3*cap
    budget=final+base-50
    # h<=r*cap 时 h-1-h²/cap 凹，h>=r*cap 时 (1-r)h-1 递增。
    assert base<r*cap<cap
    a=base-1-base**2/cap
    b=(1-r)*r*cap-1
    assert min(a,b)==F(3487,5000)>budget==F(3,5)
    print('五维方盒各顶点熵均大于',log(199/40))
    print('末态势函数上界',final,'若分派50项则超额上界',budget,'必有一步超额至少',min(a,b))
    out.mkdir(exist_ok=True,parents=True)
    with (out/'两格各放宽半单位.csv').open('w',encoding='utf-8-sig',newline='') as f:
        dst=csv.writer(f)
        dst.writerow(['50的个数','负载1','负载2','负载3','负载4','负载5','熵','两格推出的熵界','整数幂比较严格大于'])
        dst.writerows(rows)

if __name__=='__main__':
    run(Path(sys.argv[1]))

