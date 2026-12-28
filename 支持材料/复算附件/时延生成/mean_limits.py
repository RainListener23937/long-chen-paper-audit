"""不同取数阶段的平均数，以及不固定每个点的精确高度时能否达到表 1。

python3 -B mean_limits.py 项目根目录 [--csv 新文件]
输入只用原刊表 1 和重建规则。换格数均指同重建列的距离。
"""
import argparse
import csv
from decimal import Decimal
from pathlib import Path

import numpy as np

from compare_table import table_values
from replay import ORIG, SPAN, BLOCK, MU, N, SIG, normal5, samples, heights

U = 2000*733  # 毫秒以 1/(2000*733) 为单位，完整覆盖绘图格和千分位半格。


def count_change(bound, gap):
    """各项至多能让总量改善 bound[i]，与目标的差额为 gap。按贡献上限从大到小累加。"""
    if gap <= 0:
        return 0
    sums = np.cumsum(np.sort(bound)[::-1])
    n = int(np.searchsorted(sums,gap))+1
    assert (n==1 or sums[n-2]<gap) and sums[n-1]>=gap
    return n


def check(path,out):
    table = [int(Decimal(s)*1000) for s in table_values(path)]
    assert len(table)==20
    z=normal5(27*N)
    counts=np.zeros(5,dtype=int)
    records=[]
    prefixes=[]
    n_low=n_high=0
    print('面板颜色 下端 上端 表值 矛盾方向 非重合项数下限 需改动的毫秒总量下限')
    for i,m in enumerate(table):
        p,j=divmod(i,5)
        group='abcd'[p]+'红蓝绿青紫'[j]
        t,idx=samples(z,i)
        begin=BLOCK[i]*N
        read=int(idx[-1])-begin+1
        raw=MU[i]+SIG[i]*z[begin:begin+2*N]
        selected=raw[idx-begin]
        values=[raw[:N].mean(),raw[:read].mean(),raw.mean(),selected.mean(),t.mean()]
        rounding=np.abs(np.array(values)*1000-m)
        assert np.min(np.abs(rounding-.5))>1e-8
        counts+=rounding<.5
        # 同一给定起点，所有 12,000 至 24,000 项的未筛前缀。
        prefix=np.cumsum(raw)[N-1:]/np.arange(N,2*N+1)
        delta=np.abs(prefix*1000-m)
        assert np.min(abs(delta-.5))>1e-8
        prefixes.append(delta<.5)
        # h_i 给出格上沿。在两侧各再放宽 0.0005 ms，
        # 同时另给表值自己的 ±0.0005 ms 舍入容许。
        h=heights(t,p)
        step=SPAN[p]*2000
        upper=int(U*ORIG[p])+h*step+733
        lower=upper-step-2*733
        assert lower.min()>0
        high_need=(2*m-1)*733*N-int(upper.sum())
        low_need=int(lower.sum())-(2*m+1)*733*N
        if low_need>0:
            # 这些组只要求所有替代值非负，向下放至零。
            how='表值偏低'
            required=count_change(lower,low_need)
            n_low+=required
        elif high_need>0:
            # 这一组额外假定所有替代值不超过纵轴上沿。
            how='表值偏高'
            required=count_change(int(U*(ORIG[p]+SPAN[p]))-upper,high_need)
            n_high+=required
        else:
            how='区间相交'
            required=0
        lo=int(lower.sum())/(N*U)
        hi=int(upper.sum())/(N*U)
        margin=max(0,low_need,high_need)/U
        print(group,f'{lo:.9f}',f'{hi:.9f}',f'{m/1000:.3f}',how,required,f'{margin:.6f}')
        records.append([group,f'{m/1000:.3f}',f'{MU[i]:.3f}',read,
                        *(f'{v:.9f}' for v in values),int(lower.sum()),int(upper.sum()),N*U,
                        how,required,max(0,low_need,high_need),U])
    a=np.array(prefixes)
    print('未筛一块、读到最后保留项、两块、筛后未舍入、重画列的均值命中组数',counts.tolist())
    print('共同未筛前缀取长 12000 至 24000，最多命中及首个达成长度',a.sum(0).max(),N+a.sum(0).argmax())
    print('每组各选前缀，能命中组数及无法命中者',a.any(1).sum(),[row[0] for row,ok in zip(records,a.any(1)) if not ok])
    print('表值偏低的组数、合计至少换格数',sum(r[-4]=='表值偏低' for r in records),n_low)
    print('表值偏高的组数、限图内时合计至少换格数',sum(r[-4]=='表值偏高' for r in records),n_high)
    if out:
        with out.open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow(('面板颜色 表1 中心 读过项数 未筛一块均值 读过项均值 未筛两块均值 '
                        '筛后未舍入均值 重画均值 区间下限分子 区间上限分子 区间分母 表值方向 '
                        '非重合项数下界 总差分子 总差分母').split())
            w.writerows(records)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('path',type=Path)
    ap.add_argument('--csv',type=Path)
    arg=ap.parse_args()
    check(arg.path,arg.csv)
