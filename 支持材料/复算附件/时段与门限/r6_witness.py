"""[6] 同期纳入时，系数与四档的相容性。需 r6_week.py、r6_polyline.py、r6_threshold.py。
运行 python3 -B r6_witness.py 论文目录或PDF 输出目录。
"""
import numpy as np
import r6_threshold as t
from r6_week import path

def confirm(x,table,n,d):
    # 以 1e-12 为单位，给定系数 n/d，对全部初值容许范围计算向外取整包络。
    lo=np.zeros(2,dtype=np.int64)
    hi=np.full(2,950_000_000_000,dtype=np.int64)
    margin=50_000_000
    for i,h in enumerate(x,1):
        u=950_000*h
        lo=((d-n)*lo+n*u)//d
        hi=((d-n)*hi+n*u+d-1)//d
        if i in t.TIMES:
            for j in (0,1):
                q=round(table[j,i][0][2]*1e4)*10**8
                margin=min(margin,50_000_000-max(q-lo[j],hi[j]-q))
    assert margin>0
    return margin/1e12

def report(pdf,out):
    images,table=t.raw(pdf)
    base=path(images,table)
    records=[]
    for n in (1000,999):
        records.append([n/1000,'1000|1100|1200|1300',confirm(base,table,n,1000)])
    # 以下是相容性的数学见证，不是论文原始读数。固定三处连续三期的可行候选，再检查全图。
    # 选取时枚举每处末三期候选，以此前各期读数范围限定门限，最小化距目标的最大误差。
    examples=[
        (96,(1006,1104,1202,1300),
            [(9367,8338),(9438,8344),(9472,8353),(8570,7270),(8445,7145),(8454,7154),
             (8511,7505),(8532,7526),(8649,7545)]),
        (90,(1001,1111,1200,1300),
            [(9369,8320),(9427,8362),(9476,8352),(8573,7273),(8447,7147),(8453,7153),
             (8513,7512),(8541,7540),(8656,7545)])]
    for n,levels,triples in examples:
        pins=dict(zip([i+k for i in t.TIMES for k in (-2,-1,0)],triples))
        x=path(images,table,levels,pins)
        records.append([n/100,'|'.join(map(str,levels)),confirm(x,table,n,100)])
    print('纳入本期、四档及六处门限的最小舍入余量',records)
    t.save(out,'纳入本期相容性.csv','系数 观测四档差值乘万 六格距舍入边界的最小余量',records)

if __name__=='__main__':
    report(*t.args())
