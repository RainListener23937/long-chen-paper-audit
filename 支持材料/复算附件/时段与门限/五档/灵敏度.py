"""[6] 图 5 较宽判据下的排除数。需同目录 五档.py。只输出能够保守判定的下界。"""
from 五档 import *


def core_ranges(z):
    C=[gaps(z[t])for t in ANCHORS]
    assert all(not meet(c,q)for j,c in enumerate(C) for q in C[:j])
    while True:
        snapshot=[c[:]for c in C]
        for t in CORE:
            g=gaps(z[t])
            keys=[k for k,c in enumerate(C)if meet(c,g)]
            assert keys
            if len(keys)==1:
                k=keys[0]
                C[k]=meet(C[k],g)
        if snapshot==C:
            return C


def row_summary(d,z,A,threshold,radius):
    C=core_ranges(z)
    opts={t:[k for k,c in enumerate(C)if meet(c,gaps(z[t]))]for t in range(72,278)}
    n=sum(len(opts[t])==1 for t in RUN)
    after,ex=alternatives(d,z,C,A=A,threshold=threshold,R=radius)
    active=sum(len(after[t])==1 for t in RUN)
    return n,active,','.join(str(t) for t in RUN if len(after[t])>1),int(not after[72]),int(not after[277])


def report_sensitivity(path,folder):
    a,b,table=source(path)
    d=np.minimum(a,b)
    rows=[]
    for dy in (1,2,3):
        z=bands(d,dy=dy)
        wrong=min(q[2]for q in wrong_windows(z))
        for A,R,threshold in [(5.5,2,50),(5.5,2,60),(6,2,50),(6,3,70)]:
            row=[dy,A,R,threshold,*row_summary(d,z,A,threshold,R),wrong]
            print(*row)
            rows.append(row)
    save(folder,'五档放宽.csv','中央纵向半径 标记反查半径 连线反查半径 反查色深 仅看位置已定档 加单像素反查已定档 仍未分开的期号 第72排除 第277排除 错位档数下界',rows)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path,nargs='?')
    args=p.parse_args()
    report_sensitivity(args.source,args.out)
