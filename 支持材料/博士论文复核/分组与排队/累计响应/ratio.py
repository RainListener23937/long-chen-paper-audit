"""图 6-3 四档红蓝差，按线身、标记及笔画外界分开验算。"""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
from math import gcd,ceil
import numpy as np
import sys
from prefix import curves,save
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'复核'))
from first64 import axes
from centers import prepare,collect,fit
from shared_tail import marker

K=(1,2,2,3)
N=(100,130,160,190)
def test(path):
    n,gray,d,c,cal=prepare(path,89)
    def check(V):
        D=(V[0]-V[1])/K
        assert min(D)>0
        return [*D,max(D)/min(D)]
    for cond in product((15,12,20),(8,7,9),(3,5)):
        pts=collect(89,n,d,c,cal,*cond)
        for row in range(-1,18):
            yield ['线身',*cond,row,*check(fit(pts,n,axes(gray,row,89))[1:,-4:])]
    for t in [70,90,100,110,120,140,160]:
        yield ['标记',t,0,0,-1,*check(marker(cal,c,t)[0])]

def run(src,outer,out):
    out.mkdir(parents=True,exist_ok=True)
    G=curves(outer)
    rows=list(test(src))
    assert len(rows)==349 and max(v[-1]for v in rows)<1.06
    save(out,'相对间距','方法 门限 标记间距 色差 删刻度号 折算100 折算130 折算160 折算190 最大最小比',rows)
    box=[((G['T1',i][0]-G['T2',i][1])/d,(G['T1',i][1]-G['T2',i][0])/d)for i,d in zip(N,K)]
    assert min(u for u,v in box)>0
    rs=max(max(row)/min(row)for row in product(*box))
    assert rs==max(v/b for i,(u,v)in enumerate(box)for j,(b,e) in enumerate(box) if i!=j)
    save(out,'间距外界','请求数 倍数 折算下界 折算上界',
         [(i,d,float(lo),float(hi))for i,d,(lo,hi) in zip(N,K,box)])
    print('中心比范围',min(v[-1]for v in rows),max(v[-1]for v in rows),'外界上限',float(rs))
    controls=[]
    for bound in [F(53,50),F(ceil(1000*rs),1000)]:
        p=(1-1/bound)**3/8
        candidates=[a for a in product(range(1,5),repeat=4) if gcd(*a)==1]
        mono=[a for a in candidates if list(a)==sorted(a)]
        assert len(candidates)==239 and len(mono)==29
        for mode,seq in [('固定', [K]),('非降',mono),('任意',candidates)]:
            for windows in [1,4]:
                v=min(F(1),p*len(seq)*windows)
                controls.append([bound,mode,len(seq),windows,v,float(v)])
    save(out,'相对间距对照','比值门限 倍数范围 不同倍数组数 区段数 同向上界精确值 同向上界约',controls)
    # 增大倍数范围时的次佳比例。不把像素列当独立实验。
    rng=[]
    for limit in [3,4,6,8,10,12,16]:
        vec=np.array([a for a in product(range(1,limit+1),repeat=4) if gcd(*a)==1])
        d=np.array(rows[0][-5:-1])*K
        rr=(d/vec).max(1)/(d/vec).min(1)
        for i in np.argsort(rr)[:3]:rng.append([limit,len(vec),' '.join(map(str,vec[i])),rr[i]])
    save(out,'间距候选前三','倍数上限 本原组数 倍数 最大最小比',rng)

if __name__=='__main__':run(*map(Path,sys.argv[1:]))

