"""图 5 早间两段。先从已有读数选择，再回到原图检验。
运行方法同 day100.py。阈值选择和比较范围见上级目录说明。
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from daymatch import H, G, src, root, np, z, audit
from day100 import groups, assignments
from daypath import picture

table = np.loadtxt(root/'支持材料/复算附件/时段与门限/五档/相容示例.csv',delimiter=',',skiprows=1)
B = np.full(289,np.nan)
B[table[:,0].astype(int)] = 1-(table[:,-1]/1e4-14.2)/1844

def solutions(h,goal,eps):
    options = np.zeros(len(h),np.int32)
    for k,v in enumerate(goal):
        options[abs(h-v)<=eps/1844] |= 1<<k
    return {g:rows for g in groups(h,options,len(goal),False)
            if (rows:=list(assignments(g,options,len(goal))))}

def joined(h,eps):
    a = solutions(h,B[85:89],eps)
    b = solutions(h,B[89:95],eps)
    # 下一组从上一组的末项之后立刻开筛，组间不另跳项。
    pairs = []
    for x in a:
        for y in b:
            if x[-1]>=y[0]:
                continue
            gap = h[x[-1]+1:y[0]]
            vals = h[list(y)]
            if not np.any((gap>=min(vals)) & (gap<=max(vals))):
                pairs.append((x,y))
    return a,b,pairs

def run(h,expected):
    a,b,p = joined(h+.05,1.)
    print('第 85 至 94 期，前四项组数、后六项组数、可首尾相接的组数',len(a),len(b),len(p))
    (left,right), = p
    ids = expected[:10]
    assert tuple(ids[:4]) in a[left] and tuple(ids[4:]) in b[right]
    print('按所选次序',ids+1,'最大像素差',max(abs(h[ids]+.05-B[85:95]))*1844)
    picture(h[ids]+.05,periods=np.arange(85,95),offsets=np.array([.10]*4+[.11,.13,.13,.12,.13,.13]))
    for eps in (1.,.75):
        candidates = solutions(h,B[111:120],eps)
        ok = []
        for g,perms in candidates.items():
            for seq in perms:
                if all(t[0]>=100 and t[1]>=50 and t[2]>=60 and not t[4]
                       for t in (audit(111,h[list(seq)],gap) for gap in (0.,.13))):
                    ok.append(seq)
        print('第 111 至 119 期，容差、组数、全部通过两色笔画的组数与排法',
              eps,len(candidates),len({tuple(sorted(x)) for x in ok}),len(ok))
        assert tuple(expected[10:]) in ok
    assert len(candidates)==1
    ids = expected[10:]
    print('按所选次序',ids+1,'最大像素差',max(abs(h[ids]-B[111:120]))*1844)
    picture(h[ids],periods=np.arange(111,120),offsets=.13)

if __name__=='__main__':
    both = np.array([3828,3833,3842,3844,3856,3863,3867,3854,3870,3888,
                     4164,4165,4153,4290,4353,4422,4428,4492,4137])-1
    print('按固定正态数查')
    run(H,both)
    print('按五位有效数字时延查')
    q = np.searchsorted(src,both)
    assert np.array_equal(src[q],both)
    run(G,q)
    for h in (H,G):
        a = np.searchsorted(src,both) if h is G else both
        for first,n,low,high,offset in [(0,4,.77,.81,.05),(4,6,.735,.77,.05),(10,9,.72,.733,0.)]:
            v = h+offset
            start = a[3]+1 if first==4 else min(a[first:first+n])
            take = start+np.flatnonzero((v[start:]>low)&(v[start:]<high))[:n]
            assert np.array_equal(take,np.sort(a[first:first+n]))
    possible = []
    for k in range(65,96):
        a,b,p = joined(k/100+.15*z,1.)
        if p:
            possible.append((k,len(p)))
    print('第 85 至 94 期，每百分之一换一次中心。可行中心乘一百及组合数',possible)
    assert possible==[(80,1)]
