"""[6] 图5的二色标记能用多少段恒定间距描述。
运行 python3 -B r6_segments.py 论文目录或PDF 输出目录，r6_threshold.py 需在同一目录。
各时段行号从原图独立读取。先允许任意实数的分段位移，再核对0.01刻度。
"""
from itertools import product
import numpy as np
from r6_threshold import (args, save, raw, windows, ticks, merge, intersect, encoded,
                          SLOTS, W, R, ROUND, observed, PITCH, TIMES)

DAY = range(97,265)
PROBES = (100,141,197,200,202,210,262,263)

def diffs(red,blue):
    # yB-yR。每个可行集合都是闭区间之并，不把空白补成可行区。
    return merge((b0-r1,b1-r0) for (r0,r1),(b0,b1) in product(red,blue))

def day_gaps(z, redshift=0, blueshift=0):
    return [diffs(z[t+redshift][0],z[t+blueshift][1]) for t in DAY]

def cents(s):
    # 0.01k 转成纵轴像素即 k*645/35。不因四舍五入把相邻位移合并。
    return sorted({k for a,b in s for k in range(-(-35*a//645),35*b//645+1)})

def rows_to_h(s):
    # 0.35 在图上占 644..646 行。取全部可能端点，含因错位出现负差的情况。
    v=[r*0.35/p for r,p in product([s[0][0],s[-1][1]],(644,646))]
    return np.array([min(v),max(v)])

def shortest(bands):
    """最后一段从 j 到 i-1 可行，当且仅当这些时段的间距集合有共同元素。"""
    best = [(0,[[]])]
    for i in range(1,len(bands)+1):
        optimum = i+1
        solutions = []
        active = bands[i-1]
        for j in range(i-1,-1,-1):
            active=intersect(active,bands[j])
            if not active:
                break
            n=1+best[j][0]
            if n>optimum:
                continue
            if n<optimum:
                optimum=n
                solutions=[]
            solutions.extend(route+[(DAY.start+j, DAY.start+i-1, active)] for route in best[j][1])
        best.append((optimum,solutions))
    return best[-1]

def minparts(bands):
    """取可行的最长前缀。最优解截去此前缀后，剩余段数只会更少，故贪心正确。"""
    count=0
    active=[]
    for v in bands:
        if not v:
            raise ValueError("时段无可行位置")
        prev=intersect(active,v)
        if not prev:
            active=v
            count+=1
        else:
            active=prev
    return count

def controls(z):
    for shift in range(SLOTS.start-DAY.start,SLOTS.stop-DAY.stop+1):
        if shift==0:
            continue
        for name in ("红","蓝"):
            g=day_gaps(z,shift if name=="红" else 0, shift if name=="蓝" else 0)
            yield [name,shift,minparts(g),sum(not cents(s) for s in g)]

def common_levels(route):
    """以第1、6段，第2、4、7段，第3、8段和单独第5段为四组，取组内任意实数公共位移。"""
    if len(route)!=8:
        return []
    result=[]
    for inds in [(2,7),(1,3,6),(4,),(0,5)]:
        overlap=route[inds[0]][2]
        for idx in inds[1:]:
            overlap=intersect(overlap,route[idx][2])
        result.append(overlap)
    return result

def sensitivity(d,mode):
    xa,_=ticks(d)
    cases=[('主读法',{}),('去中央',dict(core=0)),('内沿1行',dict(arms=(1,6))),
           ('中央横宽1.4',dict(dx=1.4)),('中央上下4行',dict(dy=4)),
           ('旧坐标另扩同宽',dict(axis=(81.7,818.9)))]
    cases+=[(f'叉臂{c}',dict(cut=c)) for c in (40,45,55)]
    cases+=[(f'刻度{i}',dict(axis=axis)) for i,axis in enumerate(xa)]
    for name,cfg in cases:
        z=windows(d,**cfg)
        assert all(r and b for r,b in z.values())
        bands=day_gaps(z)
        n,parts=shortest(bands)
        assert minparts(bands)==n
        ctrl=list(controls(z))
        starts=sorted({tuple(x[0] for x in route if 190<x[0]<215) for route in parts})
        compatible=sum(all(cents(v) for _,_,v in p) for p in parts)
        yield [mode,name,n,len(parts),compatible, min(x[2] for x in ctrl),
               min(x[3] for x in ctrl), '|'.join(','.join(map(str,b)) for b in starts)]

def report(pdf,out):
    images,table=raw(pdf)
    all_slots=[];all_parts=[];all_ctrl=[];all_tests=[];calcs=[]
    for mode,d in images.items():
        z=windows(d)
        g=day_gaps(z)
        n,routes=shortest(g)
        assert n==minparts(g)==8
        probes=[g[t-DAY.start] for t in PROBES]
        assert not any(intersect(a,b) for a,b in zip(probes,probes[1:]))
        four=[probes[i]for i in (0,2,3,4)]
        assert all(not intersect(a,b)for i,a in enumerate(four)for b in four[:i])
        print(mode,'相邻不能合段的八个时段',[(j,encoded(s))for j,s in zip(PROBES,probes)])
        for t,intervals in zip(DAY,g):
            all_slots.append([mode,t,encoded(intervals),*rows_to_h(intervals),
                              ','.join(map(str,cents(intervals)))])
        for p,route in enumerate(routes,1):
            levels=common_levels(route)
            assert all(levels) and [cents(s) for s in levels]==[[10],[11],[12],[13]]
            print(mode,'方案',p,'四档实数间距',levels)
            for j,(a,b,intervals) in enumerate(route):
                k,=cents(intervals)
                assert [13,11,10,11,12,13,11,10][j]==k
                all_parts.append([mode,p,j+1,a,b,encoded(intervals),encoded(levels[k-10]),k])
        ctrl=list(controls(z))
        all_ctrl.extend([mode,*x] for x in ctrl)
        print(mode,'错位对照',len(ctrl),'实数间距最少段数',min(x[2]for x in ctrl),
              '逐期允许任意百分位仍不相容的最少时段',min(x[3]for x in ctrl))
        # 以下才调用表1中的门限数值。先比较不依赖恒定差值的界，再考虑四档模型。
        q=observed(table)
        for j,t in enumerate(TIMES):
            gap=diffs(*z[t])
            prior=np.array([rows_to_h(diffs(*z[i])) for i in range(t-9,t)])
            lag=0.95*(W@prior+R**9*np.array([-1,1]))
            true=0.95*rows_to_h(gap)
            calcs.append([mode,t,q[0,j]-q[1,j],*lag,*true,','.join(map(str,cents(gap)))])
        base=q[1,2]+ROUND
        yi=max(common_levels(route)[0][-1][1] for route in routes)
        gap_old=0.95*((1-R**9)*yi*0.35/644+R**9)
        gap_new=0.95*min(common_levels(route)[1][0][0]for route in routes)*0.35/646
        print(mode,'固定表中蓝200，四档模型下前九期差值递推给红200上界',base+gap_old,
              '本期差值直乘给红200下界',q[1,2]-ROUND+gap_new)
        print(mode,'若逐期差严格取0.01整数倍，前期差值递推的门限差区间',
              0.95*((1-R**9)*0.10+R**9*np.array([-1,1])))
        assert base+gap_old<0.81515 and q[1,2]-ROUND+gap_new>0.81525
        all_tests.extend(sensitivity(d,mode))
    save(out,'白昼各期间距.csv','解码 时段 允许像素差 H差下界 H差上界 百分位候选整数',all_slots)
    save(out,'最少分段.csv','解码 方案 段号 起期 止期 本段允许像素差 四档共用时的像素差 百分位候选整数',all_parts)
    save(out,'平移对照.csv','解码 移动曲线 平移时段 任意实数的最少段数 无百分位候选的时段数',all_ctrl)
    save(out,'分段灵敏度.csv',
         '解码 条件 最少段数 最短切法数 其中兼容百分位的切法数 错位最少段数 错位最少缺失时段 191至214内所有起点组合',all_tests)
    save(out,'同期间距与前期间距.csv',
         '解码 时段 表中红蓝门限差 前序递推差下界 前序递推差上界 本期直乘差下界 本期直乘差上界 本期百分位候选',calcs)

if __name__=='__main__':
    report(*args())
