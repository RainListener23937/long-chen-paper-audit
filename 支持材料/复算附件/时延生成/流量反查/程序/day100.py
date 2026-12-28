"""只用 [6] 图 5 第 97 至 103 期及 H=.75+.15z 选位置，最后再读第 100 期表。
在项目根目录运行 python3 -B 支持材料/复算附件/时延生成/流量反查/程序/day100.py .
"""
from bisect import bisect_left
from collections import Counter
import re
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from daymatch import H, d, paper, audit, ceil, floor, np, PdfReader, src, G, T
from day200 import center

def groups(values, opts, n, verbose=True):
    """任意截点和起点的 n 项组。只生成可能同时覆盖所有期的组。"""
    eligible = values[opts!=0]
    # 选中组的最小值不会比所有可选值还小，最大值同理。
    indices = np.flatnonzero((values>=eligible.min()) & (values<=eligible.max()))
    h = values[indices]
    m = opts[indices]
    # 第 i 期必取一个有该位的值。故选中组的最小值 <= low，最大值 >= high。
    low = min(h[(m>>t)&1==1].max() for t in range(n))
    high = max(h[(m>>t)&1==1].min() for t in range(n))
    assert low < high
    forced = (h>=low)&(h<=high)
    if verbose:
        print('任何取值段必须包含',low,high)
    for first in np.flatnonzero(m):
        count = union = 0
        ordered = []
        for last in range(first,len(h)):
            if forced[last]:
                count += 1
                if not m[last] or count>n:
                    break
            pair = (h[last],last)
            j = bisect_left(ordered,pair)
            ordered.insert(j,pair)
            union |= int(m[last])
            if union!=(1<<n)-1 or not m[last] or len(ordered)<n:
                continue
            i = bisect_left(ordered,(h[first],first))
            # 在首尾之间，所选各值在数值排序中必须连续，不能切开并列值。
            for k in range(max(0,max(i,j)-n+1), min(min(i,j)+1,len(ordered)-n+1)):
                block = ordered[k:k+n]
                if k and ordered[k-1][0]==block[0][0]:
                    continue
                if k+n<len(ordered) and ordered[k+n][0]==block[-1][0]:
                    continue
                if block[0][0]>low or block[-1][0]<high:
                    continue
                seen = 0
                for _,ix in block:
                    if not m[ix]:
                        break
                    seen |= int(m[ix])
                else:
                    if seen==(1<<n)-1:
                        yield tuple(sorted(int(indices[ix]) for _,ix in block))

def assignments(group,m,n):
    """给中心一一分配源项。先查选择最少的期，遍历所有允许的完整次序。"""
    options = [[i for i in group if (int(m[i])>>t)&1] for t in range(n)]
    order = sorted(range(n),key=lambda t:len(options[t]))
    seq = [None]*n
    def visit(depth):
        if depth==n:
            yield tuple(seq)
            return
        t = order[depth]
        for i in options[t]:
            if i not in seq:
                seq[t] = i
                yield from visit(depth+1)
                seq[t] = None
    yield from visit(0)

def scan(h,n):
    # 蓝线限 .69 到 .76。红蓝差 0.13 沿用五档证书。查第 97 期的独立外界见下。
    use = np.flatnonzero((h>.69)&(h<.76))
    opts = np.zeros(len(h),dtype=np.int32)
    for t in range(97,97+n):
        b = center(t,h[use],100) & center(t,h[use]+.13,100)
        opts[use[b]] |= 1<<(t-97)
    stage = [set() for _ in range(5)]
    counts = np.zeros(5,int)
    passed = []
    for group in groups(h,opts,n):
        for seq in assignments(group,opts,n):
            vals = h[list(seq)]
            a,b = audit(97,vals),audit(97,vals,.13)
            assert min(a[0],b[0])>=100
            reverse = max(a[4],b[4])==0
            lines = reverse and min(a[2],b[2])>=60
            for k,ok in enumerate([True,reverse,lines,lines and min(a[1],b[1])>=40,
                                   lines and min(a[1],b[1])>=50]):
                if ok:
                    stage[k].add(group)
                    counts[k] += 1
                    if k==4:
                        passed.append(seq)
    print('长度、总源项数',n,len(h),'中心、反查、连线、叉臂40、叉臂50')
    print('组数',[len(x) for x in stage],'排列数',counts.tolist())
    return passed

def rows97():
    u = 81+91*97/32
    depth = d[:,ceil(u-1):floor(u+1)+1].max(1)
    intervals = []
    for first,last in ((370,650),(24,370)):
        rows = np.flatnonzero(depth[first:last+1]>=100)+first
        intervals.append(1-(np.array([rows.max()+1,rows.min()-1])-14.2)/1844)
    blue,red = intervals
    print('第 97 期蓝、红外界',blue,red)
    assert .12<red[0]-blue[1] and red[1]-blue[0]<.14

if __name__=='__main__':
    rows97()
    orders = scan(H,7)
    assert len(orders)==8 and len({tuple(sorted(s)) for s in orders})==1
    for q in orders:
        print('第 97 至 103 期',np.array(q)+1)
    options = sorted({s[3] for s in orders})
    assert [i+1 for i in options]==[3933,3942]
    print('加入第 104 期重做')
    assert not scan(H,8)
    # 从这里起才读取表值。99、100 期图面无法区分的两项都保留。
    rows = re.findall(r'\b100\s+0\.\d{4}\s+0\.(65|78)\s+(?:un)?detected\s+0\.(\d{4})\s+detected\b',
                      PdfReader(paper).pages[11].extract_text())
    assert Counter(rows)=={('65','6796'):3,('78','8031'):3}
    print('表 1',rows)
    for i in options:
        j = int(np.searchsorted(src,i))
        assert src[j]==i
        print('源号、蓝、红、当期乘 0.95',i+1,H[i],H[i]+.13,.95*H[i],.95*(H[i]+.13))
        print('时延组内序号、时延、所得两门限',j+1,T[j],.95*G[j],.95*(G[j]+.13))
        for b in (H[i],G[j]):
            matches = all(round(9500*(b if c=='65' else b+.13))==int(q) for c,q in rows)
            assert matches==(i+1==3933)
    sample = np.array([3955,3941,3942,3933,3939,3991,3951])-1
    assert tuple(sample) in orders
    assert np.array_equal(np.sort(sample),3932+np.flatnonzero((H[3932:]>.70)&(H[3932:]<.73))[:7])
    for n,ix in ((7,sample),(8,np.r_[sample,3996])):
        for label,values in [('原数',H[ix]),('五位时延',G[np.searchsorted(src,ix)])]:
            print(n,label,'蓝',audit(97,values),'红',audit(97,values,.13))
    print('只在 [4] 同一列的五位有效数字时延上搜，严格叉臂条件留下')
    for p in scan(G,7):
        print(np.array(p)+1,.95*G[p[3]],.95*(G[p[3]]+.13))
