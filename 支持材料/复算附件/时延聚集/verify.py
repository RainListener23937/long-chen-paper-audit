"""从文献 [4] 的散点和表值求高度计数的必要下界。无拟合、无随机数。
运行 python3 -B verify.py 项目根目录 输出目录。依赖见说明。
"""
import csv
from fractions import Fraction as F
from functools import lru_cache
from math import comb, ceil, log10
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_erosion, binary_dilation, convolve

root = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2])
out.mkdir(exist_ok=True, parents=True)
base = root / "支持材料" / "复算附件"
sys.path.insert(0, str(base / "程序" / "时延同源"))
import grid
from verify_cm import channel

def save(name, header, rows):
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(rows)

b = channel(grid.images(root / "论文与专利")[2], 2)
h, x = b.h, grid.XS
assert np.all(np.diff(h) == 1) and np.all(np.diff(x) == 1)
assert np.array_equal(x[5:-5], np.arange(932))
n = np.bincount(931 * np.arange(1,12001) // 12000)
assert n.sum() == 12000 and n.max() == 13
assert np.array_equal(grid.DIAM, np.fromfunction(lambda r,c: abs(r-2)+abs(c-2)<=2, (5,5)))
D = grid.DIAM
# 允许所有被别的颜色遮住的格，只有白格一定不能被涂。
ok = binary_erosion(b.code != 7, D) & (x >= 0) & (x <= 931)
touch = binary_dilation(b.ink, D)
centers = ok & touch
assert np.array_equal(centers, ok & (h[:,None] >= 22) & (h[:,None] <= 89))
assert np.array_equal(centers[:,5:-5], b.possible)
assert centers.sum() == 29472 and b.ink.sum() == 40363
assert np.all(binary_dilation(centers, D)[b.ink])
rows, cols = np.nonzero(centers)
y, j = h[rows], x[cols]
target = ceil(F(12000*733*6835, 9*10000))
assert target == 668008
# 所有可见红格和所有能涂到它的候选中心编号，按高度、列号排序。
number = np.full(centers.shape, -1, dtype=int)
number[centers] = np.arange(len(y))
r, c = np.nonzero(b.ink)
dy, dx = np.nonzero(D)
neighbors = number[r[:,None]+dy-2, c[:,None]+dx-2]
neighbors = [a[a >= 0] for a in neighbors]

def witness(t, cost):
    score = y - cost*(y>=t)
    price = np.zeros(932, dtype=int)
    np.maximum.at(price, j, score)
    cap = price[j] - score
    z = np.zeros_like(number)
    for i, a in enumerate(neighbors):
        add = int(cap[a].min())
        if add:
            cap[a] -= add
            z[r[i],c[i]] = add
    # 独立检查所有不等式，不依赖定价策略或迭代过程。
    assert z.min() >= 0 and z[~b.ink].sum() == 0
    assert np.all(price[j] >= score + convolve(z, D.astype(int), mode="constant")[centers])
    assert np.all(price>0)
    cnt = np.bincount(j[y>=t], minlength=len(n))
    bound = int(n@price - z.sum())
    K = ceil(F(target - bound, cost))
    if t == 60:
        assert (price.min(), n@price, z.sum(), bound, K) == (35,693778,48153,645625,2239)
        save("逐列上限", "列号 消息数 高度扣分上限 高点候选格数",
             zip(range(932), n, price, cnt))
        a, d = np.nonzero(z)
        save("红格权重", "列号 红格高度 权重", zip(x[d], h[a], z[a,d]))
    return price, cnt, int(n@price), int(z.sum()), bound, K

@lru_cache(maxsize=None)
def sup(m, N, s):
    # 上界用每列至多 13 项。组合数和最大值比较全部为精确分数。
    free = min(13*s, N)
    choices = comb(m,s)
    ratio, tilt, best, where = F(1), F(1), F(1), 0
    for k in range(1, free+1):
        ratio *= F(free-k+1, N-k+1)
        tilt *= F(3,2)
        value = tilt * min(1, choices*ratio)
        if value > best:
            best, where = value, k
    return best, where

def test(cnt, K, groups=20, record=False):
    ratio = F(2,3)**K
    stats = []
    for part in np.array_split(np.arange(len(n)), groups):
        m, N, s = len(part), int(n[part].sum()), int((cnt[part]>0).sum())
        best, k = sup(m, N, s)
        ratio *= (m+1)*best
        stats.append([part[0],part[-1],m,N,s,k])
    if record:
        save("分段上限", "起列 末列 列数 消息数 允许高点的列数 上界最大处项数", stats)
    # 只在展示结果时计算对数。另用整数比较直接核对所报幂次。
    if record:
        assert ratio < F(1,10**82)
    return "%.4f" % min(0,log10(ratio.numerator)-log10(ratio.denominator))

results=[]
for t, cost in [(58,10),(60,10),(62,15)]:
    P, cnt, a, z, bound, K = witness(t, cost)
    results.append([t,cost,a,z,bound,K,int((cnt>0).sum()),cnt.sum(),max(0,K-int(cnt.sum())),
                    test(cnt,K,20,t==60)])
    if t != 60:
        continue
    hidden_rows=[]
    for count, limit in [(0,733),(1,733),(5,733),(10,733),(25,150),(50,98),(100,98)]:
        debit = count*(limit-int(P.min()))
        k = max(0,ceil(F(target-bound-debit,cost)))
        hidden_rows.append([count,limit,debit,k,test(cnt,k)])
    save("遮挡敏感性","额外项数 额外高度至多 总放宽量 至少高点数 分段上界常用对数",hidden_rows)
    save("分段敏感性","段数 段内可任意交换时的上界常用对数",
         ((g,test(cnt,K,g)) for g in (10,20,30,40,50,60)))
    # 若全序列可交换，空列数的条件期望由逐列无高点的概率相加得出。
    missing = sum(F(int(m)*comb(12000-int(a0),K),comb(12000,K)) for a0,m in zip(*np.unique(n,return_counts=True)))
    assert 65 < missing < 66
    # 两组旧构造逐格复核。中心可重复，红格的并集必须完全相同。
    orig = np.loadtxt(base/"复算值"/"构造反例_非实测.csv",delimiter=",",skiprows=1,dtype=int)
    X,Y=orig[:,0],orig[:,1]
    evidence=[]
    for i, label in [(2,"甲"),(3,"乙")]:
        freq=orig[:,i]
        layers=np.zeros(centers.shape,dtype=int)
        np.add.at(layers,(Y-h[0],X-x[0]),freq)
        assert not layers[~centers].any()
        assert np.array_equal(layers.sum(axis=0)[5:-5],n)
        assert np.all(binary_dilation(layers>0,D)[b.ink])
        high=layers*(h[:,None]>=60)
        assert (Y@freq) == (492576 if i==2 else 668496)
        evidence.append([label,int(Y@freq),int(high.sum()),int((high.sum(axis=0)>0).sum()),int((high>0).sum())])
    save("旧构造对照_非实测","构造 高度和 高点数 高点占列数 不同高点中心数",evidence)
save("高度下界","高点起格 每项扣分 列上限总和 红格权重和 扣分后总和上界 至少高点数 允许列数 允许中心数 超出每格一次至少 分段上界常用对数",results)
print("可见格与候选中心",int(b.ink.sum()),len(y),"高度和下界",target)
for row in results:
    print(*row)
