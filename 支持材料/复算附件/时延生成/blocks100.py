"""允许每个整块候选各自任选高斯带宽、起点、终点和等距节点总数，核验图 7(c) 红线。

python3 -B blocks100.py 项目根目录
与 knots100.py 放在同一目录。其余依赖和计算条件见点数说明。
"""
import argparse
from pathlib import Path

import numpy as np

from knots100 import (Bounds, Range, exp_table, original, segments,
                      N, M, U, LEFT, CUT, GAP)
from normal5 import normal5
from replay import BLOCK, samples


class Blocks(Bounds):
    """在相同横向网格上一次计算 26 批时延的核高度上下界。"""
    def __init__(self, z):
        assert BLOCK[10] == 10
        ts = np.array([samples(z, 10, shift=(k-10)*N)[0] for k in range(26)])
        values = np.rint(ts*10000).astype(np.int64)
        assert values.shape == (26, N) and np.array_equal(values/10000, ts)
        assert values.min() >= 12700
        q, ind = np.unique(values, return_inverse=True)
        self.counts = np.array([np.bincount(row, minlength=len(q))
                                for row in ind.reshape(26, N)], dtype=np.int64)
        assert np.all(self.counts.sum(1) == N)
        self.denom = self.A*931*10000
        self.center = (q-10000)*(self.A*931)

    def heights(self, low_b, high_b, distances):
        i, j = distances
        small = self.counts @ exp_table(low_b, True)[j]
        large = self.counts @ exp_table(high_b, False)[i]
        lo_d = 3*N*M*high_b*25067
        hi_d = 3*N*M*low_b*25066
        factor = 733*U*10000
        lo = [max(1, (factor*int(c)+lo_d-1)//lo_d) for c in small]
        hi = [(factor*int(c)+hi_d-1)//hi_d for c in large]
        return np.array(lo), np.array(hi)

    def limits(self):
        def at(x):
            return self.distances(x*self.A, x*self.A)
        # 24 列至任一样本的距离都大于 0.017，低带宽端仍应用单调性。
        assert 2700*931 - 9*24*10000 > 170*931
        small = int(self.heights(1700, 1700, at(24))[1].max())
        large = [int(self.heights(a, b, at(23))[0].min())
                 for a, b in [(3000, 3500), (3500, 5000), (5000, 15000)]]
        assert small <= 5 and min(large) > 10
        assert 733*100*10000 < 650*3*15*25066
        # 少数候选中有样本在第 116 列以右。取至整个右半轴的距离，
        # 不要求所有时延都在 u(116) 左边。这里只用距离下界计算核的上界。
        distance = np.maximum(90000*116*self.A-self.center, 0)
        i = distance*U//self.denom
        result = self.counts @ exp_table(3000, False)[i]
        num = 733*U*10000*int(result.max())
        den = 3*N*M*1700*25066
        assert num < den
        print('小带宽格高上界，三段大带宽格高下界', small, *large)
        print('第 116 列及以右，26 批共同格高上界', (num+den-1)//den)


class Trial(Range):
    """一个宽度区间和一批样本。按主程序相同的两端、节点与连线条件筛除。"""
    def __init__(self, T, valid, bins, low_b, high_b, limits):
        super().__init__(T, None, valid, bins, low_b, high_b)
        for r, (lo, hi) in enumerate(limits):
            x = LEFT+r//bins
            self.memo[r] = {(x, y) for y in range(int(lo), int(hi)+1)
                            if x > CUT or (x, y) in T}

    def cap(self):
        """若另有更长的连续禁区，可进一步减少枚举数。"""
        b = self.B
        top = (CUT+1-LEFT)*b
        valid = [b-1] + [r for r in range(b, top) if self.single(r)] + [top]
        gap = max(v-u-1 for u, v in zip(valid, valid[1:]))
        if not gap:
            return 752
        return min(752, (94*b+gap-1)//gap)


def run(path, exhaustive):
    T = original(path)
    valid = segments(T)
    bounds = Blocks(normal5(27*N))
    bounds.limits()
    bins = 8
    counts = np.zeros(26, dtype=np.int64)
    gap = 0
    A = bounds.A
    d = bounds.distances(28*A, 28*A+A//8)
    for lo in range(1700, 3000, 20):
        hi = lo+20
        gap = max(gap, int(bounds.heights(lo, hi, d)[1].max()))
        assert gap < 183
        arr = np.array([bounds.heights(lo, hi, bounds.tile(bins, r))
                        for r in range(bins*(GAP+1))])
        for k in range(26):
            trial = Trial(T, valid, bins, lo, hi, arr[:, :, k])
            if not any(trial.single(j) for j in range(bins)):
                continue
            survivors = trial.scan(752 if exhaustive else trial.cap())
            counts[k] += len(survivors)
            if lo == 2240 and k == 10:
                assert (2240, 2260, 100, 2, 3) in survivors
    print('第 28 列起前八分之一格内的格高上界', gap)
    print('每批按 65 个宽度段、首末各八份、2 至 752 点筛查')
    print('跳过整块数从 0 至 25，各自保留的参数区间组合数')
    print(*counts)
    assert np.flatnonzero(counts).tolist() == [10]
    print('其余 25 批均被排除。第 10 块的保留区间另由 knots100.py 细分。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--exhaustive', action='store_true', help='关闭较长白格区间的加速筛除')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('请启用断言并去掉 -O 选项。')
    run(args.path.resolve(), args.exhaustive)
