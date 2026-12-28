"""任务 A2：早间第 73-120 期换段机制核验（含第 120 期定锚、第 104 期红臂成因与断点边界排查）。

用法（从仓库根目录执行）：
    python -B 支持材料/TODO专项深入核查_GeminiNeon/程序/a2_morning_transitions.py .
"""
from math import ceil, floor
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment


def resolve_repo() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1]).resolve()
    return Path(__file__).resolve().parents[3]


def main():
    repo = resolve_repo()
    sys.argv = [sys.argv[0], str(repo)]
    sys.path.insert(0, str(repo / '支持材料/复算附件/时延生成'))
    sys.path.insert(0, str(repo / '支持材料/复算附件/时延生成/流量反查/程序'))

    import daymatch
    import morning
    import day100
    import daypath

    H, G, src, T, z, d, audit = (
        daymatch.H, daymatch.G, daymatch.src, daymatch.T,
        daymatch.z, daymatch.d, daymatch.audit,
    )

    tab = np.loadtxt(repo / '支持材料/复算附件/时段与门限/五档/相容示例.csv', delimiter=',', skiprows=1)
    B = np.full(289, np.nan)
    R = np.full(289, np.nan)
    idx_t = tab[:, 0].astype(int)
    R[idx_t] = 1 - (tab[:, 1] / 1e4 - 14.2) / 1844
    B[idx_t] = 1 - (tab[:, 2] / 1e4 - 14.2) / 1844

    def safe_sols(h, goal, eps=1.0):
        n = len(goal)
        options = np.zeros(len(h), np.int32)
        for k, v in enumerate(goal):
            options[np.abs(h - v) <= eps / 1844] |= 1 << k
        for k in range(n):
            if not np.any((options >> k) & 1):
                return {}
        eligible = h[options != 0]
        indices = np.flatnonzero((h >= eligible.min()) & (h <= eligible.max()))
        hh, mm = h[indices], options[indices]
        low = min(hh[(mm >> t) & 1 == 1].max() for t in range(n))
        high = max(hh[(mm >> t) & 1 == 1].min() for t in range(n))
        if not (low < high):
            return {}
        return {g: rows for g in day100.groups(h, options, n, False)
                if (rows := list(day100.assignments(g, options, n)))}

    def joined_pair(h, g1, g2, eps=1.0):
        a = safe_sols(h, g1, eps)
        if not a:
            return []
        b = safe_sols(h, g2, eps)
        if not b:
            return []
        pairs = []
        for x in a:
            for y in b:
                if x[-1] >= y[0]:
                    continue
                gap = h[x[-1] + 1:y[0]]
                vals = h[list(y)]
                if not np.any((gap >= min(vals)) & (gap <= max(vals))):
                    pairs.append((x, y))
        return pairs

    def search_with_skips(h_arr, goal, eps=1.0, max_skips=2):
        n = len(goal)
        opts = np.zeros(len(h_arr), np.int32)
        for k, v in enumerate(goal):
            opts[np.abs(h_arr - v) <= eps / 1844] |= 1 << k
        if not all(np.any((opts >> k) & 1) for k in range(n)):
            return []
        lo_g, hi_g = goal.min() - eps / 1844, goal.max() + eps / 1844
        idx = np.flatnonzero((h_arr >= lo_g) & (h_arr <= hi_g))
        m = opts[idx]
        full_mask = (1 << n) - 1
        found = []
        for L in range(n, n + max_skips + 1):
            for s in range(len(idx) - L + 1):
                w_m = m[s:s + L]
                if np.bitwise_or.reduce(w_m) != full_mask:
                    continue
                w_idx = idx[s:s + L]
                cost = np.ones((L, n))
                for k in range(n):
                    cost[(w_m >> k) & 1 == 1, k] = 0
                r_i, c_i = linear_sum_assignment(cost)
                if cost[r_i, c_i].sum() == 0:
                    matched = [int(w_idx[r_i[k]]) + 1 for k in np.argsort(c_i)]
                    skipped = [int(w_idx[i]) + 1 for i in range(L) if i not in r_i]
                    found.append((L - n, int(w_idx[0]) + 1, int(w_idx[-1]) + 1, matched, skipped))
        return found

    print('========================================================================')
    print('A2-1. 第 111-120 期整块闭合（补入第 120 期 z=4361 / T#3355=1.1980）')
    print('========================================================================')
    seq10 = np.array([4164, 4165, 4153, 4290, 4353, 4422, 4428, 4492, 4137, 4361]) - 1
    seq10_g = np.searchsorted(src, seq10)
    assert np.array_equal(src[seq10_g], seq10)
    take_h = 4136 + np.flatnonzero((H[4136:] > 0.72) & (H[4136:] < 0.735))[:10]
    take_g = seq10_g[8] + np.flatnonzero((G[seq10_g[8]:] > 0.72) & (G[seq10_g[8]:] < 0.735))[:10]
    print(f'第 120 期源项: z=4361 (H={H[4360]:.6f}), 对应 T#{seq10_g[-1]+1}={T[seq10_g[-1]]} (G={G[seq10_g[-1]]:.6f})')
    print(f'区间 (0.72, 0.735) 从 4137 起连续前 10 项恰为 seq10 排序? H={np.array_equal(take_h, np.sort(seq10))}, G={np.array_equal(take_g, np.sort(seq10_g))}')
    print(f'其中前 8 期 (111-118) 为 (0.72, 0.73) 内 8 项，末 2 期 (119-120) 为 (0.73, 0.735) 内 2 项按值升序 [4137={H[4136]:.5f}, 4361={H[4360]:.5f}]')

    for lbl, h_arr in [('全序列 H (800,000项)', H), ('五位时延 G (12,000项)', G)]:
        for eps in (1.0, 1.25):
            cands = morning.solutions(h_arr, B[111:121], eps)
            ok_strict = []
            for g, perms in cands.items():
                for seq in perms:
                    ab = audit(111, h_arr[list(seq)], 0.0)
                    ar = audit(111, h_arr[list(seq)], 0.13)
                    if ab[0] >= 100 and ar[0] >= 100 and ab[1] >= 50 and ar[1] >= 50 and ab[2] >= 60 and ar[2] >= 60 and ab[4] == 0 and ar[4] == 0:
                        ok_strict.append(seq)
            uniq_g = {tuple(sorted(x)) for x in ok_strict}
            print(f'  {lbl} eps={eps:.2f}px: 候选组={len(cands)}, 严格图检通过组={len(uniq_g)}, 排列={len(ok_strict)}')
            if ok_strict:
                s0 = ok_strict[0]
                print(f'    唯一通过排列 (1-based): {[x + 1 for x in s0]}, max_px_err={float(np.max(np.abs(h_arr[list(s0)] - B[111:121])) * 1844):.3f}px')

    print('\n图面全检 (daypath.picture) 核验 t=111..120:')
    for lbl, vals in [('未舍入 H[seq10]', H[seq10]), ('五位时延 G[seq10_g]', G[seq10_g])]:
        print(f'  --- {lbl} ---')
        daypath.picture(vals, periods=np.arange(111, 121), offsets=0.13)
        u120 = 81 + 91 * 120 / 32
        for cname, shift in [('蓝 120', 0.0), ('红 120', 0.13)]:
            v = 14.2 + 1844 * (1 - vals[-1] - shift)
            c = int(d[ceil(v - 1):floor(v + 1) + 1, ceil(u120 - 1):floor(u120 + 1) + 1].max())
            arms = [int(d[ceil(v + a):floor(v + b) + 1, ceil(u120 + l):floor(u120 + r) + 1].max())
                    for l, r in [(-7, -1), (1, 7)] for a, b in [(-6, -2), (2, 6)]]
            print(f'    {cname}: y={v:.3f}, 中心={c}, 四臂={arms}')

    print('\n========================================================================')
    print('A2-2. 第 104 期（z=3997）红臂仅 45 的精确成因：0.073 px 整数行断崖')
    print('========================================================================')
    sample8 = np.array([3955, 3941, 3942, 3933, 3939, 3991, 3951, 3997]) - 1
    take8 = 3932 + np.flatnonzero((H[3932:] > 0.70) & (H[3932:] < 0.73))[:8]
    print(f'从 3933 起在 (0.70, 0.73) 内连续 8 项恰为 97-103 接 3997? {np.array_equal(take8, np.sort(sample8))}')
    print(f'97..104 蓝线 audit: {audit(97, H[sample8], 0.0)}')
    print(f'97..104 红线 audit: {audit(97, H[sample8], 0.13)}')
    u104 = 81 + 91 * 104 / 32
    vr104 = 14.2 + 1844 * (1 - H[3996] - 0.13)
    ar104 = [int(d[ceil(vr104 + a):floor(vr104 + b) + 1, ceil(u104 + l):floor(u104 + r) + 1].max())
             for l, r in [(-7, -1), (1, 7)] for a, b in [(-6, -2), (2, 6)]]
    ok_r = []
    for y in np.arange(292.0, 305.0, 0.05):
        c = int(d[ceil(y - 1):floor(y + 1) + 1, ceil(u104 - 1):floor(u104 + 1) + 1].max())
        a = min(int(d[ceil(y + a0):floor(y + b0) + 1, ceil(u104 + l):floor(u104 + r) + 1].max())
                for l, r in [(-7, -1), (1, 7)] for a0, b0 in [(-6, -2), (2, 6)])
        if c >= 100 and a >= 50:
            ok_r.append(y)
    print(f'红 104 (z=3997, H+0.13={H[3996]+0.13:.6f}): y={vr104:.3f}, 四臂={ar104}')
    print(f'红 104 图面可行纵坐标区间 (中心>=100且四臂>=50): [{min(ok_r):.2f}, {max(ok_r):.2f}] (仅差 {min(ok_r)-vr104:.3f} px 跨过整数行 297.0!)')
    print(f'被 floor(296.927-2)=294 切掉的第 295 行右侧窗口最大色深 = {int(d[295, ceil(u104+1):floor(u104+7)+1].max())}')

    print('\n========================================================================')
    print('A2-3. 未闭合断点（73-84, 95-96, 105-110）的边界排除与局部线索记录')
    print('========================================================================')
    print('1) 800k 全序列中经典公式两段直拼搜索 (eps=1.0px):')
    for lbl, h in [('H75=0.75+0.15z', 0.75 + 0.15 * z), ('H80=0.80+0.15z', 0.80 + 0.15 * z), ('nH=0.84+0.05z', 0.84 + 0.05 * z)]:
        for name, a0, a1, b0, b1 in [
            ('73-78+79-84', 73, 79, 79, 85),
            ('75-80+81-84', 75, 81, 81, 85),
            ('104-106+107-110', 104, 107, 107, 111),
            ('105-107+108-110', 105, 108, 108, 111),
        ]:
            ps = joined_pair(h, B[a0:a1], B[b0:b1], 1.0)
            print(f'    {lbl:15s} {name:16s}: {len(ps)} 组')

    print('\n2) 前 15,000 项允许最多跳过 2 项的窗口搜索 (eps=1.0px):')
    for label, h_arr, t0, t1 in [
        ('H75[:15000] 104-110', H[:15000], 104, 111),
        ('H80[:15000] 73-84', (0.80 + 0.15 * z)[:15000], 73, 85),
        ('H75[:15000] 73-84', H[:15000], 73, 85),
        ('H84_05[:15000] 73-84', (0.84 + 0.05 * z)[:15000], 73, 85),
    ]:
        res = search_with_skips(h_arr, B[t0:t1], 1.0, max_skips=2)
        near = [r for r in res if 3500 <= r[1] <= 5000]
        detail = f' (其中锚段邻域 [3500..5000] 内={len(near)} 组; 全范围首例起止=[{res[0][1]}..{res[0][2]}], skips={res[0][0]})' if res else ''
        print(f'    {label:24s}: {len(res)} 组{detail}')

    print('\n3) 局部未闭环线索记录（严禁当作定论）:')
    # 线索 i: t=95 红值对应 3909
    print(f'    [线索 i] t=95: B[95]={B[95]:.5f}, R[95]={R[95]:.5f} (差值={R[95]-B[95]:.4f}); '
          f'z=3909 处于 89-94(3889..3932) 内, H75[3909]={H[3908]:.5f}, 与 R[95]-0.13 仅差 {(H[3908]-(R[95]-0.13))*1844:+.2f} px')
    # 线索 ii: t=76..80 在 H80 下 800k 唯一 <=0.50px 5连链，但 75/81 邻段无衔接
    H80 = 0.80 + 0.15 * z
    bins73 = np.floor(B[73:85] * 100).astype(int)
    pos80 = {k: np.flatnonzero((H80 >= k / 100) & (H80 < (k + 1) / 100)) for k in np.unique(bins73)}
    cnt_1 = cnt_05 = 0
    hits_05 = []
    for i in range(12 - 4):
        j0 = pos80[bins73[i]]
        ps = j0[np.abs(H80[j0] - B[73 + i]) <= 1.0 / 1844, None]
        for r in range(1, 5):
            pool = pos80[bins73[i + r]]
            p = pool.searchsorted(ps[:, -1], side='right')
            ok = p < len(pool)
            ps = np.column_stack((ps[ok], pool[p[ok]]))
            ps = ps[np.abs(H80[ps[:, -1]] - B[73 + i + r]) <= 1.0 / 1844]
        cnt_1 += len(ps)
        for row in ps:
            me = float(np.max(np.abs(H80[row] - B[73 + i:73 + i + 5])) * 1844)
            if me <= 0.50:
                cnt_05 += 1
                hits_05.append((73 + i, (row + 1).tolist(), round(me, 3)))
    h75_near = [k + 1 for k in range(1050, 1550) if abs(H80[k] - B[75]) <= 1.2 / 1844]
    h81_near = [k + 1 for k in range(1050, 1550) if abs(H80[k] - B[81]) <= 1.2 / 1844]
    print(f'    [线索 ii] t=73..84 在 800k H80 中 <=1px 的 5连链={cnt_1} 组, <=0.50px={cnt_05} 组: {hits_05}; '
          f'但在 z[1051..1550] 内 t=75 命中={h75_near}, t=81 命中={h81_near} (无法前后延展)')


if __name__ == '__main__':
    main()
