"""任务 A1：末小时（第 277-288 期）缺项、补值区间与未舍入/五位时延分辨核验。

用法（从仓库根目录执行）：
    python -B 支持材料/TODO专项深入核查_GeminiNeon/程序/a1_last_hour_and_rounding.py .
"""
from math import ceil, floor
from pathlib import Path
import sys
import numpy as np


def resolve_repo() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1]).resolve()
    return Path(__file__).resolve().parents[3]


def enum_matchings(mat: np.ndarray):
    n = mat.shape[0]
    res = []
    used = [False] * n
    perm = [None] * n
    opts = [[k for k in range(n) if mat[k, t]] for t in range(n)]
    order = sorted(range(n), key=lambda t: len(opts[t]))

    def dfs(depth: int):
        if depth == n:
            res.append(tuple(perm))
            return
        t = order[depth]
        for k in opts[t]:
            if not used[k]:
                used[k] = True
                perm[t] = k
                dfs(depth + 1)
                used[k] = False

    dfs(0)
    return res


def main():
    repo = resolve_repo()
    sys.argv = [sys.argv[0], str(repo)]
    sys.path.insert(0, str(repo / '支持材料/复算附件/时延生成'))
    sys.path.insert(0, str(repo / '支持材料/复算附件/时延生成/流量反查/程序'))

    import daymatch
    import daylast
    import daylast_extra
    import daypath

    H, G, src, T, z, d, ink = (
        daymatch.H, daymatch.G, daymatch.src, daymatch.T,
        daymatch.z, daymatch.d, daymatch.ink,
    )
    D = daylast.D
    X = daylast.X

    def line_arm_center_stats(vals):
        Y = 14.2 + 1844 * (1 - vals)
        min_c = min_a = min_l = 255
        bad_c = bad_a = bad_l = 0
        for i, (u, v) in enumerate(zip(X, Y)):
            c = int(D[ceil(v - 1):floor(v + 1) + 1, ceil(u - 1):floor(u + 1) + 1].max())
            min_c = min(min_c, c)
            if c < 100:
                bad_c += 1
            for l, r in [(-7, -1), (1, 7)]:
                if i == 11 and l > 0:
                    continue
                for a, b in [(-6, -2), (2, 6)]:
                    av = int(D[ceil(v + a):floor(v + b) + 1, ceil(u + l):floor(u + r) + 1].max())
                    min_a = min(min_a, av)
                    if av < 50:
                        bad_a += 1
            if i == 11:
                continue
            slope = (Y[i + 1] - v) / (X[i + 1] - u)
            sc = 255
            for j in range(floor(u), min(ceil(X[i + 1]), 899)):
                a0, b0 = sorted(v + (w0 - u) * slope for w0 in [max(j, u), min(j + 1, X[i + 1])])
                for y0 in range(floor(a0), ceil(b0)):
                    sc = min(sc, int(D[y0:y0 + 2, j:j + 2].max()))
            min_l = min(min_l, sc)
            if sc < 60:
                bad_l += 1
        return min_c, bad_c, min_a, bad_a, min_l, bad_l

    def cover_mask_single(vals):
        I, J = np.mgrid[92:419, ceil(X[0]) + 6:899]
        Y = 14.2 + 1844 * (1 - vals)
        cov = np.zeros(I.shape, bool)
        for i, (u, v) in enumerate(zip(X, Y)):
            cov |= (abs(I - v) <= 5.5) & (abs(J - u) <= 5.5)
            if i == 11:
                continue
            p, q = np.maximum(u, J - 2), np.minimum(X[i + 1], J + 2)
            slope = (Y[i + 1] - v) / (X[i + 1] - u)
            r0, s0 = v + (p - u) * slope, v + (q - u) * slope
            cov |= (p <= q) & (np.minimum(r0, s0) - 2 <= I) & (I <= np.maximum(r0, s0) + 2)
        return cov

    print('========================================================================')
    print('A1-1. (dx=2, dy=3) 两组 12 项满配解与 8 组单缺项解的全局穷举核验')
    print('========================================================================')
    I0, J0 = np.mgrid[92:419, ceil(X[0]) + 6:899]
    base_mask = ink[I0, J0] >= 50
    for tick in (106, 199, 291, 383):
        base_mask &= ~((J0 >= 888) & (abs(I0 - tick) <= 2))
    # 红蓝两带在行 220..280 之间存在零墨迹白带，红蓝可独立求全局最优
    assert not np.any(base_mask[(I0 >= 220) & (I0 <= 280)])
    red_mask = base_mask & (I0 < 250)
    blue_mask = base_mask & (I0 >= 250)
    print(f'反查区域红蓝分离验证: 蓝带墨格={int(blue_mask.sum())}, 红带墨格={int(red_mask.sum())}, 合计={int(base_mask.sum())} (行220..280无墨迹)')

    for label, g1 in [
        ('Full12-G1 (4791..4893)', [4791, 4807, 4811, 4824, 4843, 4861, 4867, 4872, 4873, 4886, 4890, 4893]),
        ('Full12-G2 (4791..4952)', [4791, 4807, 4811, 4824, 4843, 4861, 4867, 4872, 4873, 4886, 4890, 4952]),
    ]:
        g = np.array(g1) - 1
        bm = daylast_extra.centers(H[g], 0, 1.0, 2, 3, 100)
        rm = daylast_extra.centers(H[g], 1, 1.0, 2, 3, 100)
        b_perms = enum_matchings(bm)
        r_perms = enum_matchings(rm)
        b_res = []
        for bp in b_perms:
            vals = H[g[list(bp)]]
            st = line_arm_center_stats(vals)
            u_cnt = int((blue_mask & ~cover_mask_single(vals)).sum())
            b_res.append((u_cnt, -st[4], -st[0], -st[2], st, bp))
        b_res.sort()
        r_res = []
        for rp in r_perms:
            vals = H[g[list(rp)]] + 0.10
            st = line_arm_center_stats(vals)
            u_cnt = int((red_mask & ~cover_mask_single(vals)).sum())
            r_res.append((u_cnt, -st[4], -st[0], -st[2], st, rp))
        r_res.sort()
        print(f'\n{label}: 起点4791恰为第276期衔接项={g1[0] == 4791}')
        print(f'  蓝线全排列 ({len(b_perms):4d}种): 最小漏格={b_res[0][0]}, 最大minLine={max(-x[1] for x in b_res)}, '
              f'最大minCenter(1px)={max(-x[2] for x in b_res)}, 最大minArm={max(-x[3] for x in b_res)}')
        print(f'    蓝线最少漏格解: uncov={b_res[0][0]}, (minC,badC,minA,badA,minL,badL)={b_res[0][4]}')
        print(f'  红线全排列 ({len(r_perms):4d}种): 最小漏格={r_res[0][0]}, 最大minLine={max(-x[1] for x in r_res)}, '
              f'最大minCenter(1px)={max(-x[2] for x in r_res)}, 最大minArm={max(-x[3] for x in r_res)}')
        print(f'    红线最少漏格解: uncov={r_res[0][0]}, (minC,badC,minA,badA,minL,badL)={r_res[0][4]}')
        print(f'  两线联合全局最小漏格 = {b_res[0][0] + r_res[0][0]} (零漏格存在? {b_res[0][0] + r_res[0][0] == 0})')

    print('\n--- (dx=2, dy=3) 下全部 8 组单缺项解核查 ---')
    q = daylast.groups(H, 1.0)
    vals_u, seq_u = np.unique(q.ravel(), return_inverse=True)
    seq_u = seq_u.reshape(-1, 12)
    b_all, r_all = [daylast_extra.centers(H[vals_u], red, 1.0, 2, 3, 100) for red in (0, 1)]
    drop_groups = []
    for g, p in zip(q, seq_u):
        b0, r0 = b_all[p], r_all[p]
        hits = []
        for j in range(12):
            left = np.delete(b0, j, 0)
            right = np.delete(r0, j, 0)
            if not daylast.full(right):
                continue
            if any(daylast.full(np.delete(left, s, 1)) for s in range(6, 12)):
                hits.append(j)
        if hits:
            drop_groups.append((int(g[0]) + 1, (g + 1).tolist(), [int(g[j]) + 1 for j in hits], float(H[g].max())))
    print(f'总计 {len(drop_groups)} 组单缺项解:')
    for st0, ids0, d_ids, maxh in drop_groups:
        gap_peak_px = (maxh - 0.84659) * 1844
        print(f'  start={st0:6d} drop={d_ids} maxH={maxh:.5f} (相对蓝286/红284峰0.84659差 {gap_peak_px:+.2f}px)')

    print('\n========================================================================')
    print('A1-2. 第 287 期蓝 / 第 282 期红补值严格可行区间与邻段分布核验')
    print('========================================================================')
    ids_base = np.array([4791, 4807, 4811, 4824, 4843, 4861, 4867, 4872, 4873, 4886, 4890, 4893]) - 1
    for drop_id in (4824, 4843):
        t_pos = int(np.searchsorted(src, drop_id - 1))
        print(f'  被放掉项 z={drop_id}: H={H[drop_id-1]:.8f}, T#{t_pos+1}={T[t_pos]} (两者五位有效数字相同)')
    rank = np.array([8, 1, 3, 11, 6, 5, 7, 10, 2, 12, 0, 9])
    passed = []
    for ve in np.arange(0.8430, 0.8465, 0.00005):
        blue = np.r_[ve, H[ids_base]][rank]
        red = blue[np.array([2, 5, 4, 3, 1, 11, 12, 10, 7, 9, 8, 6]) - 1] + 0.10
        bs = line_arm_center_stats(blue)
        rs = line_arm_center_stats(red)
        bu = int((blue_mask & ~cover_mask_single(blue)).sum())
        ru = int((red_mask & ~cover_mask_single(red)).sum())
        yb = 14.2 + 1844 * (1 - ve)
        yr = 14.2 + 1844 * (1 - ve - 0.10)
        b_c = int(D[ceil(yb - 1):floor(yb + 1) + 1, ceil(X[10] - 1):floor(X[10] + 1) + 1].max())
        b_a = min(int(D[ceil(yb + a):floor(yb + b) + 1, ceil(X[10] + l):floor(X[10] + r) + 1].max())
                  for l, r in [(-7, -1), (1, 7)] for a, b in [(-6, -2), (2, 6)])
        r_c = int(D[ceil(yr - 1):floor(yr + 1) + 1, ceil(X[5] - 1):floor(X[5] + 1) + 1].max())
        r_a = min(int(D[ceil(yr + a):floor(yr + b) + 1, ceil(X[5] + l):floor(X[5] + r) + 1].max())
                  for l, r in [(-7, -1), (1, 7)] for a, b in [(-6, -2), (2, 6)])
        if b_c >= 100 and b_a >= 50 and r_c >= 100 and r_a >= 50 and bs[4] >= 60 and rs[4] >= 60 and (bu + ru) == 0:
            passed.append(ve)
    lo_e, hi_e = min(passed), max(passed)
    print(f'严格满检通过区间 (中心>=100, 四臂>=50, 连线>=60, 漏格=0): [{lo_e:.5f}, {hi_e:.5f}] (宽 {(hi_e - lo_e) * 1844:.2f} px)')

    in_band = np.flatnonzero((H >= lo_e) & (H <= hi_e))
    before_4791 = in_band[in_band < 4790]
    within_block = in_band[(in_band >= 4790) & (in_band <= 4892)]
    after_4893 = in_band[in_band > 4892]
    p8185 = np.flatnonzero((H >= 0.81) & (H < 0.85))
    print(f'  区间 [4791..4893] 内命中项数: {len(within_block)}')
    print(f'  向前最近 3 项: {[(int(i + 1), round(float(H[i]), 6)) for i in before_4791[-3:]]}')
    print(f'    距 4791 间隔原序列 {4790 - int(before_4791[-1])} 项 / [0.81,0.85) 内 {int(((p8185 > before_4791[-1]) & (p8185 < 4790)).sum())} 项')
    print(f'  向后最近 3 项: {[(int(i + 1), round(float(H[i]), 6)) for i in after_4893[:3]]}')
    print(f'    距 4893 间隔原序列 {int(after_4893[0]) - 4892} 项 / [0.81,0.85) 内 {int(((p8185 > 4892) & (p8185 < after_4893[0])).sum())} 项')

    # 验证 4893 之后最近的高值 4955 (0.843614) 的精确漏格情况
    ve_4955 = float(H[4954])
    blue_4955 = np.r_[ve_4955, H[ids_base]][rank]
    red_4955 = blue_4955[np.array([2, 5, 4, 3, 1, 11, 12, 10, 7, 9, 8, 6]) - 1] + 0.10
    ru_4955 = red_mask & ~cover_mask_single(red_4955)
    bu_4955 = blue_mask & ~cover_mask_single(blue_4955)
    leak_pts = [(int(I0[r, c]), int(J0[r, c]), int(ink[I0[r, c], J0[r, c]])) for r, c in np.argwhere(ru_4955)]
    print(f'  试代邻近高值 z=4955 (H={ve_4955:.6f}, 需跳过 4940,4952): 蓝漏格={int(bu_4955.sum())}, 红漏格={int(ru_4955.sum())}, 红漏点={leak_pts}')

    print('\n========================================================================')
    print('A1-3. 未舍入 H 与五位有效数字时延 G 的数值分辨率与边界断崖验证')
    print('========================================================================')
    max_dy_day = (0.15 / 0.16) * 5e-5 * 1844
    max_dy_night = (0.05 / 0.16) * 5e-5 * 1844
    print(f'理论最大纵坐标差 |y(H)-y(G)|: 白天(0.15/0.16) <= {max_dy_day:.4f} px, 夜间(0.05/0.16) <= {max_dy_night:.4f} px')

    # 1) t=100 蓝臂 70->44 的 ceil/floor 断崖
    sample100 = np.array([3955, 3941, 3942, 3933, 3939, 3991, 3951]) - 1
    sample100_g = np.searchsorted(src, sample100)
    u100 = 81 + 91 * 100 / 32
    vh100 = 14.2 + 1844 * (1 - H[3932])
    vg100 = 14.2 + 1844 * (1 - G[sample100_g[3]])
    ah100 = [int(d[ceil(vh100 + a):floor(vh100 + b) + 1, ceil(u100 + l):floor(u100 + r) + 1].max())
             for l, r in [(-7, -1), (1, 7)] for a, b in [(-6, -2), (2, 6)]]
    ag100 = [int(d[ceil(vg100 + a):floor(vg100 + b) + 1, ceil(u100 + l):floor(u100 + r) + 1].max())
             for l, r in [(-7, -1), (1, 7)] for a, b in [(-6, -2), (2, 6)]]
    print(f'\n[1] 第 100 期蓝臂 (z=3933, T={T[sample100_g[3]]}):')
    print(f'    yH = {vh100:.4f} -> 上臂行窗 [{ceil(vh100-6)}, {floor(vh100-2)}] -> 四臂={ah100}')
    print(f'    yG = {vg100:.4f} (dy={vg100-vh100:+.4f} px, 跨整数行 539.0!) -> 上臂行窗 [{ceil(vg100-6)}, {floor(vg100-2)}] -> 四臂={ag100}')
    print(f'    被 floor 切掉的第 537 行右侧窗口最大色深 = {int(d[537, ceil(u100+1):floor(u100+7)+1].max())} (对应右臂 82 -> 44)')

    # 2) 白天第 226 期（daypath.py 中 G 比 H 多出 1 条弱臂）
    f_runs = daypath.runs()
    j_day = daypath.assign(f_runs)
    jg_day = np.searchsorted(src, j_day)
    # 对比全部 156 期白天四臂与 0.01 分箱边界
    cross_bin_all = [int(daypath.S[i]) for i in range(len(j_day))
                     if int(floor(H[j_day[i]] * 100)) != int(floor(G[jg_day[i]] * 100))]
    cross_bin_runs = [int(daypath.S[i]) for i in range(len(j_day))
                      if i in f_runs and int(floor(H[j_day[i]] * 100)) != int(floor(G[jg_day[i]] * 100))]
    u226 = 81 + 91 * 226 / 32
    z226 = int(j_day[226 - 121])
    zg226 = int(jg_day[226 - 121])
    vh226 = 14.2 + 1844 * (1 - H[z226])
    vg226 = 14.2 + 1844 * (1 - G[zg226])
    ah226 = [int(d[ceil(vh226 + a):floor(vh226 + b) + 1, ceil(u226 + l):floor(u226 + r) + 1].max())
             for l, r in [(-7, -1), (1, 7)] for a, b in [(-6, -2), (2, 6)]]
    ag226 = [int(d[ceil(vg226 + a):floor(vg226 + b) + 1, ceil(u226 + l):floor(u226 + r) + 1].max())
             for l, r in [(-7, -1), (1, 7)] for a, b in [(-6, -2), (2, 6)]]
    print(f'\n[2] 第 226 期蓝臂 (z={z226+1}, T={T[zg226]}):')
    print(f'    yH = {vh226:.4f} -> 上臂行窗 [{ceil(vh226-6)}, {floor(vh226-2)}] -> 四臂={ah226}')
    print(f'    yG = {vg226:.4f} (dy={vg226-vh226:+.4f} px, 跨整数行 497.0!) -> 上臂行窗 [{ceil(vg226-6)}, {floor(vg226-2)}] -> 四臂={ag226}')
    print(f'    白天 156 期中 H 与 G 跨 0.01 分箱边界的期数: 全白天={cross_bin_all} ({len(cross_bin_all)}/156), 固定连续段内={cross_bin_runs} ({len(cross_bin_runs)}/91)')

    # 3) 表 1 六项门限在 H 与 G 下的精确四舍五入对比
    print('\n[3] 文献 [6] 表 1 六项改进门限 (0.95*H vs 0.95*G):')
    same_all = True
    for t, c, z1, t1, delta in [
        (50, 0, 3050, 2347, 0), (50, 1, 3101, 2387, 10),
        (100, 0, 3933, 3035, 0), (100, 1, 3933, 3035, 13),
        (200, 0, 2272, 1749, 0), (200, 1, 2272, 1749, 11),
    ]:
        A, S_sc = (0.84, 0.05) if t == 50 else (0.75, 0.15)
        hz = A + S_sc * z[z1 - 1] + delta / 100
        hg = A + (T[t1 - 1] - 1.215) * S_sc / 0.16 + delta / 100
        qz, qg = 0.95 * hz, 0.95 * hg
        same_all &= (f'{qz:.4f}' == f'{qg:.4f}')
        lbl = 'DECLINE ' if c else 'DISCOVER'
        print(f'    t={t:3d} {lbl} z={z1} T#{t1}={T[t1-1]}: 0.95H={qz:.7f} ({qz:.4f}) | 0.95G={qg:.7f} ({qg:.4f}) | diff={qg-qz:+.2e}')
    print(f'    全部六项表 1 门限四舍五入完全一致? {same_all}')


if __name__ == '__main__':
    main()
