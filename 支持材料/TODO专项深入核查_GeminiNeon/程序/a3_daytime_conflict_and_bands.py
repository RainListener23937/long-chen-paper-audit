"""任务 A3：白天第 121-276 期四期冲突（210, 217, 218, 254）逐像素裁决与分箱顺序对照检验。

用法（从仓库根目录执行）：
    python -B 支持材料/TODO专项深入核查_GeminiNeon/程序/a3_daytime_conflict_and_bands.py .
"""
from math import ceil, floor
from pathlib import Path
import sys
import numpy as np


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
    import daypath

    H, d, audit = daymatch.H, daymatch.d, daymatch.audit
    S = daypath.S
    obs, gaps = daypath.obs, daypath.gaps
    f = daypath.runs()
    j = daypath.assign(f)

    print('========================================================================')
    print('A3-1. 四期分歧（210, 217, 218, 254）的原图色深与几何裁决')
    print('========================================================================')

    # 1) 第 254 期：4011 vs 4201
    print('[1] 第 254 期 (gap=0.13): 对比 4011 (Run#9 末项 4001 与 Run#10 首项 4017 之间) vs 4201')
    u254 = 81 + 91 * 254 / 32
    for z1 in (4011, 4201):
        yb = 14.2 + 1844 * (1 - H[z1 - 1])
        yr = 14.2 + 1844 * (1 - H[z1 - 1] - 0.13)
        cb = int(d[ceil(yb - 1):floor(yb + 1) + 1, ceil(u254 - 1):floor(u254 + 1) + 1].max())
        cr = int(d[ceil(yr - 1):floor(yr + 1) + 1, ceil(u254 - 1):floor(u254 + 1) + 1].max())
        err_obs = (H[z1 - 1] - obs[254 - 121]) * 1844
        print(f'    z={z1} H={H[z1-1]:.6f} (较相容示例差 {err_obs:+.2f}px): 蓝中心={cb} (y={yb:.2f}), 红中心={cr} (y={yr:.2f})')
    # 验证合并 Run #9 (245..253) + 254(4011) + Run #10 (255..259) 为 15 期无断裂单调段
    j_best = j.copy()
    j_best[254 - 121] = 4011 - 1
    seg_245_259 = (j_best[245 - 121:260 - 121] + 1).tolist()
    print(f'    替换 254->4011 后, 245..259 (15期) 源序号 = {seg_245_259}')
    print(f'    是否严格递增? {all(a < b for a, b in zip(seg_245_259, seg_245_259[1:]))}')
    # 检查 234..259 (26期) 仅差一次邻位对调 (244,245)=(3631,3609)
    seg_234_259 = (j_best[234 - 121:260 - 121] + 1).tolist()
    invs_234 = [(234 + k, seg_234_259[k], seg_234_259[k + 1])
                for k in range(len(seg_234_259) - 1) if seg_234_259[k] >= seg_234_259[k + 1]]
    print(f'    234..259 (26期) 逆序对: {invs_234} (仅此 1 处邻位对调)')

    # 2) 第 210 期：2958 vs 2630（同属 (0.74, 0.75) 17 项源块 2497..2993！）
    print('\n[2] 第 210 期 (gap=0.13): 对比 2958 vs 旧解 2630')
    block17 = np.flatnonzero((H >= 0.74) & (H < 0.75))
    idx_2497 = int(np.searchsorted(block17, 2496))
    blk = (block17[idx_2497:idx_2497 + 17] + 1).tolist()
    print(f'    (0.74, 0.75) 连续 17 项源块 2497..2993: {blk}')
    print(f'    2630 位于块内 pos={blk.index(2630)}, 2958 位于块内 pos={blk.index(2958)} (两者同属该 17 项块!)')
    u210 = 81 + 91 * 210 / 32
    for z1 in (2630, 2958):
        vals_win = H[j_best[207 - 121:214 - 121]].copy()
        vals_win[3] = H[z1 - 1]
        ab = audit(207, vals_win, 0.0)
        ar = audit(207, vals_win, 0.13)
        yb = 14.2 + 1844 * (1 - H[z1 - 1])
        yr = 14.2 + 1844 * (1 - H[z1 - 1] - 0.13)
        cb = int(d[ceil(yb - 1):floor(yb + 1) + 1, ceil(u210 - 1):floor(u210 + 1) + 1].max())
        cr = int(d[ceil(yr - 1):floor(yr + 1) + 1, ceil(u210 - 1):floor(u210 + 1) + 1].max())
        print(f'    z={z1} H={H[z1-1]:.6f}: 蓝210中心={cb} (y={yb:.2f}), 红210中心={cr} (y={yr:.2f}) | 207..213红线最小连线={ar[2]}, 蓝最小中心={ab[0]}, 红最小中心={ar[0]}')

    # 3) 第 217-218 期：(2993, 2959) 对调 vs (2959, 2993)
    print('\n[3] 第 217-218 期 (gap=0.13): 邻位对调 (2993, 2959) vs 顺序 (2959, 2993)')
    print('    注: 216->217 陡降且 218->219 陡降, 跨列均值会受邻段连线拉偏, 故直接对比四处落点精确中心色深 c0=(round(y),round(x)) 与 1px 邻域峰值 c1:')
    for lbl, z217, z218 in [('对调 (217=2993低, 218=2959高)', 2993, 2959), ('顺序 (217=2959高, 218=2993低)', 2959, 2993)]:
        parts = []
        s_c0 = 0
        for t_p, zi in [(217, z217), (218, z218)]:
            u = 81 + 91 * t_p / 32
            for cname, sh in [('蓝', 0.0), ('红', 0.13)]:
                v = 14.2 + 1844 * (1 - H[zi - 1] - sh)
                c0 = int(d[round(v), round(u)])
                c1 = int(d[ceil(v - 1):floor(v + 1) + 1, ceil(u - 1):floor(u + 1) + 1].max())
                s_c0 += c0
                parts.append(f'{cname}{t_p}(y={v:.2f},c0={c0},c1={c1})')
        print(f'    {lbl}: 四点c0和={s_c0} | ' + ' | '.join(parts))

    print('\n========================================================================')
    print('A3-2. 统一解全白天 156 期图面总检（对比 217/218 顺序与对调）')
    print('========================================================================')
    print('统一解 j_best (210=2958, 217=2993, 218=2959, 254=4011):')
    daypath.picture(H[j_best], detail=True)

    j_mono217 = j_best.copy()
    j_mono217[217 - 121] = 2959 - 1
    j_mono217[218 - 121] = 2993 - 1
    print('若强制 217=2959, 218=2993 不对调:')
    daypath.picture(H[j_mono217], detail=True)

    print('\n========================================================================')
    print('A3-3. 容差敏感性（runs() 在 eps=0.75 / 1.00 / 1.25 px）与同档顺次检验')
    print('========================================================================')
    w = H[:5000]
    for eps in (0.75, 1.00, 1.25):
        raw = daypath.paths(obs, w, eps)
        h5 = daypath.hits(obs, w, eps, raw)
        groups = []
        for i, paths5 in enumerate(h5):
            for row in paths5:
                match = next((r for r in groups if r[0] + len(r[1]) == i + 4 and r[1][-4:] == row[:-1].tolist()), None)
                if match is None:
                    groups.append([i, row.tolist()])
                else:
                    match[1].append(int(row[-1]))
        kept = [(i, a) for i, a in groups
                if not any(j0 <= i and j0 + len(b) >= i + len(a) and len(b) > len(a) for j0, b in groups)]
        cov = set()
        for i, a in kept:
            cov.update(range(int(S[i]), int(S[i + len(a) - 1]) + 1))
        print(f'  eps={eps:.2f}px: 极大单调链数={len(kept):2d}, 覆盖期数={len(cov):3d}/156'
              + (f' (含 245..259 合并段!)' if any(int(S[i]) == 245 and int(S[i + len(a) - 1]) == 259 for i, a in kept) else ''))

    # 同 0.01 分箱内逐次 step==+1 统计 + 9,999 次箱内置换负对照
    bands = {bk: np.flatnonzero((w >= bk / 100) & (w < (bk + 1) / 100)) for bk in range(70, 82)}
    seq_bk = [int(floor(H[zi] * 100)) for zi in j_best]
    seq_rk = [int(np.searchsorted(bands[bk], zi)) for bk, zi in zip(seq_bk, j_best)]

    def count_band_order(bks, rks):
        last = {}
        tot = s1 = spos = 0
        for bk, rk in zip(bks, rks):
            if bk in last:
                tot += 1
                if rk - last[bk] == 1:
                    s1 += 1
                if rk > last[bk]:
                    spos += 1
            last[bk] = rk
        return tot, s1, spos

    tot_tr, obs_s1, obs_spos = count_band_order(seq_bk, seq_rk)
    # 固定随机种子 20261229：保持每个 0.01 档位出现的位置集合与入选数值集合完全不变，仅在各档内部随机置换顺序
    rng = np.random.default_rng(20261229)
    by_band_pos = {}
    for idx, bk in enumerate(seq_bk):
        by_band_pos.setdefault(bk, []).append(idx)
    n_perm = 9999
    null_s1 = np.empty(n_perm, dtype=int)
    null_spos = np.empty(n_perm, dtype=int)
    base_rks = np.array(seq_rk, dtype=int)
    for trial in range(n_perm):
        perm_rks = base_rks.copy()
        for bk, pos_list in by_band_pos.items():
            vals_b = base_rks[pos_list].copy()
            rng.shuffle(vals_b)
            perm_rks[pos_list] = vals_b
        _, null_s1[trial], null_spos[trial] = count_band_order(seq_bk, perm_rks)

    p_s1 = (int((null_s1 >= obs_s1).sum()) + 1) / (n_perm + 1)
    p_spos = (int((null_spos >= obs_spos).sum()) + 1) / (n_perm + 1)
    print(f'\n同 0.01 分箱相邻转换统计 (共 {tot_tr} 次同档衔接):')
    print(f'  精确步长 step==+1: 实测={obs_s1}/{tot_tr} ({obs_s1/tot_tr*100:.1f}%), '
          f'9999次箱内置换对照均值={null_s1.mean():.2f} (SD={null_s1.std():.2f}, max={null_s1.max()}), 经验 p={p_s1:.4f}')
    print(f'  严格递增 step>0  : 实测={obs_spos}/{tot_tr} ({obs_spos/tot_tr*100:.1f}%), '
          f'9999次箱内置换对照均值={null_spos.mean():.2f} (SD={null_spos.std():.2f}, max={null_spos.max()}), 经验 p={p_spos:.4f}')

    # 留出第 5 期预测对比：分箱游标 vs 全局游标
    bins = np.floor(obs * 100).astype(int)
    pos_b = {k: np.flatnonzero((w >= k / 100) & (w < (k + 1) / 100)) for k in np.unique(bins)}
    rep_pb = hit_pb = hit05_pb = 0
    pb_periods = set()
    for i in range(len(obs) - 4):
        j0 = pos_b[bins[i]]
        ps = j0[np.abs(w[j0] - obs[i]) <= 1.0 / 1844, None]
        for r in range(1, 4):
            pool = pos_b[bins[i + r]]
            p = pool.searchsorted(ps[:, -1], side='right')
            ok = p < len(pool)
            ps = np.column_stack((ps[ok], pool[p[ok]]))
            ps = ps[np.abs(w[ps[:, -1]] - obs[i + r]) <= 1.0 / 1844]
        if len(ps) == 0:
            continue
        prev_same = [k for k in range(4) if bins[i + k] == bins[i + 4]]
        anchor_col = prev_same[-1] if prev_same else 3
        pool = pos_b[bins[i + 4]]
        p = pool.searchsorted(ps[:, anchor_col], side='right')
        ix = np.full(len(ps), len(w), np.int32)
        ok = p < len(pool)
        ix[ok] = pool[p[ok]]
        u = np.unique(ix)
        if len(u) == 1 and u[0] < len(w):
            rep_pb += 1
            err = abs(w[u[0]] - obs[i + 4]) * 1844
            if err <= 1.0:
                hit_pb += 1
                pb_periods.add(int(S[i + 4]))
            if err <= 0.5:
                hit05_pb += 1
    raw_g = daypath.paths(obs, w, 1.0)
    g_periods = set()
    rep_g = 0
    for i, js in enumerate(raw_g):
        u = np.unique(js[:, -1])
        if len(u) == 1 and u[0] < len(w):
            rep_g += 1
            if abs(w[u[0]] - obs[i + 4]) * 1844 <= 1.0:
                g_periods.add(int(S[i + 4]))
    print(f'\n5期留出预测对照 (前4期定源 -> 预测第5期, <=1px):')
    print(f'  全局单调游标 (基线): 报告={rep_g}, 命中={len(g_periods)}')
    print(f'  同档分箱游标 (新试): 报告={rep_pb}, 命中={hit_pb} (<=0.5px: {hit05_pb})')
    print(f'  分箱游标新增命中期={sorted(pb_periods - g_periods)}, 丢失期={sorted(g_periods - pb_periods)}')


if __name__ == '__main__':
    main()
