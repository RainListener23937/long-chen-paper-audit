"""阶段 4 定向深核：文献 [5] 图 7 全 32 柱精确矢量提取、文献 [8] 对象 Petri 网状态空间与定义核验、文献 [6] 图 4 流程图死分支可达性检验。

用法（从仓库根目录执行）：
    python -B 支持材料/TODO专项深入核查_GeminiNeon/程序/d_stage4_papers568_audit.py .
"""
from pathlib import Path
import re
import sys
import numpy as np
from pypdf import PdfReader


def resolve_repo() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1]).resolve()
    return Path(__file__).resolve().parents[3]


def audit_paper5_fig7(repo: Path):
    print('========================================================================')
    print('D-1. 文献 [5] (IJCCC 2015) 第 590 页图 7 全 32 柱原始 PDF 矢量精确提取')
    print('========================================================================')
    pdf_path = repo / '论文与专利/文献5_Wu_Chen_2015_IJCCC_可信云虚拟存储.pdf'
    reader = PdfReader(pdf_path)
    xobjs = reader.pages[11]['/Resources']['/XObject']
    panels = [
        ('/Fm70', '(a) 100% sequential, 512B', 6.0),
        ('/Fm71', '(b) 100% sequential, 64KB', 60.0),
        ('/Fm72', '(c) 100% random, 512B', 5.0),
        ('/Fm73', '(d) 100% random, 64KB', 40.0),
    ]
    labels = ['Xen_Read', 'Xen_Write', 'eCryptfs_R', 'eCryptfs_W', 'dm-crypt_R', 'dm-crypt_W', 'TCCVSS_R', 'TCCVSS_W']
    for key, title, ymax in panels:
        s = xobjs[key].get_object().get_data().decode('latin1', 'ignore')
        xy = np.array(re.findall(r'^([\d.]+) -([\d.]+) m\n([\d.]+) -([\d.]+) l\nS Q', s, re.M), float)
        x0, y0, x1, y1 = xy.T
        v_cands = xy[(np.abs(x0 - x1) < 0.05) & (np.abs(y0 - y1) > 1000)]
        y_axis = v_cands[np.argmin(v_cands[:, 0])]
        y_base = min(y_axis[1], y_axis[3])
        y_top = max(y_axis[1], y_axis[3])
        H = y_top - y_base
        bar_h = xy[(np.abs(y0 - y1) < 0.05) & (np.abs(x1 - x0) > 180) & (np.abs(x1 - x0) < 350) & (y0 > y_base + 10)]
        bars = []
        for bx0, by0, bx1, _ in bar_h:
            xa, xb = min(bx0, bx1), max(bx0, bx1)
            has_v = np.any(
                (np.abs(x0 - xa) < 1) & (np.abs(x1 - xa) < 1)
                & (np.abs(np.minimum(y0, y1) - y_base) < 2)
                & (np.abs(np.maximum(y0, y1) - by0) < 2)
            )
            if has_v:
                bars.append((xa, xb, by0))
        bars.sort(key=lambda t: t[0])
        assert len(bars) == 8, f'{key}: expected 8 bars, got {len(bars)}'
        print(f'\n  {key} {title} (ymax={ymax:.0f} MB/s, 轴高={H:.3f}):')
        dmap = {}
        for lbl, (xa, xb, by) in zip(labels, bars):
            v = (by - y_base) / H * ymax
            dmap[lbl] = v
            print(f'    {lbl:11s}: dy={by-y_base:8.3f}/{H:.3f} -> {v:7.4f} MB/s')
        print(f'    比值: TCCVSS_R/dm_R={dmap["TCCVSS_R"]/dmap["dm-crypt_R"]:.4f}, '
              f'TCCVSS_W/dm_W={dmap["TCCVSS_W"]/dmap["dm-crypt_W"]:.4f}, '
              f'TCCVSS_W/TCCVSS_R={dmap["TCCVSS_W"]/dmap["TCCVSS_R"]:.4f}')
    print('\n  [结构核对] 第 3.3 节 (584-586页, 式1-2) 定义 BDEK 为非对称公私钥且每块用 Kpub/Kpri 加解密,')
    print('  而第 4.2 节 (589页) 仅列出对称算法 AES (OpenSSL 0.9.8), 未交代任何非对称算法与密钥长度;')
    print('  且 64KB 顺序读 46.30 MB/s、顺序写 41.50 MB/s (反超内核对称 dm-crypt 40.31 MB/s) 物理上不可能来自 Core 2 2.7GHz 逐块非对称私钥解密。')


def audit_paper8_petri():
    print('\n========================================================================')
    print('D-2. 文献 [8] (IEEJ 2016) 对象 Petri 网形式定义矛盾与图 6-10 状态空间精确复算')
    print('========================================================================')
    # 1) 形式定义矛盾检验（第 218 页 3.2 节 vs 3.2.4 节）
    P_top = {'ATT', 'VUL', 'SMV', 'S1', 'S2', 'S3', 'S4'}
    T_IF_top = set()  # 3.2 节明文: "when the set of interface transitions T_IF = \emptyset, it means that it is the top-level object"
    F_allowed_top = {(p, t) for p in P_top for t in T_IF_top} | {(t, p) for t in T_IF_top for p in P_top}
    print(f'  [形式定义核对] 3.2节顶层定义 T_IF = {T_IF_top} -> 代入 3.2.4节 F <= (P x T_IF) U (T_IF x P) 得合法有向弧全集 = {F_allowed_top} (必为空集!)')

    # 2) 按图 6-10 实际绘出的 CPN 精确模拟状态空间（Red-Team 核验第 6.1-6.5 节是否与图一致）
    transitions = [
        ('T11', {'ATT': 1, 'SMV_IFD': 1}, {'H1_NOR': 1}),
        ('T12', {'H1_NOR': 1, 'VUL_MSWORD': 1}, {'H1_P11': 1}),
        ('T13', {'H1_P11': 1, 'SMV_NCD': 1}, {'H1_P12': 1}),
        ('T14', {'H1_P12': 1}, {'H1_ACC': 1}),
        ('T15', {'H1_ACC': 1}, {'S1': 1}),
        ('T21', {'S1': 1, 'SMV_SHD': 1}, {'H2_NOR': 1}),
        ('T22', {'H2_NOR': 1, 'VUL_WINDOWS': 1}, {'H2_ACC': 1}),
        ('T23', {'H2_ACC': 1, 'SMV_SHD': 1}, {'H2_P21': 1}),
        ('T24', {'H2_P21': 1}, {'H2_DIC': 1}),
        ('T25', {'H2_DIC': 1}, {'S2': 1}),
        ('T31', {'S2': 1, 'SMV_NCD': 1}, {'H3_NOR': 1}),
        ('T32', {'H3_NOR': 1, 'SMV_SHD': 1}, {'H3_DIC': 1}),
        ('T33', {'H3_DIC': 1}, {'S3': 1}),
        ('T41', {'S3': 1}, {'H4_NOR': 1}),
        ('T42', {'H4_NOR': 1}, {'H4_AVC': 1}),
        ('T43', {'H4_AVC': 1}, {'S4': 1}),
    ]
    places = sorted(set(p for _, pre, post in transitions for p in list(pre) + list(post)))
    init = {p: 0 for p in places}
    init['ATT'] = 1
    init['VUL_MSWORD'] = 1
    init['VUL_WINDOWS'] = 1
    init['SMV_IFD'] = 1
    init['SMV_NCD'] = 2
    init['SMV_SHD'] = 3

    def to_key(m):
        return tuple(m[p] for p in places)

    visited = {to_key(init): 1}
    queue = [init]
    edges = []
    all_m = [init]
    while queue:
        cur = queue.pop(0)
        cid = visited[to_key(cur)]
        for tname, pre, post in transitions:
            if all(cur[p] >= c for p, c in pre.items()):
                nxt = dict(cur)
                for p, c in pre.items():
                    nxt[p] -= c
                for p, c in post.items():
                    nxt[p] += c
                k = to_key(nxt)
                if k not in visited:
                    visited[k] = len(visited) + 1
                    all_m.append(nxt)
                    queue.append(nxt)
                edges.append((cid, tname, visited[k]))

    vul_vals = [m['VUL_MSWORD'] + m['VUL_WINDOWS'] for m in all_m]
    smv_vals = [m['SMV_IFD'] + m['SMV_NCD'] + m['SMV_SHD'] for m in all_m]
    other_vals = [m[p] for m in all_m for p in places if not p.startswith(('VUL_', 'SMV_'))]
    out_deg = {i: 0 for i in range(1, len(visited) + 1)}
    for u, _, _ in edges:
        out_deg[u] += 1
    dead = [s for s, deg in out_deg.items() if deg == 0]
    print(f'  [图6-10精确模拟] 状态数={len(visited)}, 有向边数={len(edges)}, 死标识={dead}')
    print(f'  [有界性复算] SMV=[{min(smv_vals)}, {max(smv_vals)}], VUL=[{min(vul_vals)}, {max(vul_vals)}], 其余库所=[{min(other_vals)}, {max(other_vals)}]')
    print(f'  [核对结论] 第 6.1-6.4 节数字与图 6-10 串行单链一致; 终态非零库所={ {p: c for p, c in all_m[-1].items() if c > 0} }')
    # XML (图 13 vs 图 7) 与 SMV (图 15 vs 图 6-9) 核对
    h1_fig7_post = [('T11', 'NOR'), ('T12', 'P11'), ('T13', 'P12'), ('T14', 'ACC'), ('T15', 'S1')]
    h1_fig13_xml = [('Phase 1', 'NOR'), ('Phase 2', 'NOR'), ('Phase 3', 'NOR'), ('Phase 4', 'ACC'), ('Phase 5', 'ACC')]
    mismatches = [(a[0], a[1], b[1]) for a, b in zip(h1_fig7_post, h1_fig13_xml) if a[1] != b[1]]
    print(f'  [XML 核对] 图 13 (H1 攻击过程) 5 步中 3 步 Consequence 与图 7 后置库所不符: {mismatches}')
    print(f'  [XML 核对] 图 15 仅列出 SMV 类型 {{IFD, NCD}}, 遗漏图 6/8/9 消耗 3 个托肯的 SHD; 图 12 缺少闭合标签 </ICS_Network_Attack_Description>')


def audit_paper6_fig4():
    print('\n========================================================================')
    print('D-3. 文献 [6] (RISTI 2016) 第 302 页图 4 流程图状态可达性检验')
    print('========================================================================')
    # 严格按图 4 箭头建有向图，节点状态为 (step, att)
    # 箭头：Begin -> init(att=0) -> train1 -> train2 -> train3 -> collect -> calcH -> cmp -> dec_lt
    # dec_lt --No--> normal -> End
    # dec_lt --Yes--> dec_att0
    # dec_att0 --Yes--> set_att1_prompt -> End
    # dec_att0 --No--> alarm_lasting -> End
    reachable = set()
    queue = [('init_att0', 0)]
    while queue:
        node, att = queue.pop(0)
        if (node, att) in reachable:
            continue
        reachable.add((node, att))
        if node == 'init_att0':
            queue.append(('dec_lt', 0))
        elif node == 'dec_lt':
            queue.append(('normal', att))      # No 分支（注意图 4 未写 set att=0）
            queue.append(('dec_att0', att))    # Yes 分支
        elif node == 'dec_att0':
            if att == 0:
                queue.append(('set_att1_prompt', 1))
            else:
                queue.append(('alarm_lasting', att))
        elif node in ('normal', 'set_att1_prompt', 'alarm_lasting'):
            queue.append(('End', att))

    reached_nodes = {n for n, _ in reachable}
    print(f'  图 4 可达节点集合: {sorted(reached_nodes)}')
    print(f'  "Alarm user that the attack is lasting" (att=0? -> No 分支) 是否可达? {"alarm_lasting" in reached_nodes}')
    print('  原因: 图 4 开头将 att 置 0, 检测结束全部三条分支均直接指向 End 而无循环回边,')
    print('  故 att 恒为 0, "attack is lasting" 为永不可达死分支; 且即使人工补加回边, 正常分支也遗漏了正文第 303 页要求的 "set att to 0"。')


def main():
    repo = resolve_repo()
    audit_paper5_fig7(repo)
    audit_paper8_petri()
    audit_paper6_fig4()


if __name__ == '__main__':
    main()
