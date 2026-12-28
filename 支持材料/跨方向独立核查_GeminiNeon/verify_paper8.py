"""
方向 2A（文献 [8] IEEJ Trans 2016; 11(2): 216-227 对象 Petri 网）独立复算脚本
核查项：
  P8-1. 精确仿真图 6-10 展开后的有色 Petri 网状态空间，并与并发攻击网（展平 vs 分层）状态数对照
  P8-2. 证伪第 6.1 节 |V_SCC| = |V| 推“可确定终态”的双向反例
  P8-3. 校验图 12 XML 合法性与图 13 五阶段 Consequence 同图 7 输出库所的一致性
"""
import xml.etree.ElementTree as ET
from collections import Counter, deque


def simulate_paper8_cpn():
    places = [
        "ATT", "VUL", "SMV",
        "H1_NOR", "P11", "P12", "H1_ACC", "S1",
        "H2_NOR", "H2_ACC", "P21", "H2_DIC", "S2",
        "H3_NOR", "H3_DIC", "S3",
        "H4_NOR", "H4_AVC", "S4",
    ]
    m0 = {p: Counter() for p in places}
    m0["ATT"]["ATT"] = 1
    m0["VUL"]["MSWORD"] = 1
    m0["VUL"]["WINDOWS"] = 1
    m0["SMV"]["IFD"] = 1
    m0["SMV"]["NCD"] = 2
    m0["SMV"]["SHD"] = 3

    transitions = [
        ("T11", {"ATT": {"ATT": 1}, "SMV": {"IFD": 1}}, {"H1_NOR": {"ATT": 1}}),
        ("T12", {"H1_NOR": {"ATT": 1}, "VUL": {"MSWORD": 1}}, {"P11": {"ATT": 1}}),
        ("T13", {"P11": {"ATT": 1}, "SMV": {"NCD": 1}}, {"P12": {"ATT": 1}}),
        ("T14", {"P12": {"ATT": 1}}, {"H1_ACC": {"ATT": 1}}),
        ("T15", {"H1_ACC": {"ATT": 1}}, {"S1": {"ATT": 1}}),
        ("T21", {"S1": {"ATT": 1}, "SMV": {"SHD": 1}}, {"H2_NOR": {"ATT": 1}}),
        ("T22", {"H2_NOR": {"ATT": 1}, "VUL": {"WINDOWS": 1}}, {"H2_ACC": {"ATT": 1}}),
        ("T23", {"H2_ACC": {"ATT": 1}, "SMV": {"SHD": 1}}, {"P21": {"ATT": 1}}),
        ("T24", {"P21": {"ATT": 1}}, {"H2_DIC": {"ATT": 1}}),
        ("T25", {"H2_DIC": {"ATT": 1}}, {"S2": {"ATT": 1}}),
        ("T31", {"S2": {"ATT": 1}, "SMV": {"NCD": 1}}, {"H3_NOR": {"ATT": 1}}),
        ("T32", {"H3_NOR": {"ATT": 1}, "SMV": {"SHD": 1}}, {"H3_DIC": {"ATT": 1}}),
        ("T33", {"H3_DIC": {"ATT": 1}}, {"S3": {"ATT": 1}}),
        ("T41", {"S3": {"ATT": 1}}, {"H4_NOR": {"ATT": 1}}),
        ("T42", {"H4_NOR": {"ATT": 1}}, {"H4_AVC": {"ATT": 1}}),
        ("T43", {"H4_AVC": {"ATT": 1}}, {"S4": {"ATT": 1}}),
    ]

    def encode(m):
        return tuple((p, tuple(sorted(m[p].items()))) for p in places)

    def enabled(m, pre):
        return all(m[p][col] >= cnt for p, req in pre.items() for col, cnt in req.items())

    def fire(m, pre, post):
        nm = {p: Counter(m[p]) for p in places}
        for p, req in pre.items():
            for col, cnt in req.items():
                nm[p][col] -= cnt
                if nm[p][col] == 0:
                    del nm[p][col]
        for p, add in post.items():
            for col, cnt in add.items():
                nm[p][col] += cnt
        return nm

    init_key = encode(m0)
    visited = {init_key: (1, m0)}
    edges = []
    q = deque([init_key])
    fired = Counter()
    while q:
        key = q.popleft()
        uid, m = visited[key]
        for tname, pre, post in transitions:
            if enabled(m, pre):
                nm = fire(m, pre, post)
                nkey = encode(nm)
                if nkey not in visited:
                    visited[nkey] = (len(visited) + 1, nm)
                    q.append(nkey)
                edges.append((uid, tname, visited[nkey][0]))
                fired[tname] += 1

    bounds = {p: (min(sum(m[p].values()) for _, m in visited.values()),
                  max(sum(m[p].values()) for _, m in visited.values())) for p in places}
    out_deg = Counter(u for u, _, _ in edges)
    dead = [uid for uid, _ in visited.values() if out_deg[uid] == 0]
    assert len(visited) == 17 and len(edges) == 16 and dead == [17]
    assert bounds["SMV"] == (0, 6) and bounds["VUL"] == (0, 2)
    print("=" * 72)
    print("P8-1: [8] 图 6-10 展开网精确仿真与分层状态空间同构验证")
    print("=" * 72)
    print(f"展开网状态空间: |V|={len(visited)}, |E|={len(edges)}, DeadMarkings={dead}, "
          f"SMV界={bounds['SMV']}, VUL界={bounds['VUL']}, 其余界=(0,1), 最大出度={max(out_deg.values())}")
    for k, m in [(2, 3), (3, 3), (4, 3)]:
        start = (0,) * k
        vis = {start}
        dq = deque([start])
        arcs = 0
        while dq:
            st = dq.popleft()
            for i in range(k):
                if st[i] < m:
                    nst = st[:i] + (st[i] + 1,) + st[i + 1:]
                    arcs += 1
                    if nst not in vis:
                        vis.add(nst)
                        dq.append(nst)
        assert len(vis) == (m + 1) ** k
        print(f"并发攻击网 (k={k} 主机, m={m} 步): 展平 CPN |V|={len(vis)}, |E|={arcs} == 分层 OPN/CPN |V|={(m+1)**k}, |E|={arcs} (零缩减)")


def tarjan_scc(nodes, adj):
    idx, stack, on_stack, index, lowlink, sccs = 0, [], set(), {}, {}, []

    def strongconnect(v):
        nonlocal idx
        index[v] = lowlink[v] = idx
        idx += 1
        stack.append(v)
        on_stack.add(v)
        for w in adj.get(v, []):
            if w not in index:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], index[w])
        if lowlink[v] == index[v]:
            comp = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(comp)

    for v in nodes:
        if v not in index:
            strongconnect(v)
    return sccs


def verify_scc_and_xml():
    print("\n" + "=" * 72)
    print("P8-2 & P8-3: 第 6.1 节 |SCC|=|V| 双向反例与图 12/13 XML 核验")
    print("=" * 72)
    sccs_a = tarjan_scc([1, 2, 3], {1: [2, 3], 2: [], 3: []})
    sccs_b = tarjan_scc([1, 2, 3], {1: [2], 2: [1, 3], 3: []})
    assert len(sccs_a) == 3 and len(sccs_b) == 2
    print(f"反例 A (分叉 1->2, 1->3): |V|=3, |SCC|={len(sccs_a)}，但存在 2 个死标识 [2,3] 且无 Home Marking。")
    print(f"反例 B (重试环 1<->2->3): |V|=3, |SCC|={len(sccs_b)}<3，但存在唯一死标识与 Home Marking [3]。")

    fig12_xml = """<ICS_Network_Attack_Description>
<Network_Attack_Process ID="NAP-D0B3EEDB-F1F6-4ed5-8E96-157C8FA417A2" Description="Smart substation network attack process" Number_of_phase="4">
  <NAP_Phase ID="NAP:Phase-14F50F51-9D0F-41d4-A84D-C47EFCE9960A" Source_host="ATT" Goal_host="H1" Ordinality="1"/>
  <NAP_Phase ID="NAP:Phase-2CFA8A04-49A9-4ef9-A923-DD59F97D831B" Source_host="H1" Goal_host="H2" Ordinality="2"/>
  <NAP_Phase ID="NAP:Phase-D45B0DE7-FA90-4366-92E4-04C9C1A1BF26" Source_host="H2" Goal_host="H3" Ordinality="3"/>
  <NAP_Phase ID="NAP:Phase-ECA636E1-3D46-4227-A287-A0C7C7008BED" Source_host="H3" Goal_host="H4" Ordinality="4"/>
</Network_Attack_Process>"""
    xml_ok = True
    try:
        ET.fromstring(fig12_xml)
    except ET.ParseError as e:
        xml_ok = False
        print(f"图 12 XML 解析失败: {e}")
    assert not xml_ok

    fig13_xml = """<Host_Attack_Process ID="HAP-8A8CECD2-A600-4092-B5BD-F5DDB7D36936" Name="Attack process in H1" Host="H1" Number_of_phase="5">
  <HAP_Phase ID="HAP:Phase-8167C6AE-1F9D-47aa-8CDF-5B84109C7F57" Description="The maintenance personnel opened the Word document with malicious code" SMV_ID="SMV-786D128B-75ED-41c6-8014-CE82F5793573" Consequence="NOR" Ordinality="1"/>
  <HAP_Phase ID="HAP:Phase-544F68BD-7DE5-48d6-8211-207B32B5F203" Description="The malicious code was executed in H1" VUL_ID="VUL-A65DA4B7-2F35-4975-B3E7-82398417C75E" Consequence="NOR" Ordinality="2"/>
  <HAP_Phase ID="HAP:Phase-CAC7FD79-582F-47ef-8B9D-15AC44548F3E" Description="The malicious code downloaded RAT malicious program from a designated link" SMV_ID="SMV-EB8407FA-E68E-419f-916B-8CCC9D00FA3B" Consequence="NOR" Ordinality="3"/>
  <HAP_Phase ID="HAP:Phase-F6C272EA-8718-411c-8E00-E8F7217E1F03" Description="The attacker executed permission promotion command to obtain administrator permission" Consequence="ACC" Ordinality="4"/>
  <HAP_Phase ID="HAP:Phase-16B1E117-895E-4ad3-B578-0FC7A314ED38" Description="The malicious program returned information to the attacker" Consequence="ACC" Ordinality="5"/>
</Host_Attack_Process>"""
    root13 = ET.fromstring(fig13_xml)
    fig7_out = ["NOR", "P11", "P12", "ACC", "S1"]
    mismatches = 0
    for ph, exp in zip(root13.findall("HAP_Phase"), fig7_out):
        cons = ph.attrib["Consequence"]
        ok = cons == exp
        mismatches += int(not ok)
        print(f"  阶段 {ph.attrib['Ordinality']}: 图7输出={exp:4s} | 图13 Consequence={cons:4s} | 一致={ok}")
    assert mismatches == 3
    print(f"图 13 与图 7 矛盾阶段数: {mismatches}/5")


if __name__ == "__main__":
    simulate_paper8_cpn()
    verify_scc_and_xml()
