"""
方向 1（博士论文 [1]）独立复算脚本（纯标准库，默认离线运行；加 --online 可复查 Crossref）
核查项：
  T1. 第 5.4.2 节（第 64-65 页，图 5-2）自适应传输窗口双分支单调减半坍缩
  T2. 第 3 章定义 3.5（第 24、27 页）纳什/帕累托混同，第 5.5.4 节（第 70-71 页）最大熵解非唯一性
  T3. 可选在线核验第 81-89 页书目与成果元数据（Crossref API）
"""
import argparse
import json
import math
import urllib.parse
import urllib.request


def simulate_window_text(n0: int, stream: list[float], threshold: float,
                         mode: str = "floor", clamp_one: bool = False):
    cap = n0
    window = []
    last_pushed = stream[0]
    events = []
    for t, M in enumerate(stream, start=1):
        if cap <= 0:
            events.append((t, "COLLAPSED_CAP_ZERO", cap, None))
            break
        M_bar = sum(window) / len(window) if window else last_pushed
        diff = abs(M - M_bar)
        if diff > threshold:
            last_pushed = M
            window.clear()
            new_cap = cap // 2 if mode == "floor" else math.ceil(cap / 2)
            cap = max(1, new_cap) if clamp_one else new_cap
            events.append((t, "PUSH_DIFF", cap, last_pushed))
        else:
            window.append(M)
            if len(window) >= cap:
                last_pushed = sum(window) / len(window)
                window.clear()
                new_cap = cap // 2 if mode == "floor" else math.ceil(cap / 2)
                cap = max(1, new_cap) if clamp_one else new_cap
                events.append((t, "PUSH_FULL", cap, last_pushed))
            else:
                events.append((t, "STORE", cap, None))
    return events


def simulate_window_flowchart(n0: int, stream: list[float], threshold: float,
                              mode: str = "floor", clamp_one: bool = False):
    cap = n0
    window = []
    last_pushed = stream[0]
    events = []
    for t, M in enumerate(stream, start=1):
        if len(window) >= cap:
            if len(window) == 0:
                events.append((t, "DIV_BY_ZERO_EMPTY_FULL", cap, None))
                break
            last_pushed = sum(window) / len(window)
            window.clear()
            new_cap = cap // 2 if mode == "floor" else math.ceil(cap / 2)
            cap = max(1, new_cap) if clamp_one else new_cap
            events.append((t, "PUSH_FULL_DROP_M", cap, last_pushed))
        else:
            M_bar = sum(window) / len(window) if window else last_pushed
            diff = abs(M - M_bar)
            if diff > threshold:
                last_pushed = M
                window.clear()
                new_cap = cap // 2 if mode == "floor" else math.ceil(cap / 2)
                cap = max(1, new_cap) if clamp_one else new_cap
                events.append((t, "PUSH_DIFF", cap, last_pushed))
            else:
                window.append(M)
                events.append((t, "STORE", cap, None))
    return events


def verify_t1():
    print("=" * 72)
    print("T1: [1] 第 5.4.2 节（第 64-65 页，图 5-2）自适应传输窗口单调减半坍缩")
    print("=" * 72)
    const_stream = [50.0] * 500
    for n0 in [8, 16, 64, 100]:
        ev_tf = simulate_window_text(n0, const_stream, 10.0, "floor", False)
        t_zero_text = next(t for t, k, _, _ in ev_tf if k == "COLLAPSED_CAP_ZERO")
        ev_tc = simulate_window_text(n0, const_stream, 10.0, "floor", True)
        t_one_text = next(t for t, _, c, _ in ev_tc if c == 1)
        pushes_after = sum(1 for t, k, _, _ in ev_tc if t > t_one_text and k.startswith("PUSH"))
        steps_after = sum(1 for t, _, _, _ in ev_tc if t > t_one_text)
        ev_ff = simulate_window_flowchart(n0, const_stream, 10.0, "floor", False)
        t_div0_flow = next(t for t, k, _, _ in ev_ff if k == "DIV_BY_ZERO_EMPTY_FULL")
        ev_fc = simulate_window_flowchart(n0, const_stream, 10.0, "floor", True)
        t_one_flow = next(t for t, _, c, _ in ev_fc if c == 1)
        flow_drops = sum(1 for t, k, _, _ in ev_fc if t > t_one_flow and k == "PUSH_FULL_DROP_M")
        flow_steps = sum(1 for t, _, _, _ in ev_fc if t > t_one_flow)
        print(f"n0={n0:3d} (恒定零波动负载 M=50, diff=0):")
        print(f"  正文无下界:   t={t_zero_text-1} 时容量跌为 0，t={t_zero_text} 失效")
        print(f"  正文下界>=1:  t={t_one_text} 起永久锁定容量=1，此后推送率 {pushes_after}/{steps_after} = {pushes_after/steps_after:.1%}")
        print(f"  图5-2无下界:  t={t_div0_flow} 触发空窗除零")
        print(f"  图5-2下界>=1: t={t_one_flow} 起永久锁定容量=1，此后 {flow_drops}/{flow_steps} ({flow_drops/flow_steps:.1%}) 样本被丢弃并推送")


def verify_t2():
    print("\n" + "=" * 72)
    print("T2: [1] 定义 3.5（第 24、27 页）与第 5.5.4 节（第 70-71 页）博弈证明反例")
    print("=" * 72)
    payoffs = {("C", "C"): (3, 3), ("D", "C"): (5, 0), ("C", "D"): (0, 5), ("D", "D"): (1, 1)}
    is_nash = (payoffs[("C", "C")][0] >= payoffs[("D", "C")][0]) and (payoffs[("C", "C")][1] >= payoffs[("C", "D")][1])
    p1_dev_no_harm = (payoffs[("D", "C")][0] > payoffs[("C", "C")][0]) and (payoffs[("D", "C")][1] >= payoffs[("C", "C")][1])
    p2_dev_no_harm = (payoffs[("C", "D")][1] > payoffs[("C", "C")][1]) and (payoffs[("C", "D")][0] >= payoffs[("C", "C")][0])
    passes_prose = (not p1_dev_no_harm) and (not p2_dev_no_harm)
    assert (not is_nash) and passes_prose
    print(f"定义 3.5 囚徒困境 (C,C)=(3,3): 满足式(3-7)纳什均衡={is_nash}, 满足第24/27页文字条件={passes_prose}")

    allocs = [(3, 0), (2, 1), (1, 2), (0, 3)]
    entropies = []
    for a, b in allocs:
        tot = a + b
        H = -sum((x / tot) * math.log(x / tot) for x in (a, b) if x > 0)
        entropies.append(((a, b), H))
    max_H = max(h for _, h in entropies)
    argmax_allocs = [al for al, h in entropies if abs(h - max_H) < 1e-12]
    assert len(argmax_allocs) == 2
    print(f"第 5.5.4 节 2 机任务 {{2,1}} 全局最大熵解个数 = {len(argmax_allocs)}: {argmax_allocs} (H={max_H:.6f})")
    print("  即使负载向量唯一 (3,3)（任务 {2,2,1,1}），仍有 4 种不同分派方案同达 H = ln 2。")


def query_crossref():
    print("\n" + "=" * 72)
    print("T3: Crossref 元数据在线复核")
    print("=" * 72)
    queries = [
        ("成果#3 (p.89)", "A new real-time process monitor method based on MRC"),
        ("成果#8 (p.89)", "A Method for Describing Industrial Control System Network Attack Using Object Petri Net"),
        ("文献[63] (p.85)", "NCSA's World Wide Web Server: Design and Performance"),
        ("文献[9] (p.81)", "Observation on using genetic algorithms for dynamic load balancing"),
        ("文献[5] (p.81)", "An efficient adaptive scheduling scheme for distributed memory multicomputers"),
        ("文献[41] (p.84)", "Approximate Performance Analysis of Web Services Flow Using Stochastic Petri Net"),
    ]
    for label, q in queries:
        url = "https://api.crossref.org/works?rows=1&query.title=" + urllib.parse.quote(q)
        req = urllib.request.Request(url, headers={"User-Agent": "AcademicIntegrityAudit/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            item = json.loads(resp.read().decode("utf-8"))["message"]["items"][0]
            print(f"[{label}] {item.get('title', [''])[0]} | DOI={item.get('DOI')} | "
                  f"{item.get('container-title', [''])[0]} ({item.get('issued', {}).get('date-parts', [[None]])[0][0]}) "
                  f"vol={item.get('volume')} iss={item.get('issue')} pp={item.get('page')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true", help="联网复查 Crossref 元数据")
    args = parser.parse_args()
    verify_t1()
    verify_t2()
    if args.online:
        query_crossref()
