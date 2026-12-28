"""
方向 2B（文献 [5] IJCCC 2015, 10(4): 579-592，陈龙第二兼通讯作者）独立复算脚本
核查项：
  P5-1. 第 3.3 节 BDEK 零完整性伪造攻击与第 3.4 节双向认证非法设备冒充攻击（可执行 RSA 演示）
  P5-2. PDF 第 12 页图 7 全部 32 根矢量柱精确提取（输出 读数/fig7_bars_exact.csv）
"""
import csv
import math
from pathlib import Path
import pymupdf

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]
PDF5 = REPO_ROOT / "论文" / "文献5_Wu_Chen_2015_IJCCC_可信云虚拟存储.pdf"
OUT_CSV = BASE_DIR / "读数" / "fig7_bars_exact.csv"


def rsa_keygen(p: int, q: int, e: int = 65537):
    n = p * q
    phi = (p - 1) * (q - 1)
    assert math.gcd(e, phi) == 1
    return (e, n), (pow(e, -1, phi), n)


def rsa_apply(m: int, key):
    exp, n = key
    assert 0 <= m < n
    return pow(m, exp, n)


def verify_crypto_breaks():
    print("=" * 72)
    print("P5-1: [5] 第 3.3 节 BDEK 与第 3.4 节双向认证构造性攻破验证")
    print("=" * 72)
    pub_U, pri_U = rsa_keygen(2305843009213693951, 2305843009213693967)
    legit = int.from_bytes(b"LEGIT_BLK", "big")
    forged = int.from_bytes(b"TAMPERED!", "big")
    forged_data1 = rsa_apply(forged, pub_U)
    user_reads = rsa_apply(forged_data1, pri_U)
    assert user_reads == forged and user_reads != legit
    print(f"[破击 1 - 3.3 节 BDEK 零完整性] 攻击者仅用公开 K_pub 覆写密文，用户式(2)解密静默得 {user_reads.to_bytes(9, 'big')!r}")

    pub_Us, pri_Us = rsa_keygen(1000000007, 1000000009)
    pub_Eve, pri_Eve = rsa_keygen(2305843009213693951, 2305843009213693967)
    id_user, T1, T2_eve = 1001, 100, 105
    inner_plain = id_user * 10**12 + T1 * 10**6 + T2_eve
    m1_rogue = rsa_apply(rsa_apply(inner_plain, pub_Us), pri_Eve)
    rec = rsa_apply(rsa_apply(m1_rogue, pub_Eve), pri_Us)
    rec_id, rec_t1 = rec // 10**12, (rec // 10**6) % 10**6
    verity_ok = (rec_id == id_user) and (rec_t1 == T1)
    assert verity_ok
    print(f"[破击 2 - 3.4 节步骤(3)(c) 非法设备冒充] 未验 TAM 签名及 ID_tvbsd 绑定，式(4)返回 Verity={verity_ok}")


def extract_fig7_bars():
    print("\n" + "=" * 72)
    print("P5-2: [5] PDF 第 12 页图 7 全部 32 根矢量柱精确提取")
    print("=" * 72)
    doc = pymupdf.open(PDF5)
    page = doc[11]
    hsegs = []
    for d in page.get_drawings():
        for item in d["items"]:
            if item[0] == "l":
                p1, p2 = item[1], item[2]
                if abs(p1.y - p2.y) < 0.05:
                    x0, x1 = min(p1.x, p2.x), max(p1.x, p2.x)
                    if 15.0 <= x1 - x0 <= 20.0:
                        hsegs.append((x0, x1, p1.y, x1 - x0))

    subplots = [
        ("a", "100% sequential, 512B", 101.984, 217.885, 6.0, 110, 285),
        ("b", "100% sequential, 64KB", 104.625, 214.905, 60.0, 334, 515),
        ("c", "100% random, 512B",     258.055, 372.495, 5.0, 109, 285),
        ("d", "100% random, 64KB",     259.629, 371.371, 40.0, 334, 515),
    ]
    labels = [
        ("Xen", "Read"), ("Xen", "Write"),
        ("eCryptfs", "Read"), ("eCryptfs", "Write"),
        ("dm-crypt", "Read"), ("dm-crypt", "Write"),
        ("TCCVSS", "Read"), ("TCCVSS", "Write"),
    ]
    rows = []
    for code, desc, y_top, y_bot, ymax, xmin, xmax in subplots:
        axis_h = y_bot - y_top
        seen = {}
        for x0, x1, y, w in hsegs:
            if xmin < x0 and x1 < xmax and y_top - 1 <= y < y_bot - 1:
                if y < y_top + 25 and x0 > xmax - 55:
                    continue
                k = (round(x0, 0), round(x1, 0))
                if k not in seen or y < seen[k][2]:
                    seen[k] = (x0, x1, y, w)
        bars = sorted(seen.values(), key=lambda z: z[0])
        assert len(bars) == 8, f"Expected 8 bars in Fig 7({code}), got {len(bars)}"
        vals = {}
        for idx, (x0, x1, y, w) in enumerate(bars):
            sys_name, op = labels[idx]
            val = (y_bot - y) / axis_h * ymax
            vals[(sys_name, op)] = val
            rows.append((code, desc, sys_name, op, round(x0, 3), round(x1, 3), round(y, 3), round(val, 4)))
        print(f"Fig. 7({code}) {desc}:")
        print(f"  Read : TCCVSS={vals[('TCCVSS','Read')]:.3f}, dm-crypt={vals[('dm-crypt','Read')]:.3f} "
              f"({vals[('TCCVSS','Read')]-vals[('dm-crypt','Read')]:+.3f}), eCryptfs={vals[('eCryptfs','Read')]:.3f} "
              f"({vals[('TCCVSS','Read')]-vals[('eCryptfs','Read')]:+.3f})")
        print(f"  Write: TCCVSS={vals[('TCCVSS','Write')]:.3f}, dm-crypt={vals[('dm-crypt','Write')]:.3f} "
              f"({vals[('TCCVSS','Write')]-vals[('dm-crypt','Write')]:+.3f}), eCryptfs={vals[('eCryptfs','Write')]:.3f} "
              f"({vals[('TCCVSS','Write')]-vals[('eCryptfs','Write')]:+.3f})")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subplot", "condition", "system", "op", "x0_pt", "x1_pt", "y_top_pt", "throughput_MBs"])
        w.writerows(rows)
    print(f"已写入 {len(rows)} 行至 {OUT_CSV.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    verify_crypto_breaks()
    extract_fig7_bars()
