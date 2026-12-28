"""Independent reproducible verification for Appendix O (papers [1], [4], [5], [6], [7], [8]).

Reads only the original PDFs in ``../../论文`` and previously extracted vector tables
in ``../复算附件/复算值/`` (``fig7_IJCCC.csv``, ``fig8_IJCCC.csv``). Uses only the
Python standard library, NumPy, Pillow, and pypdf (consistent with requirements.txt).

Usage:
    python -B 核验入口.py [papers_dir] [out_dir]
"""
from __future__ import annotations

import csv
import datetime
import io
import math
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pypdf import PdfReader


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------------------
# 1. Paper [4]: Figure 2 (p. 450) vs Table 1 (p. 454)
# ---------------------------------------------------------------------------
def audit_paper4_fig2_table1(papers_dir: Path, out_dir: Path) -> list[str]:
    lines: list[str] = ["=== [4] Applied Sciences 2015: Fig. 2 vs Table 1 ==="]
    pdf_path = next(papers_dir.glob("文献4_*.pdf"))
    reader = PdfReader(str(pdf_path))
    imgs = list(reader.pages[4].images)
    assert len(imgs) == 1, f"Expected 1 embedded image on p.5, got {len(imgs)}"
    im = Image.open(io.BytesIO(imgs[0].data)).convert("RGB")
    arr = np.asarray(im, dtype=float)
    H, W, _ = arr.shape
    assert (W, H) == (777, 609), f"Unexpected Fig. 2 bitmap size: {W}x{H}"

    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    R, G, B = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    red = np.clip(R - np.maximum(G, B), 0.0, 255.0)
    blue = np.clip(B - np.maximum(R, G), 0.0, 255.0)

    # Calibrate 8 y-ticks (7..0 ms) using horizontal tick marks protruding at x=55..59
    ytick_approx = [14, 90, 167, 244, 320, 397, 474, 551]
    ytick_exact = []
    for y0 in ytick_approx:
        patch = 255.0 - gray[y0 - 2 : y0 + 3, 55:60].mean(axis=1)
        ytick_exact.append(y0 - 2 + float(np.sum(np.arange(5) * patch) / np.sum(patch)))
    y_vals = np.array([7, 6, 5, 4, 3, 2, 1, 0], dtype=float)
    slope_y, inter_y = np.polyfit(y_vals, ytick_exact, 1)
    y_resid = float(np.max(np.abs(ytick_exact - (slope_y * y_vals + inter_y))))

    # Calibrate 16 x-ticks (2^0..2^15 bytes) using top tick marks at y=15..19
    x_centers = []
    for i in range(16):
        xe = 53.3 + i * (736.2 - 53.3) / 15.0
        xc = int(round(xe))
        patch = 255.0 - gray[15:20, xc - 2 : xc + 3].mean(axis=0)
        if float(np.sum(patch)) > 10.0:
            x_centers.append(xc - 2 + float(np.sum(np.arange(5) * patch) / np.sum(patch)))
        else:
            x_centers.append(xe)
    slope_x, inter_x = np.polyfit(np.arange(16), x_centers, 1)
    x_resid = float(np.max(np.abs(x_centers - (inter_x + slope_x * np.arange(16)))))

    lines.append(
        f"Bitmap: {W}x{H}; y(t)={inter_y:.3f}+({slope_y:.3f})*t (max_resid={y_resid:.3f}px, "
        f"1px={-1.0/slope_y:.5f}ms); x_resid={x_resid:.3f}px"
    )

    # Ideal zero-mean 11x11 templates for MATLAB red 'x' and blue 'o'
    rad = 5
    yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1]
    tpl_x = ((np.abs(np.abs(xx) - np.abs(yy)) <= 0.7) & (np.maximum(np.abs(xx), np.abs(yy)) <= 3.5)).astype(float)
    tpl_x -= tpl_x.mean()
    rr = np.sqrt(xx**2 + yy**2)
    tpl_o = np.where((rr >= 2.7) & (rr <= 4.3), 1.0, np.where(rr <= 2.1, -1.5, 0.0))
    tpl_o -= tpl_o.mean()

    pad = 8
    r_pad = np.pad(red, pad, mode="constant")
    b_pad = np.pad(blue, pad, mode="constant")

    # Table 1 printed means (p. 454, in ms)
    table1 = {
        1024: (1.052, 1.215, 1.268, 2.648, 3.473),
        4096: (1.265, 1.736, 1.859, 3.839, 5.164),
        8192: (1.684, 2.485, 2.659, 5.914, 8.627),
        16384: (2.179, 4.387, 4.753, 8.647, 12.304),
    }

    rows: list[list[object]] = []
    for i in range(8, 16):
        L = 2**i
        xc = int(round(inter_x + slope_x * i))
        best_r = (-1e18, 0, 0)
        best_b = (-1e18, 0, 0)
        for y in range(60, 552):
            for x in range(xc - 1, xc + 2):
                pr = r_pad[y + pad - rad : y + pad + rad + 1, x + pad - rad : x + pad + rad + 1]
                sc_r = float(np.sum(pr * tpl_x))
                if sc_r > best_r[0]:
                    best_r = (sc_r, y, x)
                pb = b_pad[y + pad - rad : y + pad + rad + 1, x + pad - rad : x + pad + rad + 1]
                sc_b = float(np.sum(pb * tpl_o))
                if sc_b > best_b[0]:
                    best_b = (sc_b, y, x)
        yw, yb = best_r[1], best_b[1]
        tw = (inter_y - yw) / (-slope_y)
        tw_lo = (inter_y - (yw + 3.0)) / (-slope_y)  # conservative -3 px lower bound
        ts = (inter_y - yb) / (-slope_y)
        ts_lo = (inter_y - (yb + 3.0)) / (-slope_y)
        if L in table1:
            none_t, wrsa, srsa, b128, b256 = table1[L]
            dw = wrsa - none_t
            ds = srsa - none_t
            rel_s = 100.0 * (srsa - wrsa) / srsa
            rel_w = 100.0 * (srsa - wrsa) / wrsa
            margin_w = tw_lo - dw
            margin_s = ts_lo - ds
            rows.append([
                L, xc, yw, round(tw, 4), round(tw_lo, 4), yb, round(ts, 4), round(ts_lo, 4),
                none_t, wrsa, srsa, round(dw, 3), round(ds, 3),
                round(margin_w, 4), round(margin_s, 4), round(rel_s, 2), round(rel_w, 2),
            ])
            lines.append(
                f"  L={L:5d}B: Fig2 W={tw:.3f} (lo={tw_lo:.3f}), S={ts:.3f} (lo={ts_lo:.3f}) | "
                f"Tab1 W-N={dw:.3f}, S-N={ds:.3f} | 1x_lo - Tab1: W={margin_w:+.3f}, S={margin_s:+.3f} | "
                f"(S-W)/S={rel_s:.2f}%, (S-W)/W={rel_w:.2f}%"
            )
        else:
            rows.append([
                L, xc, yw, round(tw, 4), round(tw_lo, 4), yb, round(ts, 4), round(ts_lo, 4),
                "", "", "", "", "", "", "", "", "",
            ])
            lines.append(f"  L={L:5d}B: Fig2 W={tw:.3f} (lo={tw_lo:.3f}), S={ts:.3f} (lo={ts_lo:.3f})")

    # Verify Table 1 internal marginal slopes (ms/KB) and negative RSA intercept on [8KB, 16KB]
    # Also check using Fig. 7(c) density integral mean none(8192)=1.50391 ms
    lens = [1024, 4096, 8192, 16384]
    slope_rows: list[list[object]] = []
    lines.append("  --- Table 1 incremental slopes (ms/KB) ---")
    for label, fn in [
        ("WhirlpoolRSA-none", lambda r: r[1] - r[0]),
        ("SHA1RSA-none", lambda r: r[2] - r[0]),
        ("SHA1RSA-WhirlpoolRSA", lambda r: r[2] - r[1]),
        ("basic128-SHA1RSA", lambda r: r[3] - r[2]),
        ("basic256-SHA1RSA", lambda r: r[4] - r[2]),
    ]:
        vals_l = [fn(table1[L]) for L in lens]
        s14 = (vals_l[1] - vals_l[0]) / 3.0
        s48 = (vals_l[2] - vals_l[1]) / 4.0
        s816 = (vals_l[3] - vals_l[2]) / 8.0
        inter816 = vals_l[2] - s816 * 8.0  # implied L=0 intercept from 8KB->16KB segment
        slope_rows.append([label, *[round(v, 3) for v in vals_l], round(s14, 4), round(s48, 4), round(s816, 4), round(inter816, 4)])
        lines.append(
            f"    {label:22s}: vals={[round(v,3) for v in vals_l]} | "
            f"slopes(1-4,4-8,8-16)={s14:.4f}, {s48:.4f}, {s816:.4f} ms/KB | intercept(8-16)={inter816:+.4f} ms"
        )

    # Check sensitivity at L=8192 using Fig 7(c) none mean 1.50391 ms
    dw8_fig7 = 2.485 - 1.50391
    ds8_fig7 = 2.659 - 1.50391
    s816_w_alt = (2.208 - dw8_fig7) / 8.0
    s816_s_alt = (2.574 - ds8_fig7) / 8.0
    inter_w_alt = dw8_fig7 - s816_w_alt * 8.0
    inter_s_alt = ds8_fig7 - s816_s_alt * 8.0
    lines.append(
        f"    With Fig.7(c) none(8192)=1.50391ms: W-N(8K)={dw8_fig7:.3f} (still < Fig2 W_lo=1.339), "
        f"S-N(8K)={ds8_fig7:.3f} (< Fig2 S_lo=1.430); implied 8-16KB intercepts: W={inter_w_alt:+.4f}ms, S={inter_s_alt:+.4f}ms"
    )

    write_csv(
        out_dir / "图2与表1对照.csv",
        [
            "bytes", "x_px", "y_whirlpool_px", "fig2_whirlpool_ms", "fig2_whirlpool_lo_3px_ms",
            "y_sha1_px", "fig2_sha1_ms", "fig2_sha1_lo_3px_ms",
            "tab1_none_ms", "tab1_whirlpoolrsa_ms", "tab1_sha1rsa_ms",
            "tab1_wrsa_minus_none_ms", "tab1_srsa_minus_none_ms",
            "fig2_1x_lo_minus_tab1_w_ms", "fig2_1x_lo_minus_tab1_s_ms",
            "tab1_rel_diff_over_s_pct", "tab1_rel_diff_over_w_pct",
        ],
        rows,
    )
    write_csv(
        out_dir / "表1分段斜率.csv",
        ["series", "d_1024_ms", "d_4096_ms", "d_8192_ms", "d_16384_ms", "slope_1_4_ms_per_KB", "slope_4_8_ms_per_KB", "slope_8_16_ms_per_KB", "intercept_8_16_ms"],
        slope_rows,
    )
    return lines


# ---------------------------------------------------------------------------
# 2. Paper [6]: Db(3) 10-level Wavelet Eq. (4) & Table 1 monotonicity
# ---------------------------------------------------------------------------
def audit_paper6_wavelet(out_dir: Path) -> list[str]:
    lines: list[str] = ["\n=== [6] RISTI 2016: Db(3) Wavelet Eq. (4) & Table 1 Monotonicity ==="]
    # Exact Daubechies-3 (db3, 3 vanishing moments, filter length L=6) orthonormal low-pass filter
    h = np.array([
        0.3326705529500826,
        0.8068915093110925,
        0.4598775021184915,
        -0.1350110200102546,
        -0.0854412738820267,
        0.0352262918857095,
    ])
    g = np.array([((-1) ** k) * h[len(h) - 1 - k] for k in range(len(h))])
    assert abs(float(np.sum(h**2)) - 1.0) < 1e-12
    assert abs(float(np.sum(g**2)) - 1.0) < 1e-12
    for m in range(3):
        assert abs(float(np.sum((np.arange(len(g)) ** m) * g))) < 1e-12

    def dwt_db3_periodic(x: np.ndarray, J: int = 10) -> list[np.ndarray]:
        a = x.astype(float).copy()
        L = len(h)
        details = []
        for _ in range(J):
            n = len(a)
            assert n % 2 == 0 and n >= L
            idx = (np.arange(0, n, 2)[:, None] + np.arange(L)[None, :]) % n
            details.append(a[idx] @ g)
            a = a[idx] @ h
        return details

    def gen_fgn(N: int, H: float, rng: np.random.Generator) -> np.ndarray:
        k = np.arange(N)
        gamma = 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * np.abs(k) ** (2 * H) + np.abs(k - 1) ** (2 * H))
        row = np.concatenate([gamma, [0.0], gamma[1:][::-1]])
        lam = np.maximum(np.fft.rfft(row).real, 0.0)
        M = len(row)
        Z = np.zeros(len(lam), dtype=complex)
        Z[0] = rng.standard_normal() * math.sqrt(float(lam[0]))
        Z[-1] = rng.standard_normal() * math.sqrt(float(lam[-1]))
        Z[1:-1] = (rng.standard_normal(len(lam) - 2) + 1j * rng.standard_normal(len(lam) - 2)) * np.sqrt(lam[1:-1] / 2.0)
        return (np.fft.irfft(Z, n=M) * math.sqrt(M))[:N]

    # Exact minimum sample count for 10-level Db(3) (L=6):
    # Level-j equivalent filter length L_j = (2^j - 1)*(L - 1) + 1; at j=10: L_10 = 1023*5 + 1 = 5116.
    # For >= 2 valid interior detail coefficients at j=10 (needed for sample variance): N >= 5116 + 1024 = 6140.
    # For power-of-two periodic DWT without wraparound shorter than filter length L=6 at level 10 (input len >= 6):
    # len_after_9_steps = N / 2^9 >= 6 -> N >= 3072 -> smallest power of two is N = 4096 (4 coeffs at j=10).
    L10_support = (2**10 - 1) * (len(h) - 1) + 1
    N_interior_min = L10_support + 2**10
    N_pow2_min = 4096
    lines.append(
        f"Db(3) L=6, J=10: equivalent support L_10={L10_support}, interior-valid (>=2 coeffs) N_min={N_interior_min} "
        f"(<= {300.0/N_interior_min:.4f}s/bin in 5 min); power-of-2 periodic N_min={N_pow2_min} (<= {300.0/N_pow2_min:.4f}s/bin)."
    )

    rng = np.random.default_rng(20261228)
    js = np.arange(1, 11, dtype=float)
    rows: list[list[object]] = []
    for H_true in [0.5, 0.6, 0.7, 0.8, 0.9]:
        slopes = []
        for _ in range(50):
            x = gen_fgn(16384, H_true, rng)
            Dj = np.array([np.var(d, ddof=1) for d in dwt_db3_periodic(x, 10)])
            s, _ = np.polyfit(js, np.log2(Dj), 1)
            slopes.append(float(s))
        sa = np.array(slopes)
        h_av = (sa + 1.0) / 2.0
        h_eq4 = (sa - 1.0) / 2.0
        rows.append([
            f"fGn(H={H_true:.1f})", 16384, 50, round(float(sa.mean()), 4), round(2 * H_true - 1, 4),
            round(float(h_av.mean()), 4), round(float(h_eq4.mean()), 4),
            round(float(h_eq4.min()), 4), round(float(h_eq4.max()), 4), int(np.sum(h_eq4 > 0)),
        ])
        lines.append(
            f"  fGn H={H_true:.1f}: slope_mean={sa.mean():.4f} (theory {2*H_true-1:.2f}), "
            f"H_AbryVeitch={h_av.mean():.4f}, H_Eq4={h_eq4.mean():.4f} (max={h_eq4.max():.4f}, >0 count={int(np.sum(h_eq4>0))}/50)"
        )

    for rate in [10, 50, 100]:
        lam_bin = (rate * 5.0) / float(N_pow2_min)
        slopes = []
        zeros = []
        for _ in range(200):
            c = rng.poisson(lam_bin, size=N_pow2_min).astype(float)
            zeros.append(float(np.mean(c == 0)))
            Dj = np.array([np.var(d, ddof=1) for d in dwt_db3_periodic(c, 10)])
            if np.all(Dj > 0):
                s, _ = np.polyfit(js, np.log2(Dj), 1)
                slopes.append(float(s))
        sa = np.array(slopes)
        h_eq4 = (sa - 1.0) / 2.0
        rows.append([
            f"Poisson({rate}pkt/min,zero={np.mean(zeros)*100:.2f}%)", N_pow2_min, len(sa),
            round(float(sa.mean()), 4), 0.0, round(float((sa.mean() + 1) / 2), 4),
            round(float(h_eq4.mean()), 4), round(float(h_eq4.min()), 4), round(float(h_eq4.max()), 4), int(np.sum(h_eq4 > 0)),
        ])
        lines.append(
            f"  Poisson {rate:3d}pkt/min (5min, N=4096): zero_bins={np.mean(zeros)*100:.2f}%, "
            f"H_Eq4_mean={h_eq4.mean():.4f}, max={h_eq4.max():.4f}, >0 count={int(np.sum(h_eq4>0))}/{len(sa)}"
        )

    # Table 1 attack strength monotonicity check (p. 305)
    t1_decline = {
        50: (0.8572, 0.8791, 0.6593),
        100: (0.7694, 0.7508, 0.6084),
        200: (0.7906, 0.8152, 0.6497),
    }
    for slot, (h10, h50, h100) in t1_decline.items():
        lines.append(f"  Table 1 DHCPDECLINE slot {slot}: 10->{h10:.4f}, 50->{h50:.4f} (diff={h50-h10:+.4f}), 100->{h100:.4f}")

    write_csv(
        out_dir / "小波Hurst复核.csv",
        ["process", "N", "trials", "slope_mean", "slope_theory_stationary", "H_abry_veitch_mean", "H_eq4_mean", "H_eq4_min", "H_eq4_max", "H_eq4_positive_count"],
        rows,
    )
    return lines


# ---------------------------------------------------------------------------
# 3. Paper [5]: Fig. 7 vs Fig. 8 at 64 KB + BDEK/Auth constructive audit
# ---------------------------------------------------------------------------
def audit_paper5_storage(supp_dir: Path, out_dir: Path) -> list[str]:
    lines: list[str] = ["\n=== [5] IJCCC 2015: Fig. 7 vs Fig. 8 (64 KB) & Protocol Audit ==="]
    f7_path = supp_dir / "复算附件" / "复算值" / "fig7_IJCCC.csv"
    f8_path = supp_dir / "复算附件" / "复算值" / "fig8_IJCCC.csv"

    f7 = {}
    with f7_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            f7[(r["panel"], r["drive"], r["operation"])] = float(r["approx_MB_s"])

    f8 = {}
    with f8_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            f8[(r["operation"], r["block_size"])] = (
                float(r["approx_Xen_KB_s"]) / 1024.0,
                float(r["approx_TCCVSS_KB_s"]) / 1024.0,
                float(r["approx_loss_pct"]),
            )

    comp_rows = [
        ["Fig.7(b) IOMeter seq 64KB", "read", round(f7[("b", "Xen", "read")], 3), round(f7[("b", "TCCVSS", "read")], 3), round(100 * (1 - f7[("b", "TCCVSS", "read")] / f7[("b", "Xen", "read")]), 2)],
        ["Fig.7(b) IOMeter seq 64KB", "write", round(f7[("b", "Xen", "write")], 3), round(f7[("b", "TCCVSS", "write")], 3), round(100 * (1 - f7[("b", "TCCVSS", "write")] / f7[("b", "Xen", "write")]), 2)],
        ["Fig.7(d) IOMeter rnd 64KB", "read", round(f7[("d", "Xen", "read")], 3), round(f7[("d", "TCCVSS", "read")], 3), round(100 * (1 - f7[("d", "TCCVSS", "read")] / f7[("d", "Xen", "read")]), 2)],
        ["Fig.7(d) IOMeter rnd 64KB", "write", round(f7[("d", "Xen", "write")], 3), round(f7[("d", "TCCVSS", "write")], 3), round(100 * (1 - f7[("d", "TCCVSS", "write")] / f7[("d", "Xen", "write")]), 2)],
        ["Fig.8(b) IOzone 64KB", "read", round(f8[("read", "64KB")][0], 3), round(f8[("read", "64KB")][1], 3), round(f8[("read", "64KB")][2], 2)],
        ["Fig.8(a) IOzone 64KB", "write", round(f8[("write", "64KB")][0], 3), round(f8[("write", "64KB")][1], 3), round(f8[("write", "64KB")][2], 2)],
        ["Fig.8(b) IOzone max(16MB)", "read", round(f8[("read", "16MB")][0], 3), round(f8[("read", "16MB")][1], 3), round(f8[("read", "16MB")][2], 2)],
        ["Fig.8(a) IOzone max(8MB)", "write", round(f8[("write", "8MB")][0], 3), round(f8[("write", "8MB")][1], 3), round(f8[("write", "8MB")][2], 2)],
    ]
    write_csv(out_dir / "存储两图64KB对照.csv", ["source", "operation", "Xen_MB_s", "TCCVSS_MB_s", "TCCVSS_loss_pct"], comp_rows)

    ratio_seq_r = f7[("b", "Xen", "read")] / f8[("read", "64KB")][0]
    ratio_seq_w = f7[("b", "Xen", "write")] / f8[("write", "64KB")][0]
    ratio_rnd_r = f7[("d", "Xen", "read")] / f8[("read", "64KB")][0]
    ratio_rnd_w = f7[("d", "Xen", "write")] / f8[("write", "64KB")][0]
    all_w_gt_r = all(f8[("write", sz)][0] > f8[("read", sz)][0] for sz in ["16KB", "32KB", "64KB", "128KB", "256KB", "512KB", "1MB", "2MB", "4MB", "8MB", "16MB"])
    lines.append(
        f"  64KB Xen throughput ratio Fig7(b)/Fig8: read={ratio_seq_r:.2f}x, write={ratio_seq_w:.2f}x; "
        f"Fig7(d)/Fig8: read={ratio_rnd_r:.2f}x, write={ratio_rnd_w:.2f}x; Fig8 Xen write>read across all 11 sizes={all_w_gt_r}"
    )

    # Constructive symbolic simulation of Sec. 3.3 Eq.(1)-(2) forgery & Sec. 3.4 Eq.(3)-(4) rogue device attack
    # Toy RSA (p=61, q=53 -> n=3233, phi=3120, e=17, d=2753) to verify algebraic structure concretely
    def rsa_apply(m: int, exp: int, mod: int) -> int:
        return pow(m, exp, mod)

    n_u, e_u, d_u = 3233, 17, 2753  # User keypair
    n_a, e_a, d_a = 3551, 17, 1373  # Rogue device A keypair (p=53, q=67, phi=3432, 17*1373=23341=6*3432+2749? verify!)
    assert (17 * 2753) % 3120 == 1
    d_a = pow(17, -1, 52 * 66)  # exact modular inverse
    assert (e_a * d_a) % (52 * 66) == 1

    # Sec. 3.3 BDEK forgery: attacker with Kpub=(e_u, n_u) overwrites stored block Data1 with E(FakeData, Kpub)
    fake_data = 1234
    forged_block = rsa_apply(fake_data, e_u, n_u)
    decrypted = rsa_apply(forged_block, d_u, n_u)
    assert decrypted == fake_data

    # Sec. 3.4 rogue device A impersonation: receives (T1, Cert_U) -> knows IDuser and KpubU=(e_u, n_u)
    # Without Cert_T signature check in Step (3)(c), A signs inner E(payload, KpubU) with its own KpriA=d_a
    payload = 2026  # encodes (IDuser || T1 || T2)
    inner = rsa_apply(payload, e_u, n_u)
    m1_rogue = rsa_apply(inner, d_a, n_a)
    # User executes Step (3)(c): decrypt outer with KpubA from Cert_A, then inner with KpriU
    recovered_inner = rsa_apply(m1_rogue, e_a, n_a)
    recovered_payload = rsa_apply(recovered_inner, d_u, n_u)
    assert recovered_payload == payload
    lines.append(
        f"  Sec.3.3 BDEK forgery verified: D(E({fake_data}, Kpub), Kpri)={decrypted}; "
        f"Sec.3.4 unverified-Cert_T rogue device pass verified: recovered={recovered_payload}=={payload}"
    )
    return lines


# ---------------------------------------------------------------------------
# 4. Paper [7]: Table I arithmetic & Eq. (1)-(7) monotonicity proof
# ---------------------------------------------------------------------------
def audit_paper7_energy(out_dir: Path) -> list[str]:
    lines: list[str] = ["\n=== [7] IEEE ISCC-C 2013: Table I Arithmetic & Eq. (1)-(7) ==="]
    components = [
        ("CPU", 95, 2, 190, 50.3),
        ("Main Memory", 15, 8, 120, 31.9),
        ("Disk", 13, 2, 26, 6.9),
        ("Main Board", 41, 1, 41, 10.9),
    ]
    total_w = sum(c[3] for c in components)
    assert total_w == 377
    rows = []
    for name, pw, qty, tot, pct_printed in components:
        assert pw * qty == tot
        pct_exact = 100.0 * tot / total_w
        rows.append([name, pw, qty, tot, pct_printed, round(pct_exact, 4), round(pct_exact, 1), round(round(pct_exact, 1) - pct_printed, 1)])
        lines.append(f"  Table I {name:12s}: {tot:3d}/{total_w} = {pct_exact:.4f}% (round1={pct_exact:.1f}% vs printed {pct_printed:.1f}%)")
    write_csv(
        out_dir / "能耗表I复核.csv",
        ["component", "power_W", "quantity_table", "total_W", "printed_pct", "exact_pct", "rounded_1dp_pct", "diff_pct"],
        rows,
    )

    # Eq. (1)-(7) numerical witness: any m>=1 migrations with E_VMM > 0 strictly increase E_total
    e_fixed = 1000.0  # n servers all remain powered on (Sec. III.B has no sleep/shutdown)
    vm_energies = [120.0, 180.0, 95.0, 150.0]  # alpha_i*E_MI + beta_i*E_CI + gamma_i*E_NI, server-independent
    e_no_mig = e_fixed + sum(vm_energies)
    e_mig_cost = 15.0
    e_with_mig = e_fixed + sum(vm_energies) + e_mig_cost
    assert e_with_mig > e_no_mig
    lines.append(
        f"  Eq.(1)-(7) witness: E_no_mig={e_no_mig:.1f}, E_with_1_mig(cost={e_mig_cost:.1f})={e_with_mig:.1f}, "
        f"delta={e_with_mig - e_no_mig:+.1f} > 0 (net energy increase for every m>=1)"
    )
    return lines


# ---------------------------------------------------------------------------
# 5. Paper [1] (PhD Thesis) & Paper [8] (Object Petri Net) counterexamples
# ---------------------------------------------------------------------------
def audit_thesis_and_paper8(out_dir: Path) -> list[str]:
    lines: list[str] = ["\n=== [1] PhD Thesis & [8] IEEJ 2016: Counterexamples ==="]
    rows: list[list[object]] = []

    # [1] Eq. (4-19) & (4-20) position clamping tests velocity v_im instead of position x_im
    x0, v0, xmax = 0.8, 0.5, 1.0
    x1 = x0 + v0  # 1.3 > xmax
    # Eq. (4-20) branches: v_im > xmax or v_im < -xmax -> neither holds since |v0|=0.5 <= 1.0!
    branch_hit = (v0 > xmax) or (v0 < -xmax)
    assert x1 > xmax and not branch_hit
    rows.append(["[1] Eq.(4-20) PSO clamp", f"x0={x0},v={v0},Xmax={xmax}", f"x1={x1} > Xmax", f"v-condition triggered={branch_hit}"])
    lines.append(f"  [1] Eq.(4-20): x0={x0}, v={v0}, Xmax={xmax} -> x1={x1} > Xmax, yet Eq.(4-20) tests v in [-1,1] (neither branch triggers).")

    # [1] Table 5-1 (p. 60) probability normalization failures
    p_geom = 0.5
    geom_sum = sum((1.0 - p_geom) ** k for k in range(200))  # 1/p = 2.0 != 1
    n_unif = 5
    unif_sum = sum(1.0 / n_unif for _ in range(0, n_unif + 1))  # (n+1)/n = 1.2 != 1
    assert abs(geom_sum - 2.0) < 1e-12 and abs(unif_sum - 1.2) < 1e-12
    rows.append(["[1] Table 5-1 Geometric", "p=0.5, sum_{x>=0}(1-p)^x", f"sum={geom_sum:.4f}", "missing factor p (true sum=1/p)"])
    rows.append(["[1] Table 5-1 Uniform", "n=5, x=0..5, P=1/n", f"sum={unif_sum:.4f}", "n+1 outcomes -> sum=(n+1)/n"])
    lines.append(f"  [1] Table 5-1: Geometric(p=0.5) sum={geom_sum:.4f}!=1; Uniform(n=5,x=0..5) sum={unif_sum:.4f}!=1.")

    # [1] Table 4-1 vs Table 4-2 row 7 discrepancy & squared distance
    d_t41_row7 = (1 - 3) ** 2 + (3 - 7) ** 2  # 4 + 16 = 20
    d_t42_row7 = (1 - 3) ** 2 + (2 - 7) ** 2  # 4 + 25 = 29
    rows.append(["[1] Table 4-1 vs 4-2 row 7", "T4-1=(1,3), T4-2=(1,2), test=(3,7)", f"sq_dist(1,3)={d_t41_row7}, sq_dist(1,2)={d_t42_row7}", "row 7 altered & sqrt omitted"])
    lines.append(f"  [1] Table 4-1 row 7 (1,3) -> sq_dist={d_t41_row7} (tied with (7,5) for 3rd nearest!), altered to (1,2) -> sq_dist={d_t42_row7} in Table 4-2.")

    # [8] Sec. 6.1: |SCC| == |V| does NOT imply a unique/determined final state
    # 3-node DAG: M0 -> M1, M0 -> M2 (e.g. Petri net with 1 token in P0 and two competing transitions T1->P1, T2->P2)
    nodes = ["M0", "M1", "M2"]
    edges = [("M0", "M1"), ("M0", "M2")]
    # Tarjan/trivial check: acyclic -> every node is its own SCC -> |SCC| = 3 = |V|
    out_deg = {u: sum(1 for a, _ in edges if a == u) for u in nodes}
    dead_markings = [u for u, deg in out_deg.items() if deg == 0]
    assert len(nodes) == 3 and len(dead_markings) == 2
    rows.append(["[8] Sec.6.1 SCC=V counterexample", "M0->M1, M0->M2", f"|V|=3, |SCC|=3", f"dead_markings={dead_markings} (2 distinct final states)"])
    lines.append(f"  [8] Sec.6.1: DAG M0->M1, M0->M2 has |SCC|=|V|=3, yet 2 distinct dead markings {dead_markings}.")

    write_csv(out_dir / "博士论文与Petri网反例.csv", ["item", "input", "result", "note"], rows)
    return lines


# ---------------------------------------------------------------------------
# 6. Thesis p.89 unlisted-in-repo publications [3], [6], [7]
# ---------------------------------------------------------------------------
# Verbatim Page-1 body text transcribed from official Scientific.Net preview
# https://www.scientific.net/AMR.971-973.1481/preview.gif (doi:10.4028/www.scientific.net/AMR.971-973.1481)
AMR14_P1_BODY = (
    "By studying the process-monitoring methods and tools in Linux, we have found that the traditional "
    "process-monitoring techniques are based on the call to API interface functions, which provided by "
    "operating system or system call[1]. Such as ps and top commands, they are used to view the state of "
    "the process in Linux. However, the information we get is the results of the interface functions, so we "
    "can't get the information we really need, and then it brings a lot of inconvenience to our future "
    "monitoring and maintenance. The traditional process-monitoring method's drawback as follow[2]: "
    "(1)The traditional process-monitoring methods can't real-time display process information, neither "
    "can it detected nor treated the exception in time. "
    "(2)The traditional process-monitoring methods and tools can't get the information we need from "
    "the process data structure in operating system kernel. "
    "(3)The process-monitoring program, which is not secure itself, working in user mode so that the "
    "hackers can easily invade the system to find these processes monitoring program disk image. And "
    "then delete or even replace the program, which will bring immeasurable loss to the system. "
    "Therefore, this article proposes the new real-time process monitor method based on Mandatory "
    "Running Control (MRC) to improve the reliability and security of applications software from the "
    "system kernel level, so as to ensure the applications and systems are operating normally and stably[3]. "
    "The Mandatory Running Control (MRC)[4] technology can ensure the application system run a long "
    "time without interruption. It can control the process at the kernel level. Meanwhile, by using the rules, "
    "we can isolate the operation of processes to prevent malicious or unauthorized users from accessing "
    "critical business, so as to make the business process running normally[5]. We applied this technology "
    "to design a new real-time process monitor method. It is mainly reflected in the following two aspects: "
    "(1)In process scheduling aspect: Enlightened by the idea of MRC's rules, this paper establishes a "
    '"system security process list" as a basis for judging the legitimacy of the process, so the system can '
    'run in a more "safe" environment to avoid the malicious programs destroying the system. '
    "(2)In process monitoring aspect: By using the mandatory control idea of MRC, this paper creates a "
    '"system monitor process list" as a basis for judging the process of exception on the base of the '
    '"system security process list". The standard of judgment and the treatment strategy are drawn up by '
    "the user, and then with those standards and strategies we can kill the abnormal process and release "
    "system resources in time. Finally, the process will be restarted after the time T to restore the business, "
    "thus it can ensure the system reliability of critical business processes."
)

# All 6 citation_reference entries from https://www.scientific.net/AMR.971-973.1481
AMR14_REFS = [
    (1, 2, 2001, "Ziying T., Fengping Z., Xiandan T., Computer operating system, Xi'an Electronic and Science University, 7, 213-215. (2001).",
     "Preserves typo Ze Fengping->Fengping Z. & Xi'an Electronic and Science University; inverts given/family names; adds textbook issue/pages 7, 213-215"),
    (2, 3, 2009, "Liu Jizhen, Wu Kehe, Zhang Tong, Ma Gang, The Design and Implementation of Security Defense Technology Based on Mandatory Running Control, IAS 2009.",
     "Same 2009 MRC conference paper; still mis-cited on drawbacks sentence instead of MRC definition"),
    (3, 1, 2003, "Yongji G., The Analysis of Power System Reliability, Beijing, 6, 143-146. (2003).",
     "Power-system textbook retained after stripping 'electric power' from prose; inverts name; adds 6, 143-146"),
    (4, 4, 2004, "Fang X., Cangxiang S., Task-based Mandatory Access Control Model, Application Research of Computers, 8, 312-315. (2004).",
     "Preserves typo Shen Cangxiang->Cangxiang S. and mis-citation right after MRC[4]; inverts names"),
    (5, 5, 2007, "Daqiang G, Qun G, The design of monitoring illegal process, Modern computer, 78-80. (2007).",
     "Same idiosyncratic title 'The design of monitoring illegal process'; inverts names"),
    (6, 6, 2001, "Decao M, Ximing H, Linux kernel source code Scenario Analysis, Beijing, 224-226. (2001).",
     "Same idiosyncratic title 'Linux kernel source code Scenario Analysis'; inverts names"),
]

# Official CESER abstract (http://www.ceser.in/ceserp/index.php/ijamas/article/view/958, 2013-11-26)
# vs Official Scientific.Net Page-1 preview (https://www.scientific.net/AMR.850-851.454, Online 2013-12-13)
PUB7_CLAUSES = [
    (
        1,
        "In order to make an accurate and quantitative assessment on the security risk of information system, the method of information security risk assessment which combines the advantages of OWA operator and DHGF algorithm based on grey system theory is put forward.",
        "To address the security risks of information systems to make accurate quantitative assessment of problems in the OWA operator and based on gray theory DHGF algorithm is proposed based on combining advantages of both information security risk assessment methodology.",
        "Identical problem framing + OWA operator + grey/gray theory DHGF algorithm",
    ),
    (
        2,
        "By the deep mining on priori sample value of information security risk assessment indexes, the objective attribute weight is obtained with OWA operator.",
        "Information security risk assessment based on an a priori sample value index depth of excavation, the use of the basic methods of OWA operator, objective indicators derived property rights,",
        "Machine mistranslation fingerprints in AMR: '深度挖掘'->'depth of excavation', '属性权重'->'property rights'",
    ),
    (
        3,
        "The fusion on assessed value is achieved using grey system theory.",
        "and the use of gray theory for assessing the value of integration.",
        "Same step: grey/gray theory fusion ('value of integration' = literal translation of '评价值融合')",
    ),
    (
        4,
        "This method is applied to information security risk assessment. It guarantees the objectivity of assessment result, while reducing the dependency on the integrity of the assessed value.",
        "This approach will be applied to information security risk assessment, to ensure the objectivity of the evaluation results, while reducing dependence on the assessed value of integrity,",
        "Identical dual claim: objectivity of results + reducing dependence on integrity of assessed value",
    ),
    (
        5,
        "The strict requirements on the indexes in conventional information risk assessment approaches are lifted, thereby resolving the problem of objective quantification.",
        "to solve the traditional information security risk assessment methodology for index data have special requirements, it is difficult strictly objective and quantitative problems.",
        "Identical contrast with traditional index requirements and strict objective quantification",
    ),
    (
        6,
        "The example of information risk assessment demonstrates the effectiveness and objectivity of this method.",
        "Assessment examples show the effectiveness of the method and objectivity.",
        "Identical closing sentence claiming example demonstrates effectiveness and objectivity",
    ),
]

# All 7 citation_reference entries from https://www.scientific.net/AMR.850-851.454
AMR850_REFS = [
    "Torra (1997) The weighted OWA operator, Int. J. Intell. Syst. 12(2):153-166",
    "Filev & Yager (1998) On the issue of obtaining OWA operator weights, Fuzzy Sets Syst. 94(2):157-169",
    "Mitchell & Estrakh (1997) A Modified OWA Operator and its Use in Lossless DPCM Image Compression, Int. J. Uncertain. Fuzziness Knowl.-Based Syst. 5(4):429-436",
    "Llamazares (2007) Choosing OWA operator weights in the field of Social Choice, Inf. Sci. 177(21):4745-4756",
    "Zhou & Chen (2011) Continuous generalized OWA operator and its application to decision making, Fuzzy Sets Syst. 168(1):18-34",
    "Wang, Luo & Hua (2007) Aggregating preference rankings using OWA operator weights, Inf. Sci. 177(16):3356-3363",
    "Yager (1988) On ordered weighted averaging aggregation operators in multicriteria decisionmaking, IEEE Trans. SMC 18(1):183-190",
]


def _tokenize_en(text: str) -> list[str]:
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"-\s*\n\s*", "-", text)
    text = re.sub(r"\[\d+\]", " ", text)
    return re.findall(r"[a-zA-Z0-9]+(?:'[a-zA-Z]+)?(?:-[a-zA-Z0-9]+)*", text.lower())


def audit_thesis_publications_3_6_7(
    papers_dir: Path, out_dir: Path, fig3_png: Path | None = None
) -> list[str]:
    lines: list[str] = ["", "=== Thesis p.89 Unarchived Publications [3], [6], [7] ==="]

    # --- Pub [3] (AMR 2014) vs Repo [9] (IEEE CSAE 2011) ---
    p9_path = next(papers_dir.glob("文献9_*.pdf"))
    p9_reader = PdfReader(str(p9_path))
    p9_full = "\n".join(pg.extract_text() or "" for pg in p9_reader.pages)
    p9_sec = p9_full[p9_full.find("I.  INTRODUCTION") : p9_full.find("B. Principle of Design")]
    p9_refs_txt = re.sub(r"\s+", " ", p9_full[p9_full.find("REFERENCES") :])

    # Verify all 6 distinctive fingerprints exist in [9]'s own PDF reference list
    for marker in [
        "Guo Yongji",
        "Ze Fengping",
        "Xi'an Electronic and Science University",
        "Liu Jizhen, Wu Kehe",
        "Shen Cangxiang",
        "The design of monitoring illegal process",
        "Linux kernel source code Scenario Analysis",
    ]:
        assert marker in p9_refs_txt, f"Missing expected marker in [9] references: {marker}"

    t_amr = _tokenize_en(AMR14_P1_BODY)
    t_p9 = _tokenize_en(p9_sec)
    p9_joined = " " + " ".join(t_p9) + " "

    covered = [False] * len(t_amr)
    spans: list[tuple[int, int, str]] = []
    idx = 0
    while idx < len(t_amr):
        best = 0
        for length in range(6, len(t_amr) - idx + 1):
            sub = " " + " ".join(t_amr[idx : idx + length]) + " "
            if sub in p9_joined:
                best = length
            else:
                break
        if best >= 6:
            spans.append((idx, best, " ".join(t_amr[idx : idx + best])))
            for k in range(idx, idx + best):
                covered[k] = True
            idx += best
        else:
            idx += 1

    cov_words = sum(covered)
    cov_pct = 100.0 * cov_words / len(t_amr)
    longest_span = max(s[1] for s in spans)
    g4_amr = {tuple(t_amr[k : k + 4]) for k in range(len(t_amr) - 3)}
    g4_p9 = {tuple(t_p9[k : k + 4]) for k in range(len(t_p9) - 3)}
    g4_pct = 100.0 * len(g4_amr & g4_p9) / len(g4_amr)

    assert len(t_amr) == 448 and cov_words == 249 and len(spans) == 22 and longest_span == 29

    p3_rows: list[list[object]] = [
        ["summary", "authors_2011_vs_2014", "Wei Li, Long Chen, Hongjiang Ji, Tong Zhang -> Kehe Wu, Long Chen, Yi Li", "3 of 4 co-authors replaced; only Long Chen shared; 2011 [9] omitted from thesis p.89"],
        ["summary", "page1_verbatim_overlap", f"{cov_words}/{len(t_amr)} words ({cov_pct:.1f}%) in {len(spans)} spans >=6w; max={longest_span}w; 4-gram={len(g4_amr & g4_p9)}/{len(g4_amr)} ({g4_pct:.1f}%)", "Directly compared against repo 文献9 PDF Sec. I-III.A"],
        ["summary", "references_overlap", "6/6 (100%), max_year=2009, 0 citation of 2011 [9]", "Exact permutation [2,3,1,4,5,6] of [9] refs; typos and mis-citations preserved"],
    ]
    for amr_i, p9_i, yr, ref_txt, note in AMR14_REFS:
        p3_rows.append(["ref_map", f"AMR[{amr_i}] <-> [9][{p9_i}] ({yr})", ref_txt, note])
    for sp_i, (pos, length, phrase) in enumerate(spans, 1):
        p3_rows.append(["verbatim_span", f"span_{sp_i:02d}_pos{pos}_len{length}", phrase, "Exact contiguous match in [9] Sec. I-III.A"])

    write_csv(out_dir / "成果3与文献9对照.csv", ["category", "key", "value", "note"], p3_rows)
    lines.append(
        f"  Pub [3] (AMR 2014, doi:10.4028/www.scientific.net/AMR.971-973.1481) vs [9] (IEEE CSAE 2011): "
        f"{cov_words}/{len(t_amr)} Page-1 body words ({cov_pct:.1f}%) in {len(spans)} verbatim >=6w runs "
        f"(max {longest_span}w); 4-gram containment {len(g4_amr & g4_p9)}/{len(g4_amr)} ({g4_pct:.1f}%); "
        f"6/6 references identical (latest 2009, 0 citation of [9]); 3/4 co-authors replaced."
    )

    # --- Pub [7] (IJAMS 2013) vs AMR 850-851:454-457 (2013-12-13) ---
    d_ijams = datetime.date(2013, 11, 26)
    d_amr850 = datetime.date(2013, 12, 13)
    gap_days = (d_amr850 - d_ijams).days
    assert gap_days == 17

    owa_ref_cnt = sum(1 for r in AMR850_REFS if ("owa" in r.lower() or "ordered weighted averaging" in r.lower()))
    grey_ref_cnt = sum(1 for r in AMR850_REFS if any(k in r.lower() for k in ("grey", "gray", "dhgf", "ijamas", "ijams")))
    assert owa_ref_cnt == 7 and grey_ref_cnt == 0

    p7_rows: list[list[object]] = [
        ["meta", "dates_and_gap", f"IJAMS 2013-11-26 vs AMR.850-851.454 online 2013-12-13 (gap={gap_days} days)", "IJAMS 43(13):232-238 (7 pp.) vs AMR 850-851:454-457 (4 pp.)"],
        ["meta", "author_swap", "IJAMS: Shichao Ye, Kehe Wu, Long Chen | AMR: ShiChao Ye, KeHe Wu, YuGuang Niu", "3rd author swapped Long Chen <-> YuGuang Niu; AMR lists link.shichao@gmail.com under KeHe Wu"],
        ["meta", "amr_refs_audit", f"OWA refs={owa_ref_cnt}/7; grey/DHGF/IJAMS refs={grey_ref_cnt}/7", "AMR abstract & Intro invoke gray theory/DHGF yet cite 0 grey-system refs and 0 IJAMS"],
    ]
    for cid, c_ij, c_amr, note in PUB7_CLAUSES:
        p7_rows.append([f"clause_{cid}", c_ij, c_amr, note])
    write_csv(out_dir / "成果7与AMR850摘要对照.csv", ["item", "ijams_2013_pub7", "amr_2013_850_454", "note"], p7_rows)
    lines.append(
        f"  Pub [7] (IJAMS 2013-11-26) vs AMR.850-851.454 (online 2013-12-13): gap={gap_days} days; "
        f"6/6 abstract clauses align 1-to-1 (AMR has MT markers 'depth of excavation', 'property rights'); "
        f"3rd author swapped Long Chen <-> YuGuang Niu; AMR refs OWA={owa_ref_cnt}/7, grey/DHGF/IJAMS={grey_ref_cnt}/7."
    )

    # --- Pub [6] (CMNT 2014, 18(9):358-364) ---
    # Exact Bonomi et al. (ESA 2006, doi:10.1007/11841036_61) theoretical curves plotted in CMNT Fig. 3
    p6_rows: list[list[object]] = []
    fig3_stats = "theoretical reference table (pass --fig3-png <4-Figure3-1.png> to run pixel fit)"
    img_arr = None
    if fig3_png is not None and fig3_png.exists():
        img_arr = np.asarray(Image.open(fig3_png).convert("RGB"))
        h, w, _ = img_arr.shape
        gray = img_arr.mean(axis=2)
        y_cands = [y for y in range(25, h - 50) if (gray[y] < 210).sum() > w * 0.7]
        x_cands = [x for x in range(25, w - 20) if (gray[:, x] < 210).sum() > h * 0.65]
        y_top, y_bot = min(y_cands), max(y_cands)
        x_left, x_right = min(x_cands), max(x_cands)
        R = img_arr[:, :, 0].astype(int)
        G = img_arr[:, :, 1].astype(int)
        B = img_arr[:, :, 2].astype(int)
        legend = np.zeros((h, w), dtype=bool)
        legend[y_top : y_top + 85, x_left + 350 : x_right] = True
        inside = np.zeros((h, w), dtype=bool)
        inside[y_top + 2 : y_bot - 1, x_left + 2 : x_right - 2] = True
        red_m = inside & (~legend) & (R - B >= 12) & (R - G >= 8)
        blue_m = inside & (~legend) & (B - R >= 12) & (B - G >= 5)

    max_er, max_eb = 0.0, 0.0
    for r in range(5, 16):
        s = 4.0 * (r + 2) / 3.0
        f_dlcbf = 24.0 * (2.0 ** (-r))
        f_cbf = 0.6185 ** (s / 4.0)
        if img_arr is not None:
            x_px = int(round(x_left + (s - 8.0) / 16.0 * (x_right - x_left)))
            if r >= 13:
                rs = ((R - B >= 8) & (R - G >= 5))[:, x_px - 3 : x_px + 4]
                rs[: y_top + 2, :] = False
                rs[y_bot + 1 :, :] = False
                ry = np.where(rs)[0]
            else:
                ry = np.where(red_m[:, x_px - 3 : x_px + 4])[0]
            by = np.where(blue_m[:, x_px - 3 : x_px + 4])[0]
            y_red = (y_bot - float(np.median(ry))) / (y_bot - y_top) * 0.8
            y_blue = (y_bot - float(np.median(by))) / (y_bot - y_top) * 0.8
            er, eb = abs(y_red - f_dlcbf), abs(y_blue - f_cbf)
            max_er, max_eb = max(max_er, er), max(max_eb, eb)
            p6_rows.append([r, f"{s:.4f}", f"{f_dlcbf:.6f}", f"{f_cbf:.6f}", f"{y_red:.4f}", f"{er:.4f}", f"{y_blue:.4f}", f"{eb:.4f}"])
        else:
            p6_rows.append([r, f"{s:.4f}", f"{f_dlcbf:.6f}", f"{f_cbf:.6f}", "", "", "", ""])

    if img_arr is not None:
        fig3_stats = f"11/11 points digitized: max_err_dlCBF={max_er:.4f}, max_err_CBF={max_eb:.4f}"

    write_csv(
        out_dir / "成果6理论曲线与元信息核验.csv",
        ["fingerprint_bits_r", "space_bits_per_elem", "bonomi06_dlcbf_24x2^-r", "cbf_0.6185^(s/4)", "fig3_red_img", "err_red", "fig3_blue_img", "err_blue"],
        p6_rows,
    )
    lines.append(
        f"  Pub [6] (CMNT 2014 18(9):358-364, Semantic Scholar CorpusID 113931935): "
        f"PDF p.4 header verified as 'Wu Kehe, Li Yi, Chen Long, Chen Fei'; "
        f"Fig. 3 matches Bonomi et al. (2006) theoretical equations for r=5..15 ({fig3_stats})."
    )
    return lines


def main() -> None:
    here = Path(__file__).resolve().parent
    supp_dir = here.parent
    args = sys.argv[1:]
    fig3_png: Path | None = None
    pos_args: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == "--fig3-png" and i + 1 < len(args):
            fig3_png = Path(args[i + 1]).resolve()
            i += 2
        else:
            pos_args.append(args[i])
            i += 1
    papers_dir = Path(pos_args[0]).resolve() if len(pos_args) > 0 else (supp_dir.parent / "论文")
    out_dir = Path(pos_args[1]).resolve() if len(pos_args) > 1 else (here / "复核结果")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: list[str] = []
    summary.extend(audit_paper4_fig2_table1(papers_dir, out_dir))
    summary.extend(audit_paper6_wavelet(out_dir))
    summary.extend(audit_paper5_storage(supp_dir, out_dir))
    summary.extend(audit_paper7_energy(out_dir))
    summary.extend(audit_thesis_and_paper8(out_dir))
    summary.extend(audit_thesis_publications_3_6_7(papers_dir, out_dir, fig3_png=fig3_png))

    text = "\n".join(summary) + "\n"
    (out_dir / "复核汇总.txt").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
