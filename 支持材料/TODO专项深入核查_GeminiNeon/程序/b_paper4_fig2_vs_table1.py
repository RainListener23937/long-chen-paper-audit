"""任务 B：文献 [4] 图 2（777x609 原嵌图）高精度全 16 档标定、表 1 配置差额与比例矛盾核验。

用法（从仓库根目录执行）：
    python -B 支持材料/TODO专项深入核查_GeminiNeon/程序/b_paper4_fig2_vs_table1.py .
"""
from pathlib import Path
import sys
import numpy as np
from pypdf import PdfReader


def resolve_repo() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1]).resolve()
    return Path(__file__).resolve().parents[3]


def measure_marker_2d(sig_img: np.ndarray, xc: float, y_approx: float, kind: str):
    H_img, W_img = sig_img.shape
    c0 = max(0, int(round(xc)) - 5)
    c1 = min(W_img - 1, int(round(xc)) + 5)
    r0 = max(0, int(round(y_approx)) - 14)
    r1 = min(H_img - 1, int(round(y_approx)) + 14)
    patch = sig_img[r0:r1 + 1, c0:c1 + 1]
    yy, xx = np.mgrid[r0:r1 + 1, c0:c1 + 1]
    dx = xx - xc
    y_grid = np.arange(y_approx - 6.0, y_approx + 6.01, 0.05)
    best_sc = -1e18
    best_y = float('nan')
    for yc in y_grid:
        dy = yy - yc
        r = np.hypot(dx, dy)
        if kind == 'o':
            tpl = np.exp(-((r - 4.1) / 0.85) ** 2) - 0.5 * np.exp(-(r / 2.2) ** 2)
        else:
            d1 = np.abs(dx - dy) / np.sqrt(2.0)
            d2 = np.abs(dx + dy) / np.sqrt(2.0)
            mask = (np.abs(dx) <= 3.8) & (np.abs(dy) <= 3.8)
            tpl = np.where(mask, np.maximum(np.exp(-(d1 / 0.75) ** 2), np.exp(-(d2 / 0.75) ** 2)), 0.0)
            tpl = tpl - tpl.mean()
        sc = float((patch * tpl).sum())
        if sc > best_sc:
            best_sc = sc
            best_y = float(yc)
    return best_y, best_sc


def main():
    repo = resolve_repo()
    pdf_path = repo / '论文与专利/文献4_Wu_Li等_2015_AppliedSciences_OPC_UA_Whirlpool哈希.pdf'
    reader = PdfReader(pdf_path)
    img_obj = list(reader.pages[4].images)[0]
    im = img_obj.image.convert('RGB')
    arr = np.asarray(im, dtype=np.float64)
    H_img, W_img, _ = arr.shape
    assert (W_img, H_img) == (777, 609), f'Unexpected image size: {W_img}x{H_img}'

    gray = arr.mean(axis=2)
    top_row, bot_row = 14, 551
    left_col, right_col = 53, 736

    print('========================================================================')
    print(f'B-1. 文献 [4] 第 449 页图 2 原嵌图 ({img_obj.name}, {W_img}x{H_img}) 纵轴标定')
    print('========================================================================')
    y_tick_c = None
    for side, c0, c1 in [('左侧刻度', left_col + 2, left_col + 7), ('右侧刻度', right_col - 6, right_col - 1)]:
        prof = (gray[top_row:bot_row + 1, c0:c1] < 180).mean(axis=1)
        ticks = []
        i = 0
        while i < len(prof):
            if prof[i] > 0.5:
                j = i
                while j < len(prof) and prof[j] > 0.5:
                    j += 1
                rows = np.arange(top_row + i, top_row + j)
                w = (255.0 - gray[rows, c0:c1]).mean(axis=1)
                ticks.append((int(rows[0]), int(rows[-1]), float((rows * w).sum() / w.sum())))
                i = j
            else:
                i += 1
        print(f'  {side} ({len(ticks)} 个): {[(a, b, round(c, 3)) for a, b, c in ticks]}')
        if y_tick_c is None:
            y_tick_c = np.array([c for _, _, c in ticks])

    y_ms = np.array([7, 6, 5, 4, 3, 2, 1, 0], dtype=float)
    slope_y, y0 = np.polyfit(y_ms, y_tick_c, 1)
    max_resid = float(np.max(np.abs(y_tick_c - (y0 + slope_y * y_ms))))
    print(f'  线性拟合: row = {y0:.4f} + ({slope_y:.4f}) * ms, 最大刻度残差 = {max_resid:.4f} px')
    print(f'  保守标定半宽 (+-2.0 px, 含 +-1.5px 中心误差与 +-0.5px 刻度误差) = +-{2.0/abs(slope_y):.4f} ms')

    R, G, B = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    # 使用 R-G / B-G 抗红蓝叠色通道（对黑色坐标轴和刻度天然为零）
    red_ch = np.clip(R - G, 0, 255)
    blue_ch = np.clip(B - G, 0, 255)
    # 对无曲线经过的纯黑上框线，R-G 与 B-G 均为精确零（抗黑线干扰）
    assert float(red_ch[top_row, left_col:right_col + 1].max()) == 0.0
    assert float(blue_ch[top_row, left_col:right_col + 1].max()) == 0.0

    print('\n========================================================================')
    print('B-2. 全 16 档字节长度（1 B ~ 32768 B）二维模板亚像素读数')
    print('========================================================================')
    x_cols = left_col + np.arange(16) * (right_col - left_col) / 15.0
    print(f'{"Bytes":>6s} | {"x_col":>6s} | {"W_row":>7s} {"W_ms":>8s} | {"S_row":>7s} {"S_ms":>8s} | {"S-W(ms)":>8s} {"S/W":>6s} | {"W(ms/KB)":>8s} {"S(ms/KB)":>8s}')
    W_res = {}
    S_res = {}
    for k in range(16):
        nb = 1 << k
        xc = float(x_cols[k])
        c0, c1 = max(0, int(round(xc)) - 5), min(W_img - 1, int(round(xc)) + 5)
        r_lo = top_row + (75 if k <= 3 else -2)
        y0_w = float(r_lo + np.argmax(red_ch[r_lo:bot_row + 5, c0:c1 + 1].sum(axis=1)))
        y0_s = float(r_lo + np.argmax(blue_ch[r_lo:bot_row + 5, c0:c1 + 1].sum(axis=1)))
        yw, _ = measure_marker_2d(red_ch, xc, y0_w, kind='x')
        ys, _ = measure_marker_2d(blue_ch, xc, y0_s, kind='o')
        mw = (yw - y0) / slope_y
        ms = (ys - y0) / slope_y
        W_res[nb] = (yw, mw)
        S_res[nb] = (ys, ms)
        kb = nb / 1024.0
        ratio = ms / mw if mw > 0.02 else float('nan')
        print(f'{nb:6d} | {xc:6.2f} | {yw:7.2f} {mw:8.4f} | {ys:7.2f} {ms:8.4f} | {ms-mw:+8.4f} {ratio:6.3f} | {mw/kb:8.4f} {ms/kb:8.4f}')

    print('\n========================================================================')
    print('B-3. 线性回归斜率（512..32768 B）与表 1 四档配置差额及比例无关检验')
    print('========================================================================')
    Ls = np.array([512, 1024, 2048, 4096, 8192, 16384, 32768], dtype=float)
    ws = np.array([W_res[int(L)][1] for L in Ls])
    ss = np.array([S_res[int(L)][1] for L in Ls])
    pw = np.polyfit(Ls / 1024.0, ws, 1)
    ps = np.polyfit(Ls / 1024.0, ss, 1)
    rw = (ws - np.polyval(pw, Ls / 1024.0)) * abs(slope_y)
    rs = (ss - np.polyval(ps, Ls / 1024.0)) * abs(slope_y)
    print(f'  图2 Whirlpool 线性拟合 (512..32768 B): t = {pw[1]:+.5f} + {pw[0]:.5f} * KB (吞吐={1000/pw[0]/1024:.2f} MB/s), 残差(px)={np.round(rw, 2).tolist()}')
    print(f'  图2 SHA-1     线性拟合 (512..32768 B): t = {ps[1]:+.5f} + {ps[0]:.5f} * KB (吞吐={1000/ps[0]/1024:.2f} MB/s), 残差(px)={np.round(rs, 2).tolist()}')
    print(f'  图2 斜率比 S/W = {ps[0]/pw[0]:.4f} (即 (S-W)/W ≈ {(ps[0]/pw[0]-1)*100:.2f}%)')

    tab1 = {
        1024:  (1.052, 1.215, 1.268),
        4096:  (1.265, 1.736, 1.859),
        8192:  (1.684, 2.485, 2.659),
        16384: (2.179, 4.387, 4.753),
    }
    err_ms = 2.0 / abs(slope_y)
    print('\n  表 1 配置差额与图 2 保守区间逐档对比:')
    prev_L = prev_dw = None
    for L in (1024, 4096, 8192, 16384):
        t0, tw, ts = tab1[L]
        dw, ds, dsw = tw - t0, ts - t0, ts - tw
        yw, mw = W_res[L]
        ys, ms = S_res[L]
        ex_w = (mw - err_ms) - (dw + 0.001)
        ex_s = (ms - err_ms) - (ds + 0.001)
        ratio_tab = dsw / dw
        marg = ''
        if prev_L is not None:
            marg = f' | 表1边际增量 d(W-none)/dKB={(dw-prev_dw)/((L-prev_L)/1024):.4f} ms/KB'
        print(f'  L={L:5d} B:')
        print(f'    Whirlpool: 图2={mw:.4f}+-{err_ms:.4f} vs 表1(W-none)={dw:.3f}+-0.001 | 下界超出={ex_w:+.4f} ms')
        print(f'    SHA-1    : 图2={ms:.4f}+-{err_ms:.4f} vs 表1(S-none)={ds:.3f}+-0.001 | 下界超出={ex_s:+.4f} ms')
        print(f'    CPU速度无关比值 (S-W)/(W-none): 表1={ratio_tab*100:.1f}% vs 图2上限={(ps[0]/pw[0]-1)*100:.2f}% ({ratio_tab/(ps[0]/pw[0]-1):.2f}x){marg}')
        prev_L, prev_dw = L, dw


if __name__ == '__main__':
    main()
