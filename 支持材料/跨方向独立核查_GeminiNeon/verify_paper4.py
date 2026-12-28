"""
方向 3A（文献 [4] Applied Sciences 2015, 5(3): 446-458）独立像素提取与表 1 内部物理复核
直接从仓库原件 论文/文献4_...pdf 第 5 页内存解码图 2 原嵌位图 (777x609)，无需预先拆图。
"""
import csv
from pathlib import Path
import cv2
import numpy as np
import pymupdf

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]
PDF4 = REPO_ROOT / "论文" / "文献4_Wu_Li等_2015_AppliedSciences_OPC_UA_Whirlpool哈希.pdf"
OUT_DIR = BASE_DIR / "读数"


def group_centers(vals):
    groups = [[vals[0]]]
    for v in vals[1:]:
        if v <= groups[-1][-1] + 2:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [float(np.mean(g)) for g in groups]


def main():
    doc = pymupdf.open(PDF4)
    page5 = doc[4]  # PDF p. 5 = printed p. 450
    imgs = page5.get_images(full=True)
    fig2_bytes = None
    for info in imgs:
        ex = doc.extract_image(info[0])
        if ex["width"] == 777 and ex["height"] == 609:
            fig2_bytes = ex["image"]
            break
    assert fig2_bytes is not None, "未能从 PDF 第 5 页找到 777x609 原嵌位图"

    arr = np.frombuffer(fig2_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    H, W, _ = img_bgr.shape
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    dark = gray < 180
    h_rows = np.where(dark.sum(axis=1) > 0.65 * W)[0]
    v_cols = np.where(dark.sum(axis=0) > 0.65 * H)[0]
    y_top_ax, y_bot_ax = int(h_rows[0]), int(h_rows[-1])
    x_left_ax, x_right_ax = int(v_cols[0]), int(v_cols[-1])

    y_probe = dark[y_top_ax:y_bot_ax + 1, x_left_ax + 2:x_left_ax + 6].mean(axis=1)
    y_ticks = group_centers([y_top_ax + i for i in range(len(y_probe)) if y_probe[i] > 0.5])
    if abs(y_ticks[0] - y_top_ax) > 3:
        y_ticks = [float(y_top_ax)] + y_ticks
    if abs(y_ticks[-1] - y_bot_ax) > 3:
        y_ticks = y_ticks + [float(y_bot_ax)]
    assert len(y_ticks) == 8
    ms_grid = np.array([7, 6, 5, 4, 3, 2, 1, 0], dtype=float)
    slope_y, intercept_y = np.polyfit(ms_grid, y_ticks, 1)
    y_resid = float(np.max(np.abs(y_ticks - (intercept_y + slope_y * ms_grid))))

    x_probe = dark[y_top_ax + 2:y_top_ax + 6, x_left_ax:x_right_ax + 1].mean(axis=0)
    x_ticks = group_centers([x_left_ax + i for i in range(len(x_probe)) if x_probe[i] > 0.5])
    if abs(x_ticks[0] - x_left_ax) > 3:
        x_ticks = [float(x_left_ax)] + x_ticks
    if abs(x_ticks[-1] - x_right_ax) > 3:
        x_ticks = x_ticks + [float(x_right_ax)]
    assert len(x_ticks) == 16

    def px_to_ms(y_px: float) -> float:
        return (y_px - intercept_y) / slope_y

    print("=" * 72)
    print("P4-1: [4] PDF 第 5 页图 2 原嵌位图 (777x609) 独立标定与保守最下缘复核")
    print("=" * 72)
    print(f"坐标框 x=[{x_left_ax},{x_right_ax}], y=[{y_top_ax},{y_bot_ax}] | "
          f"纵轴拟合 y={intercept_y:.4f}+({slope_y:.4f})*ms, 最大残差={y_resid:.4f} px")

    R = img_rgb[:, :, 0].astype(int)
    G = img_rgb[:, :, 1].astype(int)
    B = img_rgb[:, :, 2].astype(int)

    # 在 4096 (idx=12), 8192 (idx=13), 16384 (idx=14) 三档读取红 'x' 与蓝 'o' 的精确像素行范围及最下缘
    T = {
        "none":          np.array([1.052, 1.265, 1.684, 2.179]),
        "WhirlpoolRSA":  np.array([1.215, 1.736, 2.485, 4.387]),
        "SHA1RSA":       np.array([1.268, 1.859, 2.659, 4.753]),
        "basic128rsa15": np.array([2.648, 3.839, 5.914, 8.647]),
        "basic256":      np.array([3.473, 5.164, 8.627, 12.304]),
    }

    # 用图例提取 11x11 模板定位全部 16 档中心，并保存右半区核验图与 CSV
    leg_reg = np.zeros((H, W), dtype=bool)
    leg_reg[y_top_ax + 5:y_top_ax + 65, x_left_ax + 10:x_left_ax + 65] = True
    leg_r = ((R - np.maximum(G, B)) > 40) & leg_reg
    leg_b = ((B - np.maximum(R, G)) > 40) & leg_reg
    rc = np.where(leg_r.sum(axis=0) >= 2)[0]
    bc = np.where(leg_b.sum(axis=0) >= 2)[0]
    r_xc, r_yc = int(round(0.5 * (rc.min() + rc.max()))), int(round(0.5 * (np.where(leg_r[:, rc.min():rc.max()+1])[0].min() + np.where(leg_r[:, rc.min():rc.max()+1])[0].max())))
    b_xc, b_yc = int(round(0.5 * (bc.min() + bc.max()))), int(round(0.5 * (np.where(leg_b[:, bc.min():bc.max()+1])[0].min() + np.where(leg_b[:, bc.min():bc.max()+1])[0].max())))

    half = 5
    redness = np.clip(R - np.maximum(G, B), 0, 255).astype(np.float32)
    blueness = np.clip(B - np.maximum(R, G), 0, 255).astype(np.float32)
    tpl_r = redness[r_yc - half:r_yc + half + 1, r_xc - half:r_xc + half + 1]
    tpl_b = blueness[b_yc - half:b_yc + half + 1, b_xc - half:b_xc + half + 1]

    overlay = img_bgr.copy()
    for yt in y_ticks:
        cv2.line(overlay, (x_left_ax, int(round(yt))), (x_right_ax, int(round(yt))), (0, 200, 0), 1)

    csv_rows = []
    tpl_centers = {}
    for idx in range(16):
        L = 2**idx
        xc = int(round(x_ticks[idx]))
        best_wy, best_ws, best_by, best_bs = np.nan, -1.0, np.nan, -1.0
        for y in range(max(half, y_top_ax - 4), min(H - half - 1, y_bot_ax + 4)):
            if y < y_top_ax + 70 and xc < x_left_ax + 150:
                continue
            for x in range(max(half, xc - 2), min(W - half - 1, xc + 3)):
                sr = float(np.sum(redness[y - half:y + half + 1, x - half:x + half + 1] * tpl_r))
                if sr > best_ws:
                    best_ws, best_wy = sr, float(y)
                sb = float(np.sum(blueness[y - half:y + half + 1, x - half:x + half + 1] * tpl_b))
                if sb > best_bs:
                    best_bs, best_by = sb, float(y)
        tpl_centers[L] = (xc, best_wy, best_by)
        csv_rows.append((L, xc, best_wy, round(px_to_ms(best_wy), 4), best_by, round(px_to_ms(best_by), 4)))
        if L >= 1024:
            cv2.drawMarker(overlay, (xc, int(round(best_wy))), (0, 220, 255), cv2.MARKER_CROSS, 14, 1)
            cv2.drawMarker(overlay, (xc, int(round(best_by))), (255, 0, 255), cv2.MARKER_DIAMOND, 14, 1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "fig2_extracted.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["length_bytes", "x_px", "whirlpool_y_px", "whirlpool_ms", "sha1_y_px", "sha1_ms"])
        w.writerows(csv_rows)
    crop = overlay[max(0, y_top_ax - 10):min(H, y_bot_ax + 30), int(x_ticks[9]) - 20:W]
    ok, buf = cv2.imencode(".png", crop)
    assert ok, "PNG 编码失败"
    (OUT_DIR / "fig2_zoom_right.png").write_bytes(buf.tobytes())

    # 精确下缘对照表 1（使用 B-G>35 / R-G>35 以避免红蓝重叠处丢失像素）
    print("\n[A] 4/8/16 KB 图 2 单次哈希标记最下缘像素 vs 表 1 整套签名增量:")
    targets = [(4096, 1, 599, 500, 493), (8192, 2, 645, 445, 437), (16384, 3, 690, 334, 318)]
    for L, ti, xc, ry0, by0 in targets:
        r_rows = np.where((R[ry0 - 6:ry0 + 7, xc - 2:xc + 3] - G[ry0 - 6:ry0 + 7, xc - 2:xc + 3]) > 35)[0] + (ry0 - 6)
        b_rows = np.where((B[by0 - 7:by0 + 8, xc - 2:xc + 3] - G[by0 - 7:by0 + 8, xc - 2:xc + 3]) > 35)[0] + (by0 - 7)
        w_bot, s_bot = px_to_ms(float(r_rows.max())), px_to_ms(float(b_rows.max()))
        w_inc = float(T["WhirlpoolRSA"][ti] - T["none"][ti])
        s_inc = float(T["SHA1RSA"][ti] - T["none"][ti])
        assert w_inc < w_bot and s_inc < s_bot
        print(f"  {L:5d} B: W最下缘={w_bot:.3f} vs 表1增量={w_inc:.3f} (差{w_inc-w_bot:+.3f} ms) | "
              f"S最下缘={s_bot:.3f} vs 表1增量={s_inc:.3f} (差{s_inc-s_bot:+.3f} ms)")

    print("\n[B] 硬件无关的表 1 内部每 KB 边际斜率 (ms/KB) 与 8->16 KB 零截距:")
    for name, arr in [
        ("WhirlpoolRSA - none", T["WhirlpoolRSA"] - T["none"]),
        ("SHA1RSA - none",      T["SHA1RSA"] - T["none"]),
        ("basic128 - SHA1RSA (纯AES-128)", T["basic128rsa15"] - T["SHA1RSA"]),
        ("basic256 - SHA1RSA (纯AES-256)", T["basic256"] - T["SHA1RSA"]),
    ]:
        s1, s2, s3 = (arr[1] - arr[0]) / 3.0, (arr[2] - arr[1]) / 4.0, (arr[3] - arr[2]) / 8.0
        b0 = arr[2] - 8.0 * s3
        print(f"  {name:32s}: 1->4={s1:.4f}, 4->8={s2:.4f}, 8->16={s3:.4f} (比值 {s3/s2:.2f}x, 0B截距={b0:+.4f} ms)")

    print("\n[C] 表 1 第 454 页 4%-6% 差值核验:")
    for i, L in enumerate([1024, 4096, 8192, 16384]):
        w, s = T["WhirlpoolRSA"][i], T["SHA1RSA"][i]
        print(f"  {L:5d} B: (S-W)/S = {(s-w)/s*100:.2f}%, (S-W)/W = {(s-w)/w*100:.2f}%")


if __name__ == "__main__":
    main()
