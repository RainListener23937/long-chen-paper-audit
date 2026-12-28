"""Visible envelope and axis calibration. Requires check_p4.py. Usage: python check_p4_followup.py [PDF folder]."""
from itertools import product
import csv
import numpy as np
from check_p4 import pdf, panels, colors, origins, limits, width, height, labels, table

def envelopes():
    a = np.asarray(pdf.pages[7].images[2].image.convert('RGB'), dtype=float)
    assert a.shape == (600, 765, 3)
    r, g, b = a.transpose(2, 0, 1)
    y, x = np.mgrid[:a.shape[0], :a.shape[1]]
    red = r - np.maximum(g, b)
    plot = ((x >= 54) & (x < 737) & (y >= 15) & (y <= 553) & ~((x < 231) & (y < 125)))
    time = 1 + (552.2 - y) * 9 / 537.4
    N = 12000
    n = np.bincount(np.arange(N) * 683 // N, minlength=683)
    assert n.min() == 17 and n.max() == 18 and n.sum() == N
    with open('fig6c_envelope.csv', 'w', newline='', encoding='utf-8') as fp:
        writer = csv.writer(fp)
        writer.writerow(['red_min_exclusive', 'pixel_count', 'top_row', 'bottom_row',
                         'ink_min_ms', 'ink_max_ms', 'pixel_mean_ms', 'contrast_weighted_mean_ms',
                         'populated_columns', 'L_ms', 'U_ms', 'relaxed_lower_ms', 'relaxed_upper_ms',
                         'weight_for_1.504', 'weight_for_1.684'])
        for th in [0, 20, 30, 50, 80, 100, 125, 180, 230, 254]:
            valid = (red > th) & plot
            obs = time[valid]
            row = [th, int(valid.sum()), y[valid].min(), y[valid].max()]
            row += [round(v, 6) for v in [obs.min(), obs.max(), obs.mean(), np.average(obs, weights=red[valid])]]
            U = np.where(valid, time, -np.inf).max(axis=0)[54:737]
            L = np.where(valid, time, np.inf).min(axis=0)[54:737]
            row += [int(np.isfinite(U).sum())]
            if np.isfinite(U).all():
                # Hypothetical relaxation. Preserve extrema in each column, allowing any inner values.
                lo = ((n - 1) @ L + U.sum()) / N
                hi = ((n - 1) @ U + L.sum()) / N
                row += [round(v, 6) for v in [L.mean(), U.mean(), lo, hi, (1.504-lo)/(hi-lo), (1.684-lo)/(hi-lo)]]
                assert lo < 1.504 < 1.684 < hi
            else:
                row += [''] * 6
            writer.writerow(row)

def calibrations(panel):
    a = panels[panel]
    ox, oy = origins[panel]
    xmin, xmax, ymax = limits[panel]
    xv = np.linspace(xmin, xmax, [10, 11, 10, 8][panel])
    yv = np.arange(0, ymax + 0.1, 0.5)
    gray = (255 - a.mean(axis=2)) * (np.ptp(a, axis=2) == 0)
    def find(w, expected):
        ans = []
        for p in expected:
            ix = np.flatnonzero((np.abs(np.arange(len(w)) - p) <= 2) & (w > 0))
            assert 0 < len(ix) <= 2
            ans.append(np.average(ix, weights=w[ix]))
        return np.array(ans)
    xt = find(gray[round(oy-height)+4, :], np.linspace(ox, ox+width, len(xv)))
    yt = find(gray[:, round(ox)+4], np.linspace(oy, oy-height, len(yv)))
    x = np.arange(a.shape[1], dtype=float)
    yield xmin + (x-ox)*(xmax-xmin)/width, oy, ymax/height
    for name, idx in [('ticks_all', slice(None)), ('ticks_interior', slice(1, -1))]:
        sx, bx = np.polyfit(xt[idx], xv[idx], 1)
        sy, by = np.polyfit(yt[idx], yv[idx], 1)
        xres = np.abs((sx * xt + bx - xv) / sx).max()
        yres = np.abs((sy * yt + by - yv) / sy).max()
        print(panel, name, 'max tick residual x,y (px)', round(xres, 3), round(yres, 3))
        yield sx*x + bx, -by/sy, -sy
    yield np.interp(x, xt, xv), yt[0], ymax / (yt[0]-yt[-1])
    for left, right, base in product([-1, 1], repeat=3):
        yield xmin + (x-ox-left)*(xmax-xmin)/(width+right-left), oy+base, ymax/height

def trace(panel, i, threshold, method):
    a, c = panels[panel], colors[i]
    y, x = np.mgrid[:a.shape[0], :a.shape[1]]
    high = a[:, :, c].min(axis=2)
    strength = high - a[:, :, ~c].max(axis=2)
    mask = (strength > threshold) & (high > 245) & ~((x > 565) & (y < 120))
    if i == 1:
        mask &= (x < [270, 300, 320, 350][panel])
    if i == 4:
        mask &= (x > 360)
    if i == 3:
        mask &= (x > 260)
    xp = np.flatnonzero(mask.sum(axis=0))
    def row(j):
        ys = y[mask[:, j], j]
        if method == 'median':
            return np.median(ys)
        return np.average(ys, weights=strength[mask[:, j], j])
    return xp, np.array([row(j) for j in xp])

def sensitivity():
    with open('fig7_calibration.csv', 'w', newline='', encoding='utf-8') as fp:
        writer = csv.writer(fp)
        writer.writerow(['panel', 'profile', 'printed_ms', 'frame_ms', 'ticks_all_ms',
                         'ticks_interior_ms', 'ticks_piecewise_ms', 'all_methods_min_ms',
                         'all_methods_max_ms', 'all_area_min', 'all_area_max', 'min_abs_distance_to_printed_ms'])
        for panel in range(4):
            settings = list(calibrations(panel))
            for i, label in enumerate(labels):
                estimates, areas = [], []
                for th, method in product([30, 5, 60, 120], ['median', 'weighted']):
                    xp, yp = trace(panel, i, th, method)
                    for x, base, scale in settings:
                        density = np.interp(np.arange(len(x)), xp, np.maximum(0, (base-yp)*scale), left=0, right=0)
                        area = np.trapezoid(density, x)
                        estimates.append(np.trapezoid(density*x, x)/area)
                        areas.append(area)
                ref = table[panel, i]
                values = [*estimates[:4], min(estimates), max(estimates), min(areas), max(areas), np.min(np.abs(np.array(estimates)-ref))]
                writer.writerow([chr(97+panel), label, ref] + [round(float(t), 6) for t in values])
if __name__ == '__main__':
    envelopes()
    sensitivity()
