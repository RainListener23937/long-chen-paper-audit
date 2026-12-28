"""核对 [1] 表 4-1、4-2 的末行变动。只用 Python 标准库。

运行 python3 knn.py 输出目录，在该目录写出 knn.csv。
按第 42 页式 (4-11)、(4-12) 对每列按训练样本极差缩放，按第 43 页取 K=1。
扫描范围为两表相交的整数矩形，特设的检验点均不代表论文实测。
"""
import csv
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys

table_1 = [(15, 13), (12, 8), (5, 7), (7, 5), (9, 12), (4, 5), (1, 3)]
table_2 = table_1[:-1] + [(1, 2)]
labels = ['坏', '坏', '好', '好', '坏', '好', '好']

def distances(x, y, table, scale=True):
    sx, sy = (max(z) - min(z) for z in zip(*table)) if scale else (1, 1)
    return [F(x - u, sx)**2 + F(y - v, sy)**2 for u, v in table]

def nearest(x, y, table):
    ds = distances(x, y, table)
    idx = [i for i, d in enumerate(ds) if d == min(ds)]
    label = labels[idx[0]] if len(idx) == 1 else '并列'
    return [label, '|'.join(str(i + 1) for i in idx), *ds]

def verify():
    for table, last in ((table_1, 20), (table_2, 29)):
        ds = distances(3, 7, table, False)
        assert ds == [180, 82, 4, 20, 61, 5, last]
        print('示例 (3,7) 未缩放的距离平方', *ds)
    changes, ties = [], []
    with (Path(sys.argv[1])/'knn.csv').open('w', encoding='utf-8', newline='') as f:
        out = csv.writer(f)
        head = ['X1', 'X2', 'strict_change']
        for i in (1, 2):
            head += [f'table_4_{i}_label', f'table_4_{i}_nearest']
            head += [f'table_4_{i}_squared_dist_{j}' for j in range(1, 8)]
        out.writerow(head)
        for x, y in product(range(1, 16), range(3, 14)):
            a = nearest(x, y, table_1)
            b = nearest(x, y, table_2)
            tie = '并列' in (a[0], b[0])
            change = not tie and a[0] != b[0]
            if tie:
                ties.append((x, y))
            if change:
                changes.append((x, y))
                print('严格翻转', (x, y), a[0], a[1], '->', b[0], b[1])
            out.writerow([x, y, int(change), *a, *b])
    assert (9, 7) in changes and len(changes) == 6
    print('扫描点数', 165, '有并列点数', len(ties), '严格翻转数', len(changes))

if __name__ == '__main__':
    verify()
