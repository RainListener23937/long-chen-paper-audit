"""核验表 1 右列的 44 项上界和达到上界的例子。
运行 python3 -B sharp44.py [输出目录]，仅使用标准库。
"""
import csv
from fractions import Fraction as F
from math import log, prod
from pathlib import Path
import sys

TARGET = (10, 12, 13, 13, 15)
R = F(77, 100)
LOW, HIGH = F(435, 100), 10/R
SLOPES = [F(i, 1000) for i in (0, 177, 313, 413)]


def entropy(v):
    return log(sum(v)) - sum(x * log(x) for x in v if x) / sum(v)


def greater(v, w):
    """精确比较 H(v)>H(w)。将对数式乘两总量之积后指数化。"""
    s, t = sum(v), sum(w)
    if t == 0:
        return True  # 仅用于从空系统分派首项
    return (s**s)**t * prod(x**x for x in w)**s > (t**t)**s * prod(x**x for x in v)**t


def D(h):
    return max(s*h-i for i,s in enumerate(SLOPES))


def run(out):
    # 以 100 为最大值缩放。顶点按 100 的个数只需检查六类。
    vertices = [(77,)*(5-k) + (100,)*k for k in range(6)]
    low = (77, 77, 77, 100, 100)
    assert all(greater(v, low) for v in vertices if v != low)
    assert greater(low, TARGET)
    print('目标熵', entropy(TARGET), '方盒最低熵', entropy(low))

    # z≤h/r 时，每条直线在 h/r 处都由前一条在 h 处的值加 (1-r)h-1 控制。
    assert LOW*(1-R) >= 1 and max(SLOPES) <= R
    for a,b in zip(SLOPES,SLOPES[1:]):
        assert b/R <= a+1-R

    # z>h/r 时，h<10。在 z=min(2h,L) 处，按 D(h) 折点及 L/2 分段检查。
    crosses = [1/(b-a) for a,b in zip(SLOPES,SLOPES[1:])]
    assert LOW < crosses[0] < HIGH/2 < crosses[1] < crosses[2] == 10
    rows = []
    for h in sorted([LOW, HIGH/2, *crosses]):
        z=min(2*h,HIGH)
        gap=D(h)+h-1-D(z)-h*h/z
        rows.append((h,z,D(h),D(z),gap))
        print('h =',h,'z =',z,'右减左 =',gap)
    assert min(row[-1] for row in rows)==F(5,154)>0
    assert D(HIGH)-D(LOW)==F(26,11)>43+LOW-45==F(235,100)
    print('刷新累计下界',D(HIGH)-D(LOW),'若有 45 项则至多',43+LOW-45)

    # 每次只给最轻者，逐次精确核定熵增。
    state = (0,)*5
    tasks = [15] + [1]*40 + [3,3,2]
    for job in tasks:
        new = tuple(sorted((state[0]+job,)+state[1:]))
        assert greater(new,state)
        state = new
    assert len(tasks)==44 and state==TARGET
    print('达到上限的分派数',len(tasks),'终值',state)

    out.mkdir(parents=True,exist_ok=True)
    with (out/'允许迁移的44项界.csv').open('w',encoding='utf-8-sig',newline='') as file:
        w = csv.writer(file)
        w.writerow(['历史最高值 h','右端点 z','D(h)','D(z)','D(h)+h-1-D(z)-h²/z'])
        w.writerows(rows)


if __name__ == '__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('.'))
