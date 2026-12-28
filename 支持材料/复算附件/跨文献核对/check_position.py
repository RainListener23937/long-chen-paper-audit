"""复核学位论文第 44–46 页的位置更新和第 59–60 页的分布表。仅需 Python 3 标准库。"""

from fractions import Fraction as F
from math import fsum, log


def first_update(x, v, max_v, max_x=F(1)):
    # 第二粒子初值为 (0, 0)。第一粒子严格最优，两个学习项恒为零。
    assert abs(x) <= max_x and abs(v) <= max_v and x**2 > 0
    speed = max(-max_v, min(max_v, v))  # (4-17)–(4-18)
    trial = x + speed  # (4-19)
    literal = max_x if speed > max_x else -max_x if speed < -max_x else trial
    projected = max(-max_x, min(max_x, trial))
    print(f"x={x}, v={v}, V={max_v}, 候选={trial}, 原式={literal}, 按位置截断={projected}")
    return literal, projected


assert first_update(F(4, 5), F(1, 2), 1) == (F(13, 10), 1)
assert first_update(F(-4, 5), F(6, 5), 2) == (1, F(2, 5))

# R=max(|x1|,|x2|)，分布函数 r^2。给定 R=r，最优粒子首步越界概率为 r/2。
# 每个分区的概率质量精确为 ((i+1)^2 - i^2)/b^2，乘两端点的条件概率得确定性上下和。
b = 10_000
lower = F(sum((2*i+1)*i for i in range(b)), 2*b**3)
upper = F(sum((2*i+1)*(i+1) for i in range(b)), 2*b**3)
assert lower < F(1, 3) < upper and upper - lower == F(1, 2*b)
print(f"越界概率下和={float(lower):.9f}, 解析解=1/3, 上和={float(upper):.9f}")

# 保留表 5-1 的支持集，逐项归一化。几何分布用前 100 项作独立数值核对。
p, n = F(2, 3), 2
q = 1-p
uniform = [F(1, n)] * (n+1)
g_sum, u_sum = 1/(1-q), sum(uniform)
assert g_sum == u_sum == F(3, 2)
g_table = -log(p) - q/p*log(q)
u_table = log(n)
g_check = -fsum(t*log(t) for t in (q**i / g_sum for i in range(100)))
u_check = -fsum(t*log(t) for t in (u / u_sum for u in uniform))
assert abs(g_check-g_table) < 1e-12 and abs(u_check-log(n+1)) < 1e-12
assert u_table < g_table and g_check < u_check
assert n**2 < 1/(p**2*q) < (n+1)**2  # 此例 q/p=1/2，比较 exp(2H)
print(f"两行总量 {g_sum}，{u_sum}")
print(f"表列熵       几何 {g_table:.9f} > 均匀 {u_table:.9f}")
print(f"归一后复算   几何 {g_check:.9f} < 均匀 {u_check:.9f}")
