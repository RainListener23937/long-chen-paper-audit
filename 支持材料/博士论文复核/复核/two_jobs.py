"""Independent exact comparison of two scoring times, using only exponential service."""
from fractions import Fraction as F

def score(i,j,completion):
    mu_i,s_i = i
    mu_j,s_j = j
    q_i = F(mu_i,mu_i+1)
    q_j = F(mu_j,mu_j+1)
    return (q_i*s_i+q_i*q_j*s_j) if completion else (s_i+q_i*s_j)

a,b=(2,F(1,2)),(1,F(5,6))
for completion in (True,False):
    ab,ba=score(a,b,completion),score(b,a,completion)
    assert ab-ba==F(1 if completion else -1,36)
    print(('completion' if completion else 'start'),ab,ba,ab-ba)

# 两段衰减系数减半，同时把平均服务时间和已等时间加倍。
# 各项评分在原区间 [0,1] 内。逾期乘数 0.99 最多让每个顺序的总分减少 0.02。
assert F(99,200)>F(5,12)
assert F(2,100)<F(1,36)
print("计入逾期段后，两个方向剩余优势至少",F(1,36)-F(2,100))

