"""仅按核查笔记中的固定数值直接计算公式，不模拟排队、不训练模型。"""
from math import exp, isclose
from fractions import Fraction as F
a,b,t=F(1,10),F(8,10),F(1,4)
for time in [F(1),F(0)]:
    for finish in [False,True]:
        def score(wait,extra):
            d=time-wait+1 if time else 1
            den=time+extra if time else wait+extra
            if finish: den+=t
            return 1 if den<=d else d/den
        ab,ba=score(a,0)+score(b,t), score(b,0)+score(a,t)
        print(f"基准时刻 {time}，按{'完成' if finish else '开始'}计分", ab,float(ab),ba,float(ba))
        assert ab<ba
def exponential_sum(w1,w2): return exp(-w1)+exp(-(w2+t))
print("指数等待得分",exponential_sum(a,b),exponential_sum(b,a))
assert exponential_sum(a,b)>exponential_sum(b,a)
lb_relative=(.45*exp(-.8)-.85*exp(-2.4))/(1.4**2)
ub_relative=1.15*exp(-3.6)
lb_absolute=1.2*(.45*exp(-.8)-.85*exp(-2.4))/(1.6**2)
ub_absolute=1.15*exp(-3.6)/1.9
print('相对完成时长的期望损失下、上界',lb_relative,ub_relative)
print('绝对完成时刻的期望损失下、上界',lb_absolute,ub_absolute)
assert lb_relative>ub_relative and lb_absolute>ub_absolute
def expected_second(w):return exp(-.1*w)*4/4.1*(1-.9*exp(-4.1*(1-w)))
def down_sum(w1,w2,stochastic):
    return exp(-.1*w1)+(expected_second(w2) if stochastic else (1 if w2+t<=1 else .1)*exp(-.1*(w2+t)))
for use_exp in [False,True]:
    print('同 D、同 T、向下跳变，指数服务' if use_exp else '同 D、同 T、向下跳变，固定服务', down_sum(a,b,use_exp),down_sum(b,a,use_exp))
    assert down_sum(a,b,use_exp)<down_sum(b,a,use_exp)
def fixed_sum(w1,w2,t_1): return exp(-w1)+exp(-w2-t_1)
def exp_sum(w1,w2,t_1): return exp(-w1)+exp(-w2)/(1+t_1)
alpha,beta,ta,tb=.7,.1,.5,1
print("同 D、不同 T、连续评分，优先级", exp(-alpha)/ta,exp(-beta)/tb)
assert exp(-alpha)/ta>exp(-beta)/tb
for fn in [fixed_sum,exp_sum]:
    print(fn.__name__,fn(alpha,beta,ta),fn(beta,alpha,tb))
    assert fn(alpha,beta,ta)<fn(beta,alpha,tb)

# 两个同类请求，第二项等待各台指数剩余服务时间的最小值。
def parallel_wait(a,b,m):
    rate=m*4
    return exp(-.1*a)+exp(-.1*b)*rate/(rate+.1)*(1-.9*exp(-(rate+.1)*(1-b)))
for m in [1,2,5]:
    left,right=parallel_wait(.1,.8,m),parallel_wait(.8,.1,m)
    print('同队列两项，机器数、先A和先B的期望总分：',m,left,right)
    assert left<right

