"""末次分派的连续任务界。所有证书比较只涉及整数或有理数，不对真实任务做实验。见主报告附录 A。"""
from itertools import product,permutations
from math import prod
from fractions import Fraction
from functools import cache

@cache
def lninterval(n):
    # 先缩放到 [1,2]，用 ln r=2(w+w³/3+...)，0≤w=(r-1)/(r+1)≤1/3。
    def local(r):
        w=(r-1)/(r+1)
        lo=2*sum(w**(2*j+1)/(2*j+1) for j in range(16))
        return lo,lo+2*w**33/(33*(1-w*w))
    m=n.bit_length()-1
    return tuple(m*a+b for a,b in zip(local(Fraction(2)),local(Fraction(n,2**m))))
def interval(v):
    t=sum(v)
    return tuple(lninterval(t)[j]-sum(x*lninterval(x)[1-j] for x in v)/t for j in (0,1))
def gain_pos(x,z,y):
    if z>100:
        a,b=interval((x,)+y),interval((z,)+y)
        assert b[0]>a[1] or b[1]<a[0]
        return b[0]>a[1]
    u=sum(y)+x;v=sum(y)+z
    a=prod(q**q for q in y)
    return (v**v)**u*(a*x**x)**v>(u**u)**v*(a*z**z)**u
@cache
def blocked(k,z,y):
    # H(z,Y)-H(k,Y) 在 k≤Y_i≤y_i 的上界发生在各个 y_i。
    # 对每一坐标验证全盒混合偏导为正。分子分坐标凹，只验顶点。e>5/2。
    assert k<=min(y) and k<z
    for v in product(*[(k,r) for r in (z,)+y]):
        t=sum(v)
        assert all((5*v[0]*a)**t>2**t*prod(q**(2*q) for q in v) for a in v[1:])
    return not gain_pos(k,z,y)
def main():
    print('最后四个高负载节点的完成顺序、各次分派前的任务数上界及五节点合计上界')
    for seq in sorted(set(permutations((12,13,13,15)))):
        bounds=[]
        for i,z in enumerate(seq):
            y=seq[:i]+(10,)*(4-i)
            highest=max(m for m in range(0,11) if gain_pos(m,z,y))
            if highest<10: assert blocked(highest+1,z,y)
            bounds.append(highest)
        rough=10+sum(bounds)+4
        print(seq,bounds,rough)
        if rough>48:
            assert seq[0]==15 and bounds==[6,10,10,10]
            assert blocked(5,15,(8,8,8,10))
    # 每项不小于1即成立，不要求是整数单位。D若第一个完成且总任务数≥49，
    # 其末次分派前负载至少5且小于7。其余四个节点至少三个之前已收或将收10项，
    # 这10项必为单位任务。在D末次分派时，这三节点当前负载均小于8。
    print('D先完成的三行亦排除49项或更多。连续任务增量≥1的上界为48，未主张是最优界。')
    assert blocked(951,1500,(1000,1200,1300,1300))
    assert gain_pos(950,1500,(1000,1200,1300,1300))
    print('若D收到过任务，则其最后一次分派前负载须低于 9.51，最后单项必须大于 5.49。')
if __name__=='__main__': main()
