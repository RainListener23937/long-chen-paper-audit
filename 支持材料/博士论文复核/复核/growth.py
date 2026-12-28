"""图 6-3 的 FCFS 跨规模检验。仅用标准库，python3 growth.py 输出目录。

n>=69，N<=191。固定空系统、同速服务器、独立指数服务、泊松到达，
从同一起算规则计至全批完成。事件为 T_N >= (17/2) T_n。
由主报告附录中的解析界枚举端点，不拟合服务率，不生成随机样本。
"""
import csv
from decimal import Decimal as D, localcontext, ROUND_CEILING
from pathlib import Path
import sys

N, n = 191, 69
r = D('8.5')

def exp_upper(x):
    # Decimal.exp 与 sqrt 按最近值舍入，再往上放一个单位。
    return D(x).exp().next_plus()

def sqrt_upper(x):
    return D(x).sqrt().next_plus()

def rows():
    with localcontext() as c:
        c.prec, c.rounding = 44, ROUND_CEILING
        assert N * (D(5)/4)**N < D(48).exp().next_minus()
        z = D(37)
        p = N * exp_upper(48-r*z/5) + exp_upper(D('0.8')*z) * (D(5)/9)**68
        q = N * exp_upper(48) * (D(10)/27)**68
        yield ('0<b≤5',0,5,p,q)
        for k in range(5,n+1):
            for h in ([k,k+1] if k<n else [n]):
                b=D(h)
                a=N * exp_upper(D(240)/b)
                g=(b/(b+r))**(n-k)
                # b 固定时，小规模末 k 项的最长耗时用两种办法控制。
                v=g * (D(k)/(k+r))**k * sqrt_upper((r/(k+r))**17)
                w=g
                for i in range(1,k+1):
                    w *= D(i)/(i+r)
                yield ('k≤b≤k+1' if k<n else 'b≥69',k,h,2*sqrt_upper(a*v),a*w)

def main(folder):
    folder.mkdir(exist_ok=True,parents=True)
    grid=list(rows())
    assert len(grid)==130
    for i,t in [(3,'0.000459'),(4,'0.000000623')]:
        row=max(grid,key=lambda x:x[i])
        assert row[i]<D(t)
        print('全域最大上界所在区间、k、端点、上界',*row[:3],row[i])
    with localcontext() as c:
        c.prec,c.rounding=12,ROUND_CEILING
        with (folder/'FCFS跨规模上界.csv').open('w',encoding='utf-8-sig',newline='') as f:
            out=csv.writer(f)
            out.writerow(['b的范围','k（0表示未使用）','检查端点或小速率段上端',
                          '任意相关时事件概率上界','两批独立时事件概率上界'])
            for tag,k,b,u,v in grid:
                out.writerow((tag,k,b,+u,+v))
if __name__=='__main__':
    main(Path(sys.argv[1]))

