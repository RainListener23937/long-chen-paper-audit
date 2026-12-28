"""用 Python 3 标准库复核图 6-3 交换性界。无需联网或随机种子。

python3 -B permutation.py
python3 -B permutation.py 项目根目录
第二种运行另与现有“计时口径/读数/图面外界.csv”核对。
D=20、38 的笔画范围由单独的 outer.py 读原图。
所有涉及大小比较的运算均为整数或有理数，指数取单向级数界。
"""
from fractions import Fraction as Q
from math import ceil
from pathlib import Path
import csv
import sys

N = (7, 30, 70, 100, 130, 160, 190)
# 行依次给出单项上界 u、红线下界 f、前缀和重抽两行权重的百万倍。
# 40 和 38 用黑线的第 1、3 至 7 档与红线第 2 档。
# 20 用红线前三档与黑线后四档。
cases = {
    40: ((37,128,330,559,885,1370,1996), (14,99,356,743,1644,2447,3832),
         (2632,2632,672,-743,-819,-819,-823), (5779,1695,1170,257,-149,-249,-637)),
    38: ((37,128,330,559,886,1370,1996), (14,99,356,743,1643,2447,3826),
         (2632,2632,672,-743,-819,-819,-823), (1822,1822,1433,253,-146,-249,-637)),
    20: ((44,135,381,566,895,1417,2055), (8,93,351,739,1635,2441,3824),
         (2358,2358,147,120,-794,-794,-794), (1795,1795,1081,504,-186,-234,-619)),
}
def exp_up(x):
    x = Q(x)
    term = s = Q(1)
    for k in range(1,33):
        term *= abs(x)/k
        s += term
    if x <= 0:
        return 1/s
    # 余下各项相对上一项的比不超过 x/33。
    assert x < 33
    return s + term*x/(33-x)

def steps(v):
    return [x-y for x,y in zip(v,[0]+list(v[:-1]))]

def verify_columns(u,t,pooled):
    assert all(a>=b for a,b in zip(t,t[1:]))
    assert sorted(u)==list(u)
    # 前缀档位各允许偏移一项。最不利是前六个端点同时左移、末点右移。
    h = steps([n-1 for n in N[:-1]]+[N[-1]+1])
    slack=[]
    for x in u:
        g=[exp_up(-a*x) if x<=cap else Q(0) for a,cap in zip(t,u)]
        # 对重抽的各档逐项选 ±1 中使 h_k(g_k-1) 最大者，覆盖全部 3^7 种。
        if pooled:
            h=[n+(1 if y>1 else -1) for n,y in zip(N,g)]
        slack.append(sum(j*(1-y) for j,y in zip(h,g)))
    assert min(slack)>=0
    return min(slack)

def bounds(u,f,integers,pooled):
    t=[Q(i,10**6) for i in integers]
    d=[max(a-b,0) for a,b in zip(f,u)]
    slack=verify_columns(u,t,pooled)
    min_m=ceil(Q(u[-1],u[-1]-d[-1]))
    results=[]
    # m>=191 时红线没有等待，不会晚于黑线。
    for m in range(min_m,N[-1]+1):
        alpha=Q(m,m-1)
        if pooled:
            lo=[m*alpha*v for v in d]
            hi=[8*u[0]]+[m*v for v in u[1:]]
            # 平均数最大发生在前 j 档取上限、其余取下限的某个角点。
            def ratio(j):
                a=hi[:j]+lo[j:]
                return sum(x*y for x,y in zip(a,t))/sum(a)
            upper=sum(lo)*max(ratio(j) for j in range(8))
        else:
            upper=m*(t[-1]*alpha*d[-1]+sum((a-b)*v for a,b,v in zip(t,t[1:],u)))
        assert upper<0
        results.append((upper,m))
    exponent,m=max(results)
    return min_m,m,slack,exponent,exp_up(exponent)

def check_source(root):
    path=root/"支持材料"/"博士论文复核"/"计时口径"/"读数"/"图面外界.csv"
    with path.open(encoding="utf-8-sig") as f:
        data={(r["策略"],int(r["档位"])):r for r in csv.DictReader(f)}
    u,f=cases[40][:2]
    assert list(u)==[int(data[col,n]["向上取整"]) for col,n in zip("QFQQQQQ",N)]
    assert list(f)==[int(data["F",n]["向下取整"]) for n in N]

def main():
    if len(sys.argv)>1:
        check_source(Path(sys.argv[1]))
    limits={40:(13,170),38:(13,200),20:(2000,13000)}
    for k,(u,f,wt1,wt2) in cases.items():
        # 小档有 s 项，末档有 M 台机器。
        # 若小档机器数不超过 M，min(m_small,s) <= min(M,s)。
        # (M-1)*min(M,s)/M² 在 M=s 前递增，之后递减。
        top=max((Q(191*u[1]*(M-1)*min(M,s),s*M*M),s,M)
                for s in (29,30,31) for M in range(2,191))
        vmax,s,M=top
        gap=f[-1]-u[-1]
        ratio=gap/vmax
        excess=gap-vmax
        net=gap-Q(191*u[1],29)
        assert (s,M)==(29,29)
        if k==40:
            assert ratio==Q(386019,171136)>Q(2255,1000)
            assert vmax==Q(684544,841)<814 and excess>1022 and net>992
        print(f"亮度差 {k}，每项平均工作量至少 {ratio} 倍，约 {float(ratio):.8f}。")
        print(f"等均值差额上界 {vmax}，约 {float(vmax):.8f}。额外计时至少 {float(excess):.8f}，计入早档单位成本后仍差 {float(net):.8f}。")
        for pooled,w in enumerate([wt1,wt2]):
            m0,m,slack,z,p=bounds(u,f,w,bool(pooled))
            print("重抽" if pooled else "前缀",f"m≥{m0}，最宽界在 {m}，列余量至少 {float(slack):.8f}，指数 {float(z):.9f}，概率上界 {float(p):.10g}")
            assert p<Q(limits[k][pooled],10**6)
if __name__=="__main__":
    main()
