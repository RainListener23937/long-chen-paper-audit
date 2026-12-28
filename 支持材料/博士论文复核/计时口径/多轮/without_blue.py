"""只用末档红黑、前一档黑线且黑线末开工含最长项的补充证明。
读取 Python 3 标准库。可选参数为项目根目录。
"""
import csv,sys
from fractions import Fraction as Q
from pathlib import Path
from itertools import product
from shortest import run

def constants(m,d):
    # k=0 时最长项在旧段，可沿用 k=1 且 C=m-1 的界。
    cases=[(0,Q(m-1))]
    for k in range(1,min(d,m)+1):
        cases.append((k,min(Q(m-1), d-k+Q(m,k))))
    a=max([Q(1,2)]+[(k-1)*c/(m*c+k-1) for k,c in cases if k>=1])
    b=max(0,Q(m-1,m)-Q(m+1,m)*a)
    # H=min(M,q)。q 增大会使结论更宽，故只须检验 q=H。
    # 固定 M>0 后，D<=min(X,Cs)。对任意 X>=0，D-a*s 在 s=X/C 取最大。
    # 此时余下不等式关于 H/M 在 [0,1] 上线性，两个端点足够。
    for k,c in cases:
        assert 0<a<1<=c
        for h in ([Q(1)] if k==0 else [Q(0),Q(1)]):
            x=(k-1+(m-k)*h)/m
            s=x/c
            assert min(x,c*s)<=a*(1+s)+b*h
    return a,b

def verify(d,f,q,q0):
    rows=[]
    for m in range(2,191):
        a,b=constants(m,d)
        rows.append((a*q+b*q0,m,a,b))
    cap,m,a,b=max(rows)
    assert cap<f-q
    print(f"新增至多 {d} 项，最宽界 m={m} 台，系数 {a}、{b}，差额上界 {cap}≈{float(cap):.6f}，图上差额至少 {f-q}，缺口 {float(f-q-cap):.6f}。")
    return cap
def example(p,m):
    n=len(p)
    idx=list(range(n))
    sorted_ids=sorted(idx,key=p.__getitem__)
    short=sorted_ids[:-m]
    long=sorted_ids[-m:]
    M=max(p)
    tm,q=run(p,m,sorted_ids)
    s=max(tm)
    assert M+s==q
    z,f=run(p,m,idx)
    B=sum(p[k] for k in short)
    assert B<=m*s
    for d in range(1,n):
        cut=n-d
        old=max(p[:cut])
        k=sum(i>=cut for i in long)
        H=min(M,old)
        X=Q((k-1)*M+(m-k)*H,m)
        assert f-q<=X
        t=z[cut]
        if k:assert k*t<=B
        c=min(Q(m-1), d-k+Q(m,k)) if k else Q(m-1)
        for i in long:
            assert z[i]<=B
            assert z[i]<=t+s+(d-k)*s
            assert z[i]+p[i]-q<=c*s
        for i in short:
            assert 2*(z[i]+p[i]-q)<=q

def main():
    data={40:(3832,1996,1370),38:(3826,1996,1370),36:(3826,2000,1370)}
    if len(sys.argv)>1:
        path=Path(sys.argv[1])/"支持材料"/"博士论文复核"/"计时口径"/"读数"/"笔画阈值.csv"
        with path.open(encoding="utf-8-sig") as f:
            src={int(r["亮度差"]):tuple(int(r[c]) for c in ["F190下","Q190上","Q160上"]) for r in csv.DictReader(f)}
        assert all(src[k]==v for k,v in data.items())
    for a,args in data.items():
        print("亮度差",a)
        bound=verify(32,*args)
        if a==40:assert bound==Q(2589317,1434)
    verify(30,*data[40])
    n=0
    for p in product((1,2,5),repeat=7):
        for m in range(2,7):
            example(p,m)
            n+=1
    print(n,"组时长与机器数组合，逐组检验 6 种新旧分法。")
if __name__=="__main__":main()
