"""验证最长项最后开工时的平均界。全称证明见正文，有限遍历另查边界。"""
import csv
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import sys

def run(p,m,order):
    avail=[0]*m
    start=[0]*len(p)
    for i in order:
        start[i]=min(avail)
        avail[avail.index(start[i])]+=p[i]
    return start,max(avail)

def check(p,m):
    n=len(p)
    idx=list(range(n))
    start_f,F=run(p,m,idx)
    start_l,L=run(p,m,idx[::-1])
    sorted_j=sorted(idx,key=p.__getitem__)
    start_q,q=run(p,m,sorted_j)
    s=max(start_q)
    M=max(p)
    assert q==s+M
    top=sorted(sorted_j[-m:])
    short=sorted_j[:-m]
    B=sum(p[i] for i in short)
    k=top[m//2]
    assert max((p[i] for i in short),default=0)<=s
    assert m*(start_f[k]+start_l[k])<=2*B<=2*m*s
    for jset,st in [(idx,start_f),(idx[::-1],start_l)]:
        other=jset[jset.index(k)+1:]
        b=sum(p[j] for j in other if j in short)
        for j in top:
            assert st[j]<=min(B,st[k]+s+b)
    assert F+L<=2*q+(m+2)*s
    assert m*(F-q)<=(m-1)*M
    # 检验新增项不超过 m+2 的补充情形，旧清单任一黑线均不低于最长旧项。
    for added in range(1,min(m+2,n-1)+1):
        prev=max(p[:-added])
        if added<=m:assert L<=q+prev
        assert L<=q+max(prev,s)
def verify(a,f,l,q,q0):
    assert l>q+q0
    # 新增最多 32 项。m=31 时若蓝线末项是新增的，至多一项需要等待。
    # 该项若长，则先开工的 31 项里有短项，最多等 s；若短则最多花 s。
    # 两种情形都有 L <= M+s=q。故 m=31 时仍有 L<=q+Q160。
    # m=30 时若蓝线末项长，其等候期间总在做短项。
    # 新增段有 k<=29 个其他长项，合计短项至多 31-k 个，
    # 至少 30-k 台在做短项，等候 <= (31-k)/(30-k)*s<=2s。
    # 若蓝末项短，等待 <=q。两种情形均有 L<=q+s 或 L<=q+Q160。
    # 因此 m=30,31 均有 L<=q+Q160+s。标准页只需 m>=32 的原界。
    bounds=[]
    for m in range(2,32):
        s=q-Q(m,m-1)*(f-q)
        upper=2*q+(m+2)*s
        bounds.append((upper,m,s))
    up,m,s=max(bounds)
    print("亮度差",a,"m>=32 时蓝线最多",q+q0,"m<=31 时最大和上界",float(up),"对应 m",m,"s",float(s),"缺口",float(f+l-up))
    if f+l<=up:print("该亮度差的基本界尚不足，以下再用蓝线排除 30 和 31 台。")
    if a==40:
        assert (up,m,s,f+l-up)==(Q("7252.4"),31,Q("98.8"),Q("110.6"))
    # 另按 m=30,31 的补充论证核对较淡线身。
    assert all(l>q+q0+z for _,k,z in bounds if k>=30)
    up2,m2,s2=max(bounds[:-2])
    assert up2<f+l
    print("另排除 m=30,31 后，两线和至多",up2,"缺口",f+l-up2)
def main():
    rows={40:(3832,3531,1996,1370),38:(3826,3531,1996,1370)}
    if len(sys.argv)>1:
        path=Path(sys.argv[1])/"支持材料"/"博士论文复核"/"计时口径"/"读数"/"笔画阈值.csv"
        with path.open(encoding="utf-8-sig") as f:
            src={int(r["亮度差"]):tuple(int(r[c]) for c in ["F190下","L190下","Q190上","Q160上"]) for r in csv.DictReader(f)}
        assert all(src[k]==v for k,v in rows.items())
    for a,r in rows.items():verify(a,*r)
    num=0
    for p in product((1,2,4),repeat=8):
        for m in range(2,7):
            check(p,m)
            num+=1
    print("有限例子逐调度检查通过，共",num,"组。")
if __name__=="__main__":main()
