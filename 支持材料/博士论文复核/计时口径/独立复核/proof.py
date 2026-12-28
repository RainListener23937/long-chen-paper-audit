"""单一清单逐档追加。运行 python3 -B proof.py 项目根目录。先运行 read.py。
只读取博士论文原图和既有定标。未执行 prefix.py。"""
from pathlib import Path
from math import ceil
import sys, csv
here=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root/'支持材料'/'博士论文复核'/'曲线溯源'/'七档刻度'))
import rp

def black():
    # 以原标记内一点开始，向上下搜寻中央3列的相连深色段
    out=[]
    for j,y in enumerate((1648,1619,1576,1520),3):
        x=round(rp.X[j]); d=rp.d[:,x-1:x+2].mean(axis=1)
        rows=set()
        for k in range(80,121):
            assert d[y]>=k
            a=b=y
            while d[a-1]>=k:a-=1
            while d[b+1]>=k:b+=1
            rows.add((a,b))
        assert len(rows)==1
        a,b=rows.pop()
        # 标记落点在行段中点上下半行内。sy<0，用中点减半行作纵值上界。
        high=ceil(((a+b-1)/2-rp.by)/rp.sy)
        print('黑方',x,a,b,high)
        out.append(high)
    return out

def certificate(row):
    # 高度的上界、下界均已向外取整数。只用名义档位的到达次序，不限实际间隔。
    q0,q1,q2,q,f0,f1,f2,f,l=row
    A=f0-q0; B=f1-q1; G=f2-q2
    # F 各段严格延长用前段 F<=2Q，避免使用更多读数
    assert f1>2*q0 and f2>2*q1 and f>2*q2
    # j 若为旧项，u+p_j<=q2，故 L<=q+q2。否则最后 span 时间全部 m 台须做新增。
    span=l-q-q2
    assert span>0
    added=191-159
    assert added-1==31
    R=2*(2*q-f)          # 红末项及先前所有的到达上界
    assert R>=0
    # V <= (2q-l)m - (2l-3q)，这里 u<=2(2q-l)，p_j>=l-q-u/2
    J=2*l-3*q
    assert J>0
    # t=G+r_h。逐一检查全忙、M 中每项的 C 上界、i 与 h 的额外扣除。
    # S_h 的范围为 B+r_h 到 q1+r_h/2，均为仿射，端点足够。
    Cmin=B-A; Cmax=q1+R//2-A
    H=min(Cmin-(G-B),f1-G-R)
    # S_h 的上下两式亦要求 r_h<=2(q1-B)，故只在相交区间核对。
    for r in (0,min(R,2*(q1-B))):
        t=G+r
        for s in (B+r,q1+r//2):
            c=s-A
            if not (R<=s<=t and c>=q0 and c>=t-s and H<=min(c-(t-s),f1-t)):
                return [span,R,0,0,0,0,'前提不足']
    if G-R//2<Cmax or H<0:
        return [span,R,0,0,0,0,'前提不足']
    # p_i>=G-R/2>=C，p_h+C>=f1-A。
    v=G-q1+A
    b=f1-A+H
    # 对 M 是否含 i,h 作四种核对。若 M 未满，空槽只会减小已做工作。
    for inside_i in (0,1):
        for inside_h in (0,1):
            for r in (0,min(R,2*(q1-B))):
                for s in (B+r,q1+r//2):
                    c=s-A; t=G+r
                    gain_i=c if inside_i else G-R//2
                    gain_h=c-(t-s) if inside_h else f1-t
                    for m in range(max(inside_i+inside_h,1),32):
                        # V >= mG+B_old-mC-X_h+gain_i+gain_h
                        # B_old-X_h >= p_h-m(q1-S_h)
                        lower=m*G-m*c+(f1-s)-m*(q1-s)+gain_i+gain_h
                        assert lower>=v*m+b,(row,lower,v*m+b,R,r,s,c,t,gain_i,gain_h,H,m)
    gap=2*q-l-v; rhs=b+J
    # 对所有可能的 m 逐个检验
    margin=min(rhs-gap*m for m in range(1,32))
    return [span,R,gap,rhs,margin,(rhs+gap-1)//gap if gap>0 else 0,'排除' if margin>0 else '未排除']

cap=black()
assert cap==[556,884,1363,1993]
with (here/'edges.csv').open() as f:
    tab=[list(map(int,row)) for row in list(csv.reader(f))[1:]]
assert list(range(20,51))==[row[0] for row in tab]
with (here/'audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow('阈值 方法 蓝线至少全忙时长 红末项到达上界 m系数 必要常数 最小缺口 至少机器数 判定'.split())
    for k,*z in tab:
        for method,c in [('笔画',z),('黑方',cap+z[4:])]:
            ans=certificate(c)
            if method=='黑方':assert ans[-1]=='排除'
            if method=='笔画' and k==36:
                # 额外检验。若 j>=a，取蓝末项等待的最后一段。
                # a 之前的每项到 S_a 前在红线最多做 e。故除 a 外，这段全可向红线 X 收费。
                q0,q1,e,q,f0,f1,f2,f,l=z
                span,R,gap,rhs=ans[:4]
                assert (span,R,gap,rhs)==(161,348,95,2740)
                assert q+R//2-(f2-e)<=e
                pa=f-q-R//2
                assert pa==1652
                assert all(span*(m-1)>m*(2*q-f)-pa for m in range(1,32))
                # 故 j<a，u<=R。V<=m(2q-l)-q+R。旧截距 2l-3q 替换为 q-R。
                assert rhs-(2*l-3*q)+q-R==3330>gap*31
                print('另用 j<a 排除',k,gap,3330)
            if method=='笔画' and k==37:assert z[:4]==tab[16][1:5] and all(a>=b for a,b in zip(z[4:],tab[16][5:]))
            if k>=38:assert ans[-1]=='排除'
            if k in (20,36,38,40,50):print(k,method,ans)
            if (k,method)==(40,'笔画'):assert ans[:6]==[165,320,85,2781,146,33]
            w.writerow([k,method]+ans)
