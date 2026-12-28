"""独立核对 [6] 表 1 并检验三种强度的曲率界。不是网络测量。
python3 -B intensity.py 项目根目录 输出目录
"""
import sys, re, csv
from math import sqrt, log2, comb
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from pypdf import PdfReader
root=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2])
out.mkdir(exist_ok=True,parents=True)
def save(name,head,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(head.split())
        w.writerows(rows)
assert __debug__
p=PdfReader(next((root/'论文').glob('文献6_*.pdf')))
s=p.pages[11].extract_text()
rows=re.findall(r'(?m)^\s*(50|100|200)\s+(0\.\d{4})\s+0\.(65|78)\s+',s)
assert len(rows)==18
assert [a for a,b,c in rows]==['50','100','200']*6
assert [c for a,b,c in rows]==['65']*9+['78']*9
assert re.findall(r'(\d+) packets\s*/ min',s)==['10','50','100']*2
# 单层极值。设 u=(A+50B)/(A+10B)，导数符号为 50-27u。
u=F(50,27)
v=(9*u-5)/(4*u)
assert 2**7 > 5**3
# 以整数幂验证 log2(v) - 3/7 log2(u) < 11/40
assert v**280 < (2**77)*u**120
bound=F(25,2)*F(11,40)/165
delta=F(1,20000)*F(20,7)
assert bound==F(1,48) and delta==F(1,7000)
print('总界',bound,'舍入',delta,'数值上确界',(log2(v)-3*log2(u)/7)*12.5/165)
record=[]
for j in range(2):
    for i in range(3):
        kind=('DISCOVER','DECLINE')[j]
        vals=[rows[j*9+k*3+i][1] for k in range(3)]
        a,b,c=map(F,vals)
        d1=a-b
        d2=b-c
        r=d2-F(3,7)*d1
        assert r-delta>bound
        record.append((kind,rows[i][0],*vals,f'{float(d1):.4f}',f'{float(d2):.4f}',str(r),
                       f'{float(r):.7f}',f'{float(r-delta):.7f}',f'{float(r-delta-bound):.7f}'))
save('三档检验','报文 时段 H10 H50 H100 前次下降 后次下降 差额精确值 差额 差额舍入下界 超过理论界至少_近似',record)
for r in record: print(*r)
# 另查平稳计数能否得到正数。六抽头 Db3，周期边界，样本方差。
r=sqrt(10)
t=sqrt(5+2*r)
low=np.array([1+r+t,5+r+3*t,10-2*r+2*t,10-2*r-2*t,5+r-3*t,1+r-t])/(16*sqrt(2))
high=low[::-1]*np.array([1,-1,1,-1,1,-1])
assert abs(low@low-1)<1e-13 and abs(high@high-1)<1e-13
def fit(y):
    j=np.arange(1,11)-5.5
    return (float(j@np.log2(y)/(j@j))-1)/2
def example(x):
    tab=[]
    for level in range(10):
        a=np.array([np.roll(x,-i)[::2] for i in range(6)])
        z=high@a
        x=low@a
        tab.append(float(z.var(ddof=1)))
    return tab
samples=[]
n=np.arange(4096)
for name,x in [('前50格为1的序列',(n<50).astype(float)),
               ('周期计数597',np.rint(597*(1+np.cos(2*np.pi*n/4096)))),
               ('周期计数677',np.rint(677*(1+np.cos(2*np.pi*n/4096))))]:
    vals=example(x)
    samples.append([name,*vals,fit(vals)])
assert [round(r[-1],4) for r in samples]==[.2096,.8572,.8791]
# 对称二状态链，每一步以 1/256 翻转。使用总体协方差，无随机抽样。
rho=1-2/256
a=np.array([1.])
tab=[]
for k in range(10):
    scale=2**k
    h=np.zeros(5*scale+1);g=np.zeros_like(h)
    h[::scale]=low;g[::scale]=high
    c=np.convolve(a,g)
    a=np.convolve(a,h)
    z=np.correlate(c,c,'full')[len(c)-1:]
    variance=(z[0]+2*z[1:]@rho**np.arange(1,len(c)))/4
    # 与按时间顺序逐步合计历史协方差相互核对。
    carry=0.;total=0.
    for x in c:
        total+=x*x+2*x*carry
        carry=(carry+x)*rho
    assert abs(variance-total/4)<1e-10
    tab.append(float(variance))
samples.append(['二状态链总体方差',*tab,fit(tab)])
assert .3843<fit(tab)<.3844
save('正值反例_非实测','构造 '+' '.join(f'D{i+1}' for i in range(10))+' H',samples)
for r in samples:print(r[0],r[-1])
