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
p=PdfReader(next((root/'论文与专利').glob('文献6_*.pdf')))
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
# 三档共用同一组层权，带截距拟合。G=g(50/27)，以下比较全部用有理数。
# 32690 G = log2(v^32690/u^14010)，同时夹住 G，便于核对未超界的组。
power = v**32690 / u**14010
assert 2**8968 < power < 2**8969
G_lo, G_hi = F(8968,32690), F(8969,32690)
log5_hi = F(1161,500)
assert G_hi < F('0.274366') and 5**500 < 2**1161

def positive_mass(weights):
    # 回归系数 c_j=w_j(mu-j)/(2 Var)，所用权重先归一化。
    assert all(w >= 0 for w in weights) and sum(w > 0 for w in weights) >= 2
    terms = [(j,F(w,sum(weights))) for j,w in enumerate(weights,1)]
    mu = sum(j*w for j,w in terms)
    var = sum(w*(j-mu)**2 for j,w in terms)
    return sum(w*max(mu-j,0) for j,w in terms)/(2*var)

def outward(x, upper):
    # 下界向下、上界向上保留九位小数，不经浮点运算。
    assert x >= 0
    scale = 10**9
    n = -((-x*scale)//1) if upper else (x*scale)//1
    return f'{n//scale}.{n%scale:09d}'

# 任意固定层权下，sum c_j=0，sum j*c_j=-1/2。以 m=floor(mu) 为界，
# 1/2-a 等于各 |c_j| 乘其到 {m,m+1} 的距离之和，其中 a 为正系数和。
# 故 a<=1/2，且两层以外的 |c_j| 总和至多为 1/2-a。
masses = (positive_mass([1]*10), positive_mass([2**j for j in range(9,-1,-1)]), F(1,2))
assert masses == (F(5,66), F(129664,995329), F(1,2))
fixed = []
for kind,period,h10,h50,h100,*_ in record:
    x,y,z = map(F,(h10,h50,h100))
    d1,d2 = x-y,y-z
    q = d2 - F(3,7)*d1
    qmin = q - delta
    result = [kind,period,outward(qmin,False)]
    for mass in masses:
        exceeds = qmin > mass*G_hi
        assert exceeds or q+delta < mass*G_lo
        result.extend([outward(mass*G_hi,True),'超界' if exceeds else '未超界'])
    joint = ['']*4
    if kind == 'DECLINE' and period == '100':
        # 由 q<=aG 推出 E=1/2-a 的上界。把正、负系数分别集中到 m,m+1，
        # 两步下降量的改变量至多 E log2(5)、E。集中后纵差是横差经同一
        # 递增函数 f(x)=log2[(9-5*2^(-x))/4] 变换而得，0<=f'<=5/4。
        E_hi = F(1,2)-qmin/G_hi
        assert 0 < qmin and 0 < E_hi < F('0.01056')
        d1_hi,d2_lo = d1+F(1,10000),d2-F(1,10000)
        d2_hi = F(5,4)*max(0,d1_hi+E_hi*log5_hi)+E_hi
        assert d2_hi < F('0.06458') < d2_lo
        joint = [outward(E_hi,True),outward(d2_lo,False),outward(d2_hi,True),
                 '超界' if d2_lo > d2_hi else '未超界']
    fixed.append(result+joint)
assert [sum(row[k]=='超界' for row in fixed) for k in (4,6,8,12)] == [6,5,2,1]
save('固定层权检验','报文 时段 差额舍入下界 等权上界 等权判定 2^(-j)上界 2^(-j)判定 '
     '固定层权通用上界 通用界判定 E上界 后次下降舍入下界 联合检验后次下降上界 联合判定',fixed)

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
