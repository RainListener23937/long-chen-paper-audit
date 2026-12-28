"""独立复算 [4] 图 7(c) 的 none。横截面、列积分与可见笔画的极端选择。"""
from pathlib import Path
import sys, csv
from itertools import product
import numpy as np
import pymupdf as pdf

source = Path(sys.argv[1])
doc = pdf.open(next(source.glob('文献4_*.pdf')))
page = doc[9]
im = next(i for i in page.get_image_info(xrefs=True) if i['width']==757)
def rgb(pix):
    assert pix.n == 3
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height,pix.width,3).astype(float)
A = rgb(pdf.Pixmap(doc,im['xref']))
assert A.shape==(596,757,3)
# 图框位置。所有图坐标均以嵌图左上为像素 (0,0)。
x0,x1,y0,y1=55.2,738.1,550.2,12.8
def select(a,cut):
    r,g,b = a.transpose(2,0,1)
    y,x = np.indices(r.shape)
    # 只排除右上方的图例。在其余整图中按色相圈出红色，避免紫红线与基线混合。
    return (r-np.maximum(g,b)>cut)&(np.abs(g-b)<=.30*(r-np.minimum(g,b)))&~((x>0.74*r.shape[1])&(y<0.22*r.shape[0]))
def calc(x,y):
    area=np.trapezoid(y,x)
    # 一阶矩按分段线性曲线精确积分。
    moment=np.sum(np.diff(x)*((2*x[:-1]+x[1:])*y[:-1]+(x[:-1]+2*x[1:])*y[1:]))/6
    return area,moment,moment/area
def horizontal(a,cut):
    mask=select(a,cut)
    span=np.flatnonzero(mask.any(axis=1))
    def coords(r):
        v=np.flatnonzero(mask[r])
        # 每行的红色跨距。只取左右两端，未假设高斯拟合。
        return v[0],v[-1]
    left,right=np.array([coords(r) for r in span]).T
    # 各分辨率按像素中心折回嵌图比例。
    y=(span+.5)*A.shape[0]/a.shape[0]-.5
    x=lambda v:1+9*((v+.5)*A.shape[1]/a.shape[1]-.5-x0)/(x1-x0)
    u,v=x(left),x(right)
    h=3*(y0-y)/(y0-y1)
    # 层蛋糕公式，面积等于各水平截宽积分，一阶矩等于端点平方差之半的积分。
    mass=-np.trapezoid(v-u,h)
    mom=-np.trapezoid((v*v-u*u)/2,h)
    return mass,mom,mom/mass
def clamp_center(x,lo,hi,side):
    # 对等距列任意从 [lo,hi] 选高度。以两头邻列高度为零，线性连接。
    # 求 sum((x_i-c) h_i) 的最大或最小值。它关于 c 严格递减。
    l,r=x.min(),x.max()
    for step in range(60):
        m=(l+r)/2
        heights=np.where((x-m)*side >= 0,hi,lo)
        if (heights@(x-m))>0:l=m
        else:r=m
    return (l+r)/2
mask=select(A,5)
cols=np.flatnonzero(mask.any(axis=0))
full=np.arange(cols.min(),cols.max()+1)
stroke=[np.flatnonzero(mask[:,j]) for j in cols]
tops,bots,meds=np.array([(q.min(),q.max(),np.median(q)) for q in stroke]).T
print('none 色带：列范围',cols.min(),cols.max(),'缺列',np.setdiff1d(full,cols))
x=1+9*(full-x0)/(x1-x0)
density=np.maximum(0,(y0-np.interp(full,cols,meds))*3/(y0-y1))
dx=x[1]-x[0]
base=calc(np.r_[x[0]-dx,x,x[-1]+dx],np.r_[0,density,0])
print('按列分段线性积分，面积、一阶矩、质心',base)
print('表 1 的单元格输出', [z[:5] for z in doc[8].get_text('words') if '1.684' in z[4]])
with open('density_8192_columns.csv','w',encoding='utf-8',newline='') as f:
    w=csv.writer(f)
    w.writerow(['column','x_ms','top','bottom','median','visible_density','interpolated'])
    for j,X,v in zip(full,x,density):
        s=cols==j
        w.writerow([j,round(X,9),*(q[s][0] if s.any() else '' for q in [tops,bots,meds]),round(v,9),int(not s.any())])
with open('density_8192_slices.csv','w',encoding='utf-8',newline='') as f:
    w=csv.writer(f)
    w.writerow(['input','threshold','area','first_moment','center_ms'])
    for dpi in [0,144,288,576]:
        a=A if dpi==0 else rgb(page.get_pixmap(dpi=dpi,clip=pdf.Rect(im['bbox']),alpha=False))
        for cut in [5,15,30,45,60]:
            r=horizontal(a,cut)
            print('水平截面',dpi,cut,*[round(float(v),7) for v in r])
            w.writerow([dpi if dpi else 'native',cut,*[round(float(v),9) for v in r]])

with open('density_8192_envelope.csv','w',encoding='utf-8',newline='') as f:
    w=csv.writer(f)
    w.writerow(['extra_vertical_pixels','xaxis_shift_bound','min_center_ms','max_center_ms','min_gap_to_rounded_table'])
    for pad in [0,1,2,3,5]:
        # 每列允许在最上和最下着色像素之外再各放宽 pad 行。
        # 缺色的列不插值，允许取 0 到整张图的上限。可见段两端以外的线为零。
        lo=np.zeros(len(full));hi=np.full(len(full),y0-y1+pad)
        lo[cols-full[0]]=np.maximum(0,y0-bots-pad)
        hi[cols-full[0]]=np.maximum(0,y0-tops+pad)
        for shift in [0,1,2]:
            # 两个横轴端点可各自误差 ±shift。区间内每个横坐标都随两端右移而减小。
            low=clamp_center(x,lo,hi,-1)-shift*9/(x1-x0)
            high=clamp_center(x,lo,hi,1)+shift*9/(x1-x0)
            result=[pad,shift,round(low,8),round(high,8),round(1.6835-high,8)]
            print('整笔画可选区间',*result)
            w.writerow(result)



# 假设表含所有记录、图只画保留记录且保留其均值，按文中向外取整后的数值核对删样解释。
from decimal import Decimal as D, ROUND_CEILING
a,b,N = D('1.54778'), D('1.6835'), D(12000)
assert D(str(result[3])) <= a
for limit, expected in [('10', 193), ('2.2', 2498)]:
    least=N*(b-a)/(D(limit)-a)
    print('剔除记录均值上限',limit,'最少条数',least.to_integral_value(rounding=ROUND_CEILING))
    assert least.to_integral_value(rounding=ROUND_CEILING)==expected
required=a+(b-a)/D('.01')
assert required==D('15.11978')
print('假设剔除 1% 时被剔除记录的最小均值（毫秒）',required)
