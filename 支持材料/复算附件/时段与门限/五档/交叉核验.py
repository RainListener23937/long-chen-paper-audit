"""独立检查五档.py 的结论，不导入其函数。
用半行穷举检查标记，逐组枚举五个整行代表，按相反方向求错位下界。
给出的相容位置另用直线与每个着色像素邻域的交集验证。
用法 python3 -B 交叉核验.py 论文目录或PDF [已生成的读数目录]
"""
import sys
import csv
from pathlib import Path
from fractions import Fraction as F
from itertools import product
from io import BytesIO
import numpy as np
from PIL import Image
from pypdf import PdfReader

root=Path(__file__).resolve().parent
data=Path(sys.argv[2])if len(sys.argv)>2 else root/'读数'
p=Path(sys.argv[1])
if p.is_dir():
    p,=p.glob('文献6*.pdf')
doc=PdfReader(p)
pg=doc.pages[10]
obj=pg['/Resources']['/XObject']['/Im0']
jpeg=np.asarray(Image.open(BytesIO(obj.get_data())),float)
clr=255-np.rint(jpeg[:,:,1]*jpeg[:,:,3]/255)
alt=255-np.asarray(pg.images[0].image.convert('RGB'))[:,:,1].astype(int)
hi=np.maximum(clr,alt)
lo=np.minimum(clr,alt)
slots=list(range(6,283))
x={i:81+819*i/288 for i in slots}
def read(name):
    with Path(name).open(encoding='utf-8-sig',newline='')as f:
        return list(csv.reader(f))[1:]


def endpoints(z):
    """所有限制端点都是整行。取半行点后任一内部空隙都能看见。"""
    out=[]
    for y in z:
        if out and out[-1][1]==y-0.5:
            out[-1][1]=y
        else:
            out.append([y,y])
    assert all(float(a).is_integer()and float(b).is_integer()for a,b in out)
    return '|'.join(f'{int(a)}..{int(b)}'for a,b in out)


def raw_marks(i):
    # 对每个半行高度直接判定四臂和中心是否都有像素。
    xx=np.arange(921)-x[i]
    center=np.flatnonzero((lo[93:591,abs(xx)<=1]>=100).any(axis=1))+93
    trial=np.unique([2*center+s for s in (-2,-1,0,1,2)])/2.
    sides=[]
    for sign in (1,-1):
        u=np.flatnonzero((lo[93:591,(1<=sign*xx)&(sign*xx<=7)]>=50).any(axis=1))+93
        sides+=u.tolist()
        dy=u[:,None]-trial[None,:]
        trial=trial[((dy>=2)&(dy<=6)).any(axis=0)&((dy>=-6)&(dy<=-2)).any(axis=0)]
    pivot=(min(sides)+max(sides))/2
    return trial[trial<pivot],trial[trial>pivot]


marks={i:raw_marks(i)for i in slots}
dur={}
found={}
for a,red,blue,h,k in read(data/'五档归属.csv'):
    i=int(a)
    u,v=marks[i]
    assert endpoints(u)==red and endpoints(v)==blue
    z=np.unique(v[:,None]-u[None,:])
    assert endpoints(z)==h
    dur[i]=set(map(int,z[z==np.floor(z)]))
    if k:
        found[i]=int(k)-1
assert set(found)==set(range(73,277)) and len(dur)==277
print('277 期两色半行扫描、间距区间一致')

# 若实数属于闭区间 [a,b]，且 a、b 都是整数，则向上、向下取整仍在其内。
# 因此只看中央 120 期的标记，穷举五个整行代表可同时保住每一档的两个极端。
core=range(85,205)
anchor=[dur[j]for j in (147,200,202,100,95)]
assert len(set.union(*anchor))==sum(map(len,anchor))
covers={v:sum(1<<(j-85)for j in core if v in dur[j])for v in set.union(*anchor)}
full=(1<<120)-1
tuples=[(a,b,c,d,e)for a,b,c,d,e in product(*anchor)
        if (covers[a]|covers[b]|covers[c]|covers[d]|covers[e])==full]
C=[(min(s),max(s))for s in zip(*tuples)]
assert C==[(184,186),(202,206),(220,224),(239,242),(255,261)]
print('保住中央 120 期的整数组数',len(tuples),'逐档端点',C)


def allowed(i,k):
    # 投影是整端点闭区间之并，因此最小、最大行也可在整数点上达到。
    red,blue=marks[i]
    d=blue[:,None]-red[None,:]
    ok=(C[k][0]<=d)&(d<=C[k][1])
    return red[ok.any(0)],blue[ok.any(1)]


def absent(col,row,m):
    assert lo[row,col]>=50
    for t in slots:
        if abs(x[t]-col)<=5.5:
            for z in m[t]:
                assert not (min(z)<=row+5.5 and max(z)>=row-5.5)
        if t<282 and x[t]-2<=col<=x[t+1]+2:
            for j in [0,1]:
                a,b=m[t][j],m[t+1][j]
                assert min(min(a),min(b))>row+2 or max(max(a),max(b))<row-2


opts={(i,k)for i in range(72,278)for k in range(5)if len(allowed(i,k)[0])}
for a,b,_,__,col,row,l in read(data/'五档反证.csv'):
    i,k=int(a),int(b)-1
    absent(int(col),int(row),{**marks,i:allowed(i,k)})
    opts.remove((i,k))
assert not ({(i,k)for i,k in opts if i in (72,277)})
assert opts-set(found.items())=={(90,2),(97,4),(268,1)}
# 第 90、97、268 期的附加检查
z90=allowed(90,2)[1]
ratio=F(337.5-x[90])/F(x[91]-x[90])
low=(1-ratio)*int(min(z90))+ratio*int(min(marks[91][1]))
high=(1-ratio)*int(max(z90))+ratio*int(max(marks[91][1]))
assert np.max(lo[int(np.ceil(low-1)):int(np.floor(high+1))+1,337:339])<60
assert max(dur[97])==255 and (96,4)in opts
absent(351,533,{**marks,96:(marks[96][0],marks[96][1][marks[96][1]<=max(marks[96][0])+255])})
s={**marks,268:allowed(268,1)}
for i,cap,col,row in [(267,227,838,233),(269,224,849,230)]:
    assert [k for j,k in opts if j==i]==[0]
    red,blue=marks[i]
    absent(col,row,{**s,i:(red[red<=cap],blue)})
    s[i]=red,blue[blue>=cap+C[0][0]]
absent(843,400,s)
print('所有像素反证及三处联合反证复核通过，204 期全部定档')

# 另一方向求区间打点数，并同时验证文件中每组给出的不交证书。
used=set()
mincnt=204
for a,b,n,certificate in read(data/'五档错位.csv'):
    a,b,n=int(a),int(b),int(n)
    ix=list(map(int,certificate.split()))
    assert len(set(ix))==len(ix)==n and min(ix)>=0 and max(ix)<204
    intervals=[(marks[b+t][1][0]-marks[a+t][0][-1],
                marks[b+t][1][-1]-marks[a+t][0][0])for t in range(204)]
    subset=sorted(intervals[i]for i in ix)
    assert all(v<p for (u,v),(p,q)in zip(subset,subset[1:]))
    right=1000
    cnt=0
    for l,h in sorted(intervals,reverse=True):
        if h<right:
            right=l
            cnt+=1
    assert cnt==n
    used.add((a,b))
    mincnt=min(mincnt,n)
assert used=={(i,j)for i in range(6,80)for j in range(6,80)if i!=j}
assert mincnt==9
print('错位数量',len(used),'最小下界',mincnt)

# 正向将每个像素能支持的线段参数区间求并，反向对每个待覆盖像素独立测试。
y={int(i):[F(int(a),10000),F(int(b),10000)]for i,a,b in read(root/'相容示例.csv')}
assert set(y)==set(slots)
for i,t in found.items():
    assert y[i][1]-y[i][0]==F(1844*(10+t),100)
for i,r,b,_,__ in read(data/'五档归属.csv'):
    for q,s in zip(y[int(i)],(r,b)):
        assert any(int(e.split('..')[0])<=q<=int(e.split('..')[1]) for e in s.split('|'))


def clip(i,j,c,v,r):
    # 把线段按单位参数 u 表示，分别与横向、纵向闭区间求交。
    a,b=y[i][j],y[i+1][j]
    s=(F(int(c)-r)-F(x[i]))/F(x[i+1]-x[i])
    t=(F(int(c)+r)-F(x[i]))/F(x[i+1]-x[i])
    if a==b:
        if abs(int(v)-a)>r:
            return 1,0
    else:
        u,w=sorted([(int(v)+r-a)/(b-a),(int(v)-r-a)/(b-a)])
        s,t=max(s,u),min(t,w)
    return max(0,s),min(1,t)


for i in slots[:-1]:
    for j in (0,1):
        a,b=sorted([y[i][j],y[i+1][j]])
        c0,c1=int(x[i]-1),int(x[i+1]+1)
        v0,v1=int(a-1),int(b+1)
        rows,cols=np.where(lo[v0:v1+1,c0:c1+1]>=60)
        covered=0
        for l,h in sorted(clip(i,j,c0+c,v0+v,1)for c,v in zip(cols,rows)):
            if l>covered:
                break
            covered=max(covered,h)
        assert covered==1
rows,cols=np.where(hi[93:591,104:878]>=50)
for c,v in zip(cols+104,rows+93):
    c,v=int(c),int(v)
    near=range(max(6,int((c-81)/2.84375)-3),min(283,int((c-81)/2.84375)+5))
    if any(abs(x[i]-c)<=5.5 and abs(a-v)<=F(11,2) for i in near for a in y[i]):
        continue
    assert any(l<=h for i in near if i<282 and x[i]-2<=c<=x[i+1]+2
               for j in (0,1)for l,h in [clip(i,j,c,v,2)])
print('逐条线段参数裁剪、反向逐像素通过',len(rows))
