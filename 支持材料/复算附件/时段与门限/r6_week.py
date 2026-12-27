"""[6] 第303页，日曲线和六个门限不能确定一周误差的最优系数。
需同目录的 r6_threshold.py、r6_polyline.py。只输出相容性证书，不输出模拟原始记录。
运行 python3 -B r6_week.py 论文目录或PDF 输出目录
"""
from itertools import accumulate
import numpy as np
import r6_threshold as t
from r6_polyline import allowed, slopes, ycoord

M = 10**6
DAY = 288
A = 10_000      # 扰动幅度上限，单位 1e-6
INF = 10**12

def gaps(i):
    if i < 140: return 1300
    if i < 147: return 1100
    if i < 200: return 1000
    if i < 202: return 1100
    if i < 204: return 1200
    if i < 262: return 1300
    return 1100 if i == 262 else 1000

def path(images,table,levels=(1000,1100,1200,1300),pins=None):
    """沿用整条连线条件。在可行路径中选相邻差平方和最小的一条，给出构造例。"""
    d = np.minimum(*images.values())
    rows = {}
    val = {}
    for i in range(1,DAY+1):
        if i in t.SLOTS:
            rows[i] = [[(93,590)],[(93,590)]]
        else:
            # 端部刻线会干扰两色的自动分组，只以图示两条带分开。
            rows[i] = [[(93,185)],[(271,380)]]
        for ink in (d,*images.values()):
            r,b = t.bands(ink,i)
            for j in (0,1):
                rows[i][j] = t.intersect(rows[i][j], (r,b)[j] if i in t.SLOTS else r+b)
        if pins is None:
            red,blue = (allowed(rows,i,j,table) for j in (0,1))
        else:
            # 仅用于同期间隔的反例。不给图示值乘0.95另加表列约束。
            def subset(j):
                h=np.array([pins[i][j]]) if i in pins else np.arange(6500,10001)
                y=ycoord(h)
                return h[np.logical_or.reduce([(a*10_000<=y)&(y<=b*10_000)for a,b in rows[i][j]])]
            red,blue=subset(0),subset(1)
        if 97 <= i <= 264:
            step=levels[(gaps(i)-1000)//100]
            red = np.intersect1d(red,blue+step)
            blue = red-step
        val[i] = red,blue
    index,prev = {},{}
    def extend(order,colors,cost=None):
        if cost is None:
            cost = np.zeros(len(val[order[0]][colors[0]]),dtype=np.int64)
        for i,k in zip(order,order[1:]):
            ok = True
            edge = 0
            for j in colors:
                u,v = val[i][j],val[k][j]
                ok = ok & slopes(d,i,k,u,v,70)
                edge = edge + (u[:,None]-v[None,:])**2
            if i == 1: ok &= edge==0    # P1=P2，初值可取 H1
            y = np.where(ok,cost[:,None]+edge,INF)
            prev[i,k,colors[0]] = y.argmin(0)
            cost = y.min(0)
        return cost
    left  = sum(extend(range(1,98),[j]) for j in (0,1))
    right = sum(extend(range(DAY,263,-1),[j]) for j in (0,1))
    result = extend(range(97,265),[0,1],left) + right
    assert result.min()<INF
    index[264,0] = int(result.argmin())
    def back(order,j):
        for i,k in zip(order,order[1:]):
            index[k,j] = prev[k,i,j][index[i,j]]
    back(range(264,96,-1),0)
    for i in range(97,265): index[i,1] = index[i,0]
    for j in (0,1):
        back(range(97,0,-1),j)
        back(range(264,DAY+1),j)
    z = np.array([[val[i][j][index[i,j]] for j in (0,1)] for i in range(1,DAY+1)])
    assert (z[0]==z[1]).all()
    for i in range(1,DAY):
        for j in (0,1):
            assert slopes(d,i,i+1,z[i-1:i,j],z[i:i+1,j],70).item()
    if pins is None:
        for i in t.TIMES:
            for j in (0,1):
                assert abs(95*z[i-1,j]-100*round(table[j,i][0][2]*10000))<50
    print('日曲线相容例，两色相邻差平方和，单位 1e-8',int(result.min()))
    return z*100  # 1e-6

def baseline(z):
    """若图上是 H，返回 P 的逐时段外界。整数的一个单位代表 1e-12。"""
    lo = hi = int(z[0])*M
    result = []
    for u in z:
        result.append((lo,hi))
        lo = (7*lo+13*int(u)*M)//20
        hi = (7*hi+13*int(u)*M+19)//20
    return np.array(result,dtype=np.int64)

def family(z,chart,j,table):
    """给出 13*1e6*H = h0 + k*w。第1、2天改动相反，k 从 0 到 10000。"""
    repeated = np.tile(z,7)
    if chart == 'P':
        h0 = 20*np.roll(repeated,-1)-7*repeated
        pred = np.repeat((repeated*M)[:,None],2,axis=1)
    else:
        pred = baseline(repeated)
        u = np.zeros_like(repeated)
        for slot in t.TIMES:
            i = 6*DAY+slot-1
            # 第七天该期预测调至与表列门限相容，第六天做相反改动。
            u[i] = z[slot-1]-(pred[i,0]+M//2)//M
            u[i-DAY] = -u[i]
        h0 = 13*repeated + 20*np.roll(u,-1)-7*u
        pred += u[:,None]*M
    i = np.arange(1,DAY+1)
    v = (-1)**i
    v[(i<10)|(i>70)|(i==50)] = 0
    change = np.outer([1,-1,0,0,0,0,0],v).ravel()
    w = 20*np.roll(change,-1)-7*change
    assert h0[0]==13*z[0] and w[0]==0
    for slot in t.TIMES:
        i = 6*DAY+slot-1
        assert np.all(change[slot-1::DAY]==0)
        q = round(M*M*table[j,slot][0][2])
        assert max(abs(95*pred[i]-100*q)) < 100*M*M//20_000
    for k in (0,A):
        h = h0+k*w
        pp = pred + k*change[:,None]*M
        if chart=='H':
            assert (h.reshape(7,DAY).sum(0)==7*13*z).all()
            assert (h[2*DAY:3*DAY]==13*z).all()
        else:
            assert (pp[:,0].reshape(7,DAY).sum(0)==7*M*z).all()
            assert (pp[2*DAY:3*DAY,0]==M*z).all()
        assert h.min()>13*M//2 and h.max()<13*M
        # 检查所有两个端点的 H 都高于预测的 95%。中间情形由线性给出。
        assert (100*h*M>95*13*pp[:,1]).all()
    return h0,w

def sse(h):
    """E(r)=sum e_i^2，r=1-alpha，e_i=d_i+r*e_(i-1)，d_i=H_i-H_(i-1)。
    (1-r²)E(r) 的系数由自相关减去末端截断的卷积。只用整数。
    """
    v = np.diff(h,prepend=h[0])[::-1]
    n = len(v)
    assert int(np.max(abs(v)))**2*n < 2**63
    c = np.correlate(v,v,'full')[n-1:].tolist()+[0]*(n-1)
    for k in range(1,n): c[k] *= 2
    for k,a in enumerate(np.convolve(v,v)[:-2],2): c[k] -= int(a)
    for k in range(2,len(c)): c[k] += c[k-2]
    assert c[0]==sum(int(x)**2 for x in v)
    assert sum(c)==sum(int(x)**2 for x in h-h[0])
    return c

def positive_second(c):
    """验证 E'' 在 [0,1] 正。反复取系数前缀和，要求每一轮末项为正。"""
    z = [i*(i-1)*a for i,a in enumerate(c) if i>=2]
    for k in range(11):
        if min(z)>0: return k
        z = list(accumulate(z))
        assert z[-1]>0
    raise AssertionError('前十轮未证实正性')

def deriv_sign(c,alpha_pct):
    """精确取 dE/dalpha 在给定百分位的符号。"""
    z,den = 0,1
    for k in range(len(c)-1,0,-1):
        z = (100-alpha_pct)*z-k*c[k]*den
        den *= 100
    return int(z>0)-int(z<0)

def evaluate(h0,w):
    # k=A*t, 0<=t<=1，E_t=(1-t)^2*E0+t(1-t)*cross+t²*E1
    c0,c1,c2 = (sse(h) for h in (h0,h0+A*w,2*h0+A*w))
    cross = [c-a-b for a,b,c in zip(c0,c1,c2)]
    order = [positive_second(c) for c in (c0,cross,c1)]
    assert [deriv_sign(c,65)for c in (c0,c1)]==[-1,1]
    assert deriv_sign(c0,85)<0 and deriv_sign(c1,54)>0
    # 以下近似值只给出幅度和误差的量级。存在性、最优性由上面的整数运算证明。
    def deriv(c):
        return -np.polynomial.polynomial.polyval(.35,[k*v for k,v in enumerate(c) if k])/(13*M)**2
    a,b,c = map(deriv,(c0,cross,c1))
    k = A*(-b+np.sqrt(b*b-4*a*c))/(2*c-b+np.sqrt(b*b-4*a*c))
    # 独立用逐时段递推检查三处导数
    for amp,want in [(0,a),(A,c),(k,0)]:
        h=(h0+amp*w)/(13*M)
        e,g,value = 0.,0.,0.
        for x in np.diff(h):
            g,e = e+.35*g, x+.35*e
            value -= 2*e*g
        assert abs(value-want)<1e-10
    return [*order,round(a,8),round(c,8),round(k/M,9)]

def report(pdf,out):
    images,table=t.raw(pdf)
    z=path(images,table)
    rows=[]
    for chart in ('P','H'):
        for j,name in enumerate(t.NAMES):
            h,w = family(z[:,j],chart,j,table)
            result = evaluate(h,w)
            print(chart,name,result)
            rows.append([chart,name,*result])
    t.save(out,'周拟合可辨性.csv',
       '日曲线 类别 端点零前缀次数 交叉项前缀次数 端点一前缀次数 零扰动时导数 满扰动时导数 使0.65最优的预测扰动幅度约',rows)

if __name__=='__main__':
    report(*t.args())
