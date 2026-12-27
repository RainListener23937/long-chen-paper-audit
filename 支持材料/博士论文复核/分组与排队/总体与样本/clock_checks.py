"""检查总响应时长的反推范围及多轮上界。只用 Python 标准库，无随机数。
运行 python3 -B clock_checks.py [输出目录] [原时间外界 outer.csv]
"""
from fractions import Fraction as Q
from pathlib import Path
from math import ceil
from decimal import Decimal as D,localcontext,ROUND_CEILING
import csv
import sys

# 取已有图 6-3 亮度差至少 40 的七档外界，按千分之一单位向外取。
# 四列依次为 FCFS 下、上界和 LCFS 下、上界。
READS={
    7:(14373,39281,15201,39468),
   30:(99435,127461,98420,124244),
   70:(356135,375700,375517,392166),
  100:(743870,760035,648998,661752),
  130:(1644697,1660006,1452677,1469574),
  160:(2447374,2467493,2247003,2265320),
  190:(3832851,3860934,3531970,3565201),
}
n,N=100,190
C=Q(READS[N][0]+READS[N][2],READS[n][1]+READS[n][3])

def val(x,places=9,upper=True):
    # 最后一位向外舍入
    a=ceil((1 if upper else -1)*x*10**places)*(1 if upper else -1)
    return f'{D(a).scaleb(-places):.{places}f}'

def prob(x):
    if not x:return '0'
    with localcontext() as env:
        env.prec=6
        env.rounding=ROUND_CEILING
        return f'{D(x.numerator)/D(x.denominator):.5E}'

def write(path,header,rows):
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def check_readings(orig):
    with open(orig,encoding='utf-8-sig') as f:
        data=list(csv.reader(f))[1:]
    for u,r in READS.items():
        for k in (0,1):
            [item]=[z for z in data if z[0]=='T'+str(k+1) and int(z[1])==u]
            assert ceil(-Q(item[2])*1000)==-r[2*k]
            assert ceil(Q(item[3])*1000)==r[2*k+1]

def means(out):
    rows=[]
    for k,(a,b,c,d) in READS.items():
        lo=Q(a+c,1000*k*(k+1))
        hi=Q(b+d,1000*k*(k+1))
        until=Q(b+d,1000*(k*k-k+2))
        rows.append([k,*[f'{D(t)/1000:.3f}' for t in (a,b,c,d)],
                     val(lo,upper=False),val(hi),val(until)])
    write(out/'平均工时.csv',['请求数','红时间下界','红时间上界','蓝时间下界','蓝时间上界',
                         '两种提交方式共同下界','同时提交上界','首项执行中到齐上界'],rows)
    for r in rows:print(*r)
    # 对单机的跨档检验。正逆和、红线、蓝线的标准化比值
    for a,b in [(C.numerator,C.denominator),(READS[N][0],READS[n][1]),
                (READS[N][2],READS[n][3])]:
        print('190对100倍数下界',val(Q(a*n*(n+1),b*N*(N+1)),upper=False))
    rows=[]
    for m in range(2,6):
        # 完全正逆序，反推有效时长跨度。假如每档的总耗时除以任务数相同。
        h=N*(N+2*m-1)/(n*C)
        k=(n+2*m-1-h)/(m-1)
        v=k-1
        # 独立同分布下 CV^2 至少为 v，故时长比至少为 1+2v+2sqrt(v(v+1))
        # 用整数二分取下界；v>0。
        def sqfloor(z):
            a,b=0,10**12
            while b-a>1:
                j=(a+b)//2
                if Q(j*j,10**18)<=z:a=j
                else:b=j
            return Q(a,10**9)
        ratio=1+2*v+2*sqfloor(v*(v+1))
        # 首批 m 项先立即执行，余者在首次完工前全部到齐，此时对各位置均值要求相同
        tail=N*(N+2*m-1)-m*(m-1)
        j=(n*(n-m)+2*m*m-tail/C)/((m-1)*(n-m))
        vals=(k,v,sqfloor(v),ratio,j+1,j)
        rows.append([m,*[val(x,upper=False) for x in vals]])
        print('同均值下界',*rows[-1])
    write(out/'多机下界.csv',['机器数','同时提交时长比下界','同时提交独立时方差除均值平方下界',
                     '同时提交独立时变异系数下界','同时提交独立时时长比下界',
                     '首批执行中到齐时长比下界','首批执行中到齐独立时方差除均值平方下界'],rows)

def same_work(out):
    rows=[]
    for m in range(1,6):
        for k in ([8,12,16,27,28] if m==1 else [8]):
            same=C*n*(n+2*m-1-(m-1)*k)/(N*(N+2*m-1))
            first=Q(m*k,n-m+m*k)
            second=Q(m*k,N-m+m*k)
            assert n+m-1-(m-1)*k>=2*m
            early=C*n*(2*m*first+(n+m-1-(m-1)*k)*(1-first))/(N*(2*N*second+(N+m-1)*(1-second)))
            row=[m,k,val(same,upper=False),val(early,upper=False)]
            rows.append(row)
            print('190与100项的每项平均工时之比下界',*row)
    write(out/'经验工时比.csv',['机器数','单批最长与最短时长比上界','同时提交','首批完工前到齐'],rows)

def exp_up(y):
    # 逐步以有理数计算 exp(y) 的上界。用 24 阶以后首个未计项与等比级数控制余项。
    z=abs(y)
    assert z<4
    term=Q(1)
    u=term
    for k in range(1,25):
        term=term*z/k
        u+=term
    if y>=0:
        u+=term*z/25/(1-z/26)
    else:
        u=1/u
    return Q(ceil(u*10**20),10**20)

def tail_upper(terms,t,b):
    # 对 E exp(t sum a_i X_i) 作端点上界，0<=X_i<=1，未知共同均值 theta。
    # 求乘积最大值。对数导数单调下降，把零点夹在 [l,h] 后每个因子各取较大端点。
    v=[(k,exp_up(w*t)-1) for k,w in terms]
    def derivative(q):
        return sum(k*z/(1+q*z) for k,z in v)
    l,h=Q(0),Q(1)
    if derivative(l)<=0:
        h=l
    elif derivative(h)>=0:
        l=h
    else:
        for _ in range(50):
            mid=(l+h)/2
            if derivative(mid)>0:l=mid
            else:h=mid
        assert derivative(l)>=0 and derivative(h)<=0
    upper=exp_up(-t*b/32)**32
    for k,z in v:
        upper*= (1+(h if z>0 else l)*z)**k
    return min(Q(1), Q(ceil(upper*10**13),10**13))

def terms_for(mode,m,K,C=C):
    # 以 R_N/R_n>=C 为事件。W_i 是 [0,1] 内的标准化服务时长。
    # 将两档必要条件合并为每轮 sum a_i W_i 的平均至少为 b。
    H=N*(N+2*m-1)
    if mode=='同时提交':
        G=n*(n+m)
        weights=[(N,Q(1,N)),(n,-C*(n+m-(m-1)*K)/H)]
    else:
        H-=m*(m-1)
        weights=[(m,Q(2*N,H)),(N-m,Q(N+m-1,H))]
        if mode=='首批完工前':
            G=n*(n-m)+2*m*m
            weights += [(m,-C*2*m/H)]
        elif mode=='短间隔':
            G=n*(n+m)-2*(n-1)*m*Q(31,1000)
            weights += [(1,-C*(2*(n+m-i)-(m-1)*(K+1))/H) for i in range(1,m+1)]
        else:raise ValueError(mode)
        weights += [(n-m,-C*(n-(m-1)*K)/H)]
    b=(C*G/H-1)/(K-1)
    assert sum(k for k,_ in weights)==N+n and b>0
    return weights,b

def bounds(out):
    rows=[]
    # t 仅用于压紧同一尾事件的指数矩上界。任意 t>0 都给出有效上界。
    settings={'同时提交':(50,44,36,27,16,45,44,41),
             '首批完工前':(47,38,27,14,1,43,41,39),
             '短间隔':(49,43,35,26,15,45,43,41)}
    for mode,tt in settings.items():
        for (m,K),t in zip([(i,8) for i in range(1,6)]+[(1,u) for u in (12,16,32)],tt):
            weights,b=terms_for(mode,m,K)
            p=tail_upper(weights,t,b)
            row=[mode,m,K,t,*[prob(p**q) for q in (1,3,5,10,11)],prob(min(42*p**11,Q(1)))]
            rows.append(row)
            print(*row)
    for mode,t in [('同时提交',43),('首批完工前',40)]:
        weights,b=terms_for(mode,1,8,Q(73,15))
        p=tail_upper(weights,t,b)
        row=[mode+'_放宽',1,8,t,*[prob(p**q) for q in (1,3,5,10,11)],prob(min(42*p**11,Q(1)))]
        rows.append(row)
        print(*row)
    write(out/'独立重复.csv',['提交条件','机器数','时长比上界','正参数','1轮','3轮','5轮',
                      '10轮','11轮','11轮上界乘42并截到1'],rows)

if __name__=='__main__':
    out=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'读数'
    out.mkdir(exist_ok=True,parents=True)
    if len(sys.argv)>2:check_readings(sys.argv[2])
    print('190与100项的时间和之比至少',C,val(C,upper=False))
    means(out)
    same_work(out)
    bounds(out)
