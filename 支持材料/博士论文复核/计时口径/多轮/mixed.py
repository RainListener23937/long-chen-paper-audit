"""可选加强。运行 python3 -B mixed.py，须与 permutation.py 在同一目录。

七档任意分成若干组，每组内部的输入嵌套，组间不复用请求位置。
先固定分组再抽样，逐号服务时长的联合分布对全部不同位置的置换不变。
概率界使用有理数和向上取整，不用浮点求解器。
"""
from permutation import cases, N, Q, exp_up, ceil

weights=[
[7144,2089,62,-303,-303,-303,-303],
[7170,2116,-1,-105,-105,-105,-317],
[7040,1985,245,34,34,-428,-428],
[6486,1431,230,230,230,-68,-523],
[6903,1848,874,-117,-393,-393,-393],
[6890,1835,859,23,-130,-130,-457],
[6431,1377,1260,-387,-387,-387,-387],
[6601,1546,348,-324,-324,-324,-947],
[6646,1591,393,-343,-343,-343,-343],
[6663,1608,410,-120,-120,-120,-377],
[6261,2178,199,-62,-62,-255,-991],
[6319,2235,243,-214,-214,-214,-872],
[6210,2126,487,374,-460,-460,-460],
[6306,2223,569,129,-140,-140,-511],
[5895,1812,140,140,140,-66,-512],
[6484,2401,-303,-319,-319,-319,-319],
[6207,2124,-111,-111,-111,-111,-327],
[6219,2136,374,-208,-208,-575,-875],
[6338,2255,86,-126,-126,-126,-389],
[6291,2208,348,49,49,-495,-495]]
u,f=cases[40][:2]
d=[max(0,y-x) for x,y in zip(u,f)]
def groupings(n):
    if n==1:
        yield (0,)
        return
    for p in groupings(n-1):
        for k in range(max(p)+2):
            yield (*p,k)

def row(t):
    assert t==sorted(t,reverse=True)
    # 保证每个 g 都向上放宽，然后再取 h 的最不利值。
    K=10**15
    return [[(ceil(K*exp_up(Q(-x*a,10**6))) if x<=cap else 0)-K for a,cap in zip(t,u)] for x in u]
def legal(B,suc):
    for z in B:
        # 在同一条链中，除末档外，n_i 的系数为 z_i-z_suc。
        ans=0
        for i,j in enumerate(suc):
            b=z[i]-(z[j] if j>=0 else 0)
            ans+=N[i]*b+abs(b)
        if ans>0:return False
    return True
def bound(t,suc):
    ends=[i for i,j in enumerate(suc) if j<0]
    # 每个 t_i 乘本档第一次用到的项的总量，按链作分部求和。
    q=[a-(t[j] if j>=0 else 0) for a,j in zip(t,suc)]
    worst=None
    for m in range(13,191):
        # 先把 a,b 乘 m-1。末档以外的 q_i 非负，均可用 b_i 放宽。
        b=[8*(m-1)*u[0]]+[m*(m-1)*x for x in u[1:]]
        a=[m*m*x for x in d]
        total=sum(a[i] for i in ends)
        num=sum(x*y for x,y in zip(q,b))
        den=sum(b[i] for i in ends)
        # 从各链末档全取 b 开始，依 t 由低至高依次换成 a。
        for i in [-1]+list(reversed(ends)):
            if i>=0:
                num-=t[i]*(b[i]-a[i])
                den-=b[i]-a[i]
            if total*num > -5300000*den*(m-1):
                return None
            if worst is None or total*num*worst[1]>worst[0]*den*(m-1):
                worst=(total*num,den*(m-1))
    return Q(worst[0],worst[1]*10**6)
def main():
    rows=list(map(row,weights))
    count=0
    worst=None
    for p in groupings(7):
        suc=[p.index(v,i+1) if v in p[i+1:] else -1 for i,v in enumerate(p)]
        for t,B in zip(weights,rows):
            if not legal(B,suc):continue
            v=bound(t,suc)
            if v is not None:
                if worst is None or v>worst:worst=v
                break
        else:raise AssertionError(p)
        count+=1
    assert count==877
    assert exp_up(Q(-53,10))<Q(1,200)
    print("已覆盖",count,"种分组，最大指数上界",worst,"，概率上界 < 1/200。")
if __name__=="__main__":
    main()
