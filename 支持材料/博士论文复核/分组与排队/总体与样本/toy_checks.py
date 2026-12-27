"""小规模穷举，用来交叉检查公式的下标、正逆序和不等式方向。正式证明见说明文件。"""
from itertools import product
from collections import Counter
from math import exp

def begin(p,m):
    a=[0]*m
    values=[]
    for t in p:
        values.append(min(a))
        a[a.index(min(a))]+=t
    return values

def actual(p,r,m,reverse):
    ids=list(range(len(p)))
    a=[0]*m
    waits=[]
    slots=[]
    order=[]
    while ids:
        started=max(min(a),r[ids[0]])
        k=max(i for i in ids if r[i]<=started) if reverse else ids[0]
        waits.append(started-r[k])
        slots.append(started)
        order.append(k)
        a[a.index(min(a))]=started+p[k]
        ids.remove(k)
    return waits,slots,order

def small_schedules():
    n=5
    count=0
    for m in range(1,4):
        for dt in product((0,1,3),repeat=n-1):
            r=[0]
            for u in dt:r.append(r[-1]+u)
            first_trace=Counter()
            last_trace=Counter()
            paired=Counter()
            for p in product((1,2,4),repeat=n):
                count+=1
                F,L=[actual(p,r,m,k) for k in (False,True)]
                # 同一批中，令每项的期限等于自身耗时。
                # 对同一类别清单的全部排列求和，检查不放回抽样的蓝红期望分差。
                def score(result):
                    return sum(exp(-w/p[j]) for w,j in zip(result[0],result[2]))
                paired[tuple(sorted(p))]+=score(L)-score(F)
                Q=sum(p)
                T=2*Q+sum(F[0])+sum(L[0])
                first_trace[tuple(F[1])]+=1
                last_trace[tuple(L[1])]+=1
                for wait,t,j in (F,L):
                    ref=begin([p[i] for i in j],m)
                    for z,w in zip(ref,wait):
                        assert z-r[-1]<=w<=z
                    f=[t[i]-r[i] for i in range(n)]
                    # 同一组开工时刻，任一实际配对的凸分数和不少于按最早到达配对
                    assert sum(u*u for u in wait)>=sum(u*u for u in f)
                    assert sum(exp(-u) for u in wait)+1e-8>=sum(exp(-u) for u in f)
                if r[-1]==0:
                    assert (n+2*m-1)*Q-(m-1)*sum(t*t for t in p)<=m*T<=(n+2*m-1)*Q
            assert first_trace==last_trace
            assert min(paired.values())>-1e-8
    return count

def burst():
    n=6
    count=0
    for m in range(1,5):
        for p in product((2,5,8),repeat=n):
            for step in (1,3,5,10):
                r=[step*i for i in range(n)]
                u=[8*a for a in p]
                if r[-1]>=min(r[i]+u[i] for i in range(m)):continue
                F,L=[actual(u,r,m,k) for k in (False,True)]
                assert L[2]==list(range(m))+list(range(n-1,m-1,-1))
                P=sum(u)
                t=m*(2*P+sum(F[0])+sum(L[0]))
                lower=2*m*sum(u[:m])+(n+m-1)*sum(u[m:])-(m-1)*sum(v*v for v in u[m:])//16
                upper=2*n*sum(u[:m])+(n+m-1)*sum(u[m:])
                full=sum(2*(n+m-1-i)*a for i,a in enumerate(u[:m]))+(n+m-1)*sum(u[m:])
                narrow=full-(m-1)*sum(v*v for v in u)//16-2*m*(n-1)*r[-1]
                assert lower<=t<=upper and narrow<=t
                if m==1:assert t==n*(P+u[0])-2*sum(r)
                count+=1
    return count

def single_wait():
    # 有限周期输入的起点等概率遍历所有位置，故各连续块同分布，允许块内强相关。
    count=0
    for n in range(1,7):
        for x in product(range(-2,3),repeat=n):
            count+=1
            # 令服务时长为 1+正部、到达间隔为 1+负部，于是两者之差为 x。
            p=sum(1+max(0,h) for h in x)
            g=[0]*(2*n+1)
            for phase in range(n):
                w=0
                for j in range(2*n):
                    w=max(0,w+x[(j+phase)%n])
                    g[j+1]+=w
            A=0
            for j in range(1,2*n+1):
                assert all(g[j]<=g[i]+g[j-i] for i in range(1,j))
                A+=p+g[j-1]
                assert j*(p+g[j])<=2*A
    return count

def approximation():
    cnt=0
    for i,j,k in product(range(11),repeat=3):
        a,b,d=i/10,j/10,k/10
        z=b*exp(-d)
        g=exp(-a)
        J=g-z
        errs=[]
        vals=[]
        for t in range(41):
            w=t/20
            f=exp(-a*w) if t<=20 else b*exp(-d*w)
            if d*z<=a*g:
                v=f-J if t<=20 else f
            else:
                v=b*exp(-d*w)
            errs.append(f-v)
            vals.append(v)
        assert max(errs)-min(errs)<=abs(J)+1e-10
        assert all(x+z+1e-10>=2*y for x,y,z in zip(vals,vals[1:],vals[2:]))
        cnt+=1
    return cnt

if __name__=='__main__':
    print('同刻及任意到达',small_schedules())
    print('首批完工前到齐',burst())
    print('单机同分布连续块',single_wait())
    print('计分函数的凸近似',approximation())
