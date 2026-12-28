"""小时内重排。数清所有通过中心和反查的次序，逐期报告所有可能的来源。
用法同 red72.py，不要求叉臂、线段色深或表 1 的门限。
"""
from math import ceil, floor
from functools import lru_cache
from fractions import Fraction as F
import numpy as np
from red72 import z,x,ycoord,pale,dark,points,linearea

def count(values,threshold=100,require_table=False):
    y=ycoord(values+.10)
    def pack(mask):
        return int.from_bytes(np.packbits(mask).tobytes(),'little')
    nslots=72
    i,j=points(50,86,282)
    slots,marks,past,now=[],[],[],[]
    for t in range(nslots):
        start=t//12*12
        allowed=[]
        for q in range(start,start+12):
            if require_table and t==49 and round(.95*(values[q]+.10),4)!=.8997:
                continue
            if pale[ceil(y[q]-1):floor(y[q]+1)+1,ceil(x[t]-1):floor(x[t]+1)+1].max()>=threshold:
                allowed.append(q)
        slots.append(allowed)
        marks.append({q:pack((abs(i-y[q])<=5.5)&(abs(j-x[t])<=5.5)) for q in allowed})
        past.append(pack(j<min(x[t]+91/32-5.5,x[t]-2)))
        now.append(past[-1]^(past[-2]if t else 0))
    assert past[-1]==pack(i>0)

    @lru_cache(None)
    def edge(t,p,q):
        return pack(linearea(i,j,x[t-1],x[t],y[p],y[q]))

    # 把已经覆盖且仍可能被以后笔画碰到的格子传下去。
    # 返回可接续的方案数、所有可用位置的并集、错位个数的最小值和最大值。
    @lru_cache(50000)
    def solve(t,prev,free,covered):
        if t==nslots:
            return 1,0,0,0
        total=uses=0
        smallest,largest=73,-1
        for q in slots[t]:
            bit=1<<(q%12)
            if not free&bit:
                continue
            added=marks[t][q]|(edge(t,prev,q) if t else 0)
            new=covered|added
            if now[t]&~new:
                continue
            number,mask,lo,hi=solve(t+1,q,(free^bit)or 4095,new&~past[t])
            if number:
                total+=number
                uses|=mask|(bit<<(12*t))
                smallest=min(smallest,lo+int(t!=q))
                largest=max(largest,hi+int(t!=q))
        return total,uses,smallest,largest

    n,mask,lo,hi=solve(0,-1,4095,0)
    solve.cache_clear()
    edge.cache_clear()
    choices=[[12*(t//12)+k+1 for k in range(12) if (mask>>(t*12+k))&1] for t in range(nslots)]
    fixed=[(t+1,g[0]) for t,g in enumerate(choices) if len(g)==1]
    print('检验至第',nslots,'期，中心色深',threshold,'是否加第 50 期表列门限',require_table)
    print('排列数',n,'错位最少、最多',lo,hi,'第 48 至 50 期可取序号',choices[47:50])
    print('来源唯一的位置有',len(fixed),'个，红线期号及相应的蓝线期号',fixed)
    return n,choices,lo,hi

def last13(values,c=100):
    # 只检查第 37 至 47 期中心，对第 48 和 49 期不做中心检查。
    # 用 37 至 49 期的 13 个标记和 12 段连线覆盖指定的深色格。
    first=192
    i,j=points(50,first,217)
    y=ycoord(values+.10)
    pix=(1<<len(i))-1
    def pack(flag):
        return sum(1<<int(k) for k in np.flatnonzero(flag))
    @lru_cache(None)
    def grid(t,p,q):
        box=(abs(i-y[q])<=5.5)&(abs(j-x[t])<=5.5)
        if t!=36:
            box|=linearea(i,j,x[t-1],x[t],y[p],y[q])
        return pack(box)
    options=[]
    for t in range(36,49):
        start=t//12*12
        options.append([q for q in range(start,start+12) if t>=47 or
            pale[ceil(y[q]-1):floor(y[q]+1)+1,ceil(x[t]-1):floor(x[t]+1)+1].max()>=c])
    candidates=0
    solutions=[]
    def rec(t,order,ink):
        nonlocal candidates
        if t==49:
            candidates+=1
            if ink==pix:
                solutions.append((order[-2]+1,order[-1]+1))
            return
        for q in options[t-36]:
            if q not in order:
                rec(t+1,order+(q,),ink|grid(t,order[-1]if order else -1,q))
    rec(36,(),0)
    print('中心要求',c,'反查格数',len(i),'中心通过',candidates,'覆盖通过',len(solutions),
          '红线第 48、49 期的全部可行序号对',sorted(set(solutions)))
    return solutions

def direct(c=90,radius=3,start=46):
    # 只用图 5 的坐标和四期红色中心约束。允许中心落在原图行 30 至 355。
    P=F(1)
    for t in range(start,50):
        left,right=ceil(x[t-1]-1),floor(x[t-1]+1)
        depth=dark[30-radius:356+radius,left:right+1].max(1)
        y0=int(np.flatnonzero(depth>=c)[0])+30-radius
        v=y0-radius
        H=1-(F(v)-F('14.2'))/1844
        P=F('.65')*H+F('.35')*P
        print(t,'列',left,right,'首行',y0,'中心行下界',v,'H 上界',float(H))
    result=F('.95')*P
    print('第 50 期门限上界',float(result),'精确值',result)
    return result

def flexible(a):
    b=1-a
    return F('.95')*(a*F('.94545')+a*b*F('.93694')+b*b*F('.95')+F('.05')*b**49)

if __name__=='__main__':
    assert direct()==F('.899415171875')<F('.89965')
    assert direct(100,1,47)<F('.89937')
    k=2792+np.flatnonzero(abs(z[2792:])<.2)[:72]
    values=.84+.05*z[k]
    T=np.array([float(f'{t:.5g}') for t in 1.215+.16*z[k]])
    for name,v in [('正态数',values),('时延',.84+(T-1.215)/3.2)]:
        print('蓝线取自',name)
        assert ((v+.10)<.95).all()
        for c in (100,80):
            pairs=last13(v,c)
            assert set(pairs)=={(40,54),(42,54),(47,54)}
            upper=[.10+max(v[np.array(row)-1]) for row in zip(*pairs)]
            print('第 48、49 期可用的最大值',*upper)
            assert upper[0]<.93694 and upper[1]<.94545
    print('各系数的门限外界')
    for a in [F('.25'),F('.65'),F(1)]:
        print(float(a),float(flexible(a)))
        assert flexible(a)<F('.89910')
    print('另用全长 72 期查可行排列')
    n,p,lo,hi=count(values)
    assert n==361184624640 and p[47:50]==[[40],[54],[51,52,57]]
    assert (lo,hi)==(59,71)
    n2,q,_,_=count(values,require_table=True)
    assert n2==120394874880 and q[49]==[57]
