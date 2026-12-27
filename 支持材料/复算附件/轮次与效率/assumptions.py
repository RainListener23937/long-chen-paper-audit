"""两个附加条件的独立复核。运行 python3 -B assumptions.py，仅需标准库。"""
from math import log,exp

def n20():
    # 计熵的工作量与实际耗时分别为 40:5:4 与 16:15:1。
    # 同一项在所有节点的实际耗时一致，工作量越大则耗时严格越长。
    seqs=[[40,5,4,4,4,4,5,4,4,5,4,4,5,4,4,5,4,4,4,4], [40]+[5]*5+[4]*14]
    assert sorted(seqs[0])==sorted(seqs[1])
    span=[]
    for jobs in seqs:
        ws=[0]*4
        ts=[0]*4
        H=0
        hh=[]
        route=''
        for j,v in enumerate(jobs):
            k=ws.index(min(ws))
            ws[k]+=v
            ts[k]+={40:16,5:15,4:1}[v]
            h=log(sum(ws))-sum(a*log(a) for a in ws if a)/sum(ws)
            if j: hh.append(h-H)
            H=h
            route+='ABCD'[k]
        assert min(hh)>0 and sum(ts)==105
        span.append(max(ts))
        print('20 项',jobs,route,'计熵负载',ws,'纯计算时长',ts,'非首步最小熵增',min(hh))
    assert span[0]>2*span[1]
    print('耗时倍数',span[0]/span[1],'原推导的 v+p',105/4+16)

def k16():
    # 改为仅满足第 51 页系数范围、超期向上跳的评分，检验上界的适用条件。
    # 这种评分违反原文另称的全局单调性。K-fair 自己取三系数为 1 的证明不受影响。
    arrivals=[k+j for k in (0,10,20,30,130,230,330,430) for j in (0,1)]
    starts=[100*i+j for i in range(8) for j in (0,1)]
    D=271
    for method in ('FCFS','三系数全一','超期上跳'):
        waiting=set(range(16))
        delays=[]
        order=[]
        for t in starts:
            def key(j):
                z=t-arrivals[j]
                if method=='FCFS':
                    return (-arrivals[j],)
                c=0.1 if method=='超期上跳' and z>D else 1
                return (exp(-c*z/D),-arrivals[j])
            chosen=max((j for j in waiting if arrivals[j]<=t),key=key)
            waiting.remove(chosen)
            order.append(chosen+1)
            delays.append(t-arrivals[chosen])
        count=sum(x>D for x in delays)
        assert count=={'FCFS':0,'三系数全一':4,'超期上跳':8}[method]
        print(method, '到达',arrivals,'开工顺序',order,'等待',delays,'超期数',count)

if __name__=='__main__':
    n20()
    k16()
