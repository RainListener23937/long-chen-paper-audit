"""五节点两表的构造性算术复核。输入是明确给定的假设序列，并非原始任务或论文算法的运行记录。
运行 python common_trace.py。所有任务按半单位的整数计价，只用 Python 标准库。
"""
from collections import Counter
from math import log,prod
import csv
from pathlib import Path
# 投入顺序以半单位记，算法遇到负载并列时采用固定次序。
nodes="ABCDE"
priority=[nodes.index(i) for i in 'BDAEC']
sizes=[17,4]+[1]*31+[7,7,8,17]+[1]*9+[2,6,7,11]
items=[]
current=[0]*5
for w in sizes:
    j=min(priority,key=current.__getitem__)
    current[j]+=w
    items.append((j,w))
assert len(items)==50 and sum(d for _,d in items)==126
def parts(v):
    s=sum(v);return s,s**s,prod(n**n for n in v if n)
def higher(new,old):
    # 零初态按首项放行约定处理。其余无浮点比较。
    s,a,b=parts(new);t,c,d=parts(old)
    return not t or a**t*d**s>c**s*b**t
def H(v):
    s=sum(v);return log(s)-sum(n*log(n) for n in v if n)/s
def change(a,j,w):
    v=list(a);v[j]+=w;return tuple(v)
def scaled(x):
    return tuple(v/2 for v in x)
def trace():
    x=(0,)*5;sec=[];gaps=[]
    for k,(j,w) in enumerate(items,1):
        y=change(x,j,w)
        assert j==min(priority,key=x.__getitem__) and x[j]==min(x) and higher(y,x)
        assert not any(higher(change(x,r,w),y) for r in range(5))
        if k>1:gaps.append(H(y)-H(x))
        x=y;sec.append((*scaled(x),round(H(x),10)))
    assert scaled(x)==(10,13,12,15,13)
    print('新算法假设分配，初态全零首任务放行，余下严格增熵且都选当步最优',scaled(x),'最小正熵增',min(gaps))
    print('同批50项的大小与个数',sorted(Counter(d/2 for _,d in items).items()))
    # 给定一组只用于逻辑检查的初始路由。TTVBLB 的实际初始路由未报告。
    # 迁移前各节点的任务按半单位列出，再按任务大小一一匹配到同一批50项的编号。
    tasks=[[7,8]+[1]*7,[7,7]+[1]*8,[17,6]+[1]*9,[17,4]+[1]*9,[2,11]+[1]*7]
    a=(0,)*5;out=[]
    for k,(j,w) in enumerate(items,1):
        b=next(r for r,seq in enumerate(tasks) if w in seq)
        tasks[b].remove(w)
        a=change(a,b,w)
        bm={6:4,4:0}.get(w,b)
        sm=0 if w==4 else j
        out.append([k,w/2,nodes[b],nodes[bm],nodes[j],nodes[sm],*sec[k-1]])
    assert all(not z for z in tasks)
    assert scaled(a)==(11,11,16,15,10)
    assert [sum(z[2]==m for z in out) for m in nodes]==[9,10,11,11,9]
    assert [sum(z[3]==m for z in out) for m in nodes]==[10]*5
    def transfer(u,fr,to,size):
        z=change(change(u,nodes.index(fr),-size),nodes.index(to),size)
        assert higher(z,u)
        return z
    a2=transfer(transfer(a,'C','E',6),'D','A',4)
    b2=transfer(x,'D','A',4)
    assert scaled(a2)==(13,11,13,13,13) and scaled(b2)==(12,13,12,13,13)
    for idx,v in zip((2,3,4,5),(a,a2,x,b2)):
        assert scaled(v)==tuple(sum(k[1] for k in out if k[idx]==m) for m in nodes)
        print('假设列',idx-1,'负载',scaled(v),'熵',H(v))
    print('基准初始任务数 9,10,11,11,9，迁移后皆 10。新方法移动编号 2 的 2 单位任务 D→A。')
    # 任一来源节点优先选满足下限 1 的最小任务，两个对照迁移与新方法迁移的大小均能对上。
    assert min(k[1] for k in out if k[2]=='D' and k[1]>=1)==2
    assert min(k[1] for k in out if k[2]=='C' and k[1]>=1)==3
    assert min(k[1] for k in out if k[4]=='D' and k[1]>=1)==2
    print('新方法之后的迁移队列应仍有来源 B,D,E 和目标 A,C。')
    for k in out:
        if k[1]>=1 and k[5] in 'BDE':
            for dest in 'AC':
                assert not higher(change(change(b2,nodes.index(k[5]),-int(2*k[1])),nodes.index(dest),int(2*k[1])),b2)
    print('若只允许迁移大小至少 1 的任务，则该状态没有可继续严格增熵的单任务迁移。')
    with Path('common_trace.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['假设任务号','大小','基准调度后','基准迁移后','新算法调度后','新算法迁移后','逐步A','逐步B','逐步C','逐步D','逐步E','逐步H'])
        w.writerows(out)
if __name__=='__main__':trace()
