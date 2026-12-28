"""按相同的 50 项重现四列数，检验 A 到 E 的机器身份、最大增熵、队首先后及出队。"""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import csv
from check import log_bounds, ln5, verify_round

# 百分之一单位，行内从左到右。上列调度实验的整数格与汇总数由原刊给出，任务本身为构造。
jobs = [
    [1300,400,200,103,101],
    [6,40,13,12,6],
    [6,40,13,12,7],
    [6,200,13,12,6],
    [6,40,13,12,6],
    [6,40,13,12,6],
    [6,40,13,12,6],
    [8,60,12,12,6],
    [6,40,13,14,6],
    [250,600,797,899,850],
]
w = [0]+[z for row in jobs for z in row]
assert len(w)==51 and sum(w)==6300
nodes = 'ABCDE'
def by_name(l): return [l[i] for i in nodes]
def val(l): return [F(z,100) for z in by_name(l)]
@lru_cache(maxsize=None)
def term(x, total):
    if not x:
        return (0,0)
    p = F(x,total)
    lo,hi = log_bounds(5*p)
    return p*lo,p*hi

def entropy(l):
    t = sum(l.values())
    assert t > 0
    lo,hi = ln5
    for z in l.values():
        a,b = term(z,t)
        lo -= b
        hi -= a
    return lo,hi

def report(round_id,l):
    q = sum((u-sum(l.values())/5)**2 for u in l.values())/10000
    print(f'{round_id}  {[round(float(v/100),7) for v in by_name(l)]}  H={float(entropy(l)[0]):.9f}  Q={q:.7f}')

def step(l,src,dst,z):
    assert z>0 and z<l[src]-l[dst]
    l[src]-=z
    l[dst]+=z

def one_round(l, changes):
    # 每轮开始时重新确定次序，越线以前不换队首。
    assert sum(l.values())==6300
    source=sorted([i for i in nodes if l[i]>=1260], key=lambda i:(-l[i],i))
    receiver=sorted([i for i in nodes if l[i]<1260], key=lambda i:(l[i],i))
    for s,t,z in changes:
        assert s==source[0] and t==receiver[0], (s,t,source,receiver)
        step(l,s,t,z)
        if l[s]<1260:
            source.pop(0)
        if l[t]>=1260:
            receiver.pop(0)
    assert not (source and receiver)
    return source,receiver

def fifty():
    left = dict.fromkeys(nodes,0)
    right = left.copy()
    loc1,loc2 = {},{}
    minimum_gain = F(99)
    saved = []
    for j,p in enumerate(w[1:],1):
        s='CDABE'[(j-1)%5]
        loc1[j]=s
        left[s]+=p
        # 投给同一个正工作量时，最轻机使末态熵最大。并列按 EDABC。
        i=min('EDABC',key=right.get)
        loc2[j]=i
        if j>1:
            old=entropy(right)
        right[i]+=p
        lo,hi=entropy(right)
        gain=''
        if j>1:
            assert lo>old[1]
            minimum_gain = min(minimum_gain,lo-old[1])
            gain = f'{float(lo-old[1]):.10f}'
        saved.append([j,p,s,i,*by_name(right),f'{float(lo):.10f}',gain])
    with Path(__file__).with_name('五十项.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['任务编号','工作量乘100','轮转去向','最大熵增去向','A乘100','B乘100','C乘100','D乘100','E乘100','右列当步熵','右列当步熵增'])
        writer.writerows(saved)
    print('49 次分派的最小熵增',float(minimum_gain))
    report('左列调度',left)
    verify_round(val(left),[11,11,16,15,10],'1.5914','29.2')
    for j in range(6,47,5):
        assert loc1[j]=='C'
        step(left,'C','E',w[j])
        loc1[j]='E'
    assert w[17]==200 and loc1[17]=='D'
    step(left,'D','A',w[17])
    loc1[17]='A'
    report('左列迁移',left)
    verify_round(val(left),[13,11,13,13,13],'1.6074','3.2')
    report('右列调度',right)
    verify_round(val(right),[10,13,12,15,13],'1.6010','13.2')
    h0=F('1.607')  # 只在调度后才启用。分派阶段门限为 0。
    for r,actions in enumerate([[('D','A',2),('B','C',4)],[('A','D',3),('C','B',5)]],1):
        assert entropy(right)[1]<h0
        for s,t,j in actions:
            assert loc2[j]==s and w[j]>=100
            loc2[j]=t
        source,receiver=one_round(right,[(s,t,w[j]) for s,t,j in actions])
        assert source==['E'] and receiver==[]
        report(f'右列第{r}轮',right)
    assert entropy(right)[0]>h0
    verify_round(val(right),[12,13,12,13,13],'1.6087','1.2')
    for l,loc in ((left,loc1),(right,loc2)):
        assert all(l[i]==sum(w[j] for j in loc if loc[j]==i) for i in nodes)

def family():
    # t 表示调度后 B 的增量。任务量是 t 的一次式，数组以 0.01 为单位。
    # 取 t=0 只检验仿射延拓，真正用的是 0<t<=0.02。
    zero=w[:]
    for j,m in [(4,3),(5,1),(7,-3),(8,2),(9,-2),(10,-1),(42,3),(43,1),(48,-3),(49,-1)]:
        zero[j]-=m
    assert min(zero[1:])>0
    assert [sum(zero[j::5]) for j in range(1,6)]==[1600,1500,1100,1100,1000]
    end=dict.fromkeys(nodes,0)
    ext=end.copy()
    for j in range(1,51):
        # t=0.02 时选到的机器在 0 端点也最轻。若有并列，内点继续沿用 0.02 时的次序。
        i=min('EDABC',key=end.get)
        assert ext[i]==min(ext.values())
        if j>=47:
            for state in (end,ext):
                assert min(state.values())>=400 and 3000<=sum(state.values())<=6300
                assert abs(end['B']-ext['B'])+abs(end['C']-ext['C'])<=6
                assert all(end[k]==ext[k] for k in 'ADE')
            old=entropy(end)
        end[i]+=w[j]
        ext[i]+=zero[j]
        if 2<=j<=46:
            assert max(end[i],ext[i])<=650 and i!='E' and ext['E']==end['E']==1300
        if j>=47:
            assert entropy(end)[0]-old[1]>F('0.019')
            assert min(end.values())>=400 and min(ext.values())>=400
            assert abs(end['B']-ext['B'])+abs(end['C']-ext['C'])<=6
            assert all(end[k]==ext[k] for k in 'ADE')
    assert by_name(ext)==[1000,1300,1200,1500,1300]
    assert by_name(end)==[1000,1302,1198,1500,1300]
    assert entropy(dict(zip(nodes,[1400,1200,1300,1100,1300])))[1]<F('1.607')
    print('0<t≤0.02 的仿射端点检查通过')

def four():
    # 起点精确，第二表有任意小的非零扰动。只检验连续负载迁移。
    for a in [F(1,300),F(1,100000)]:
        l = dict(zip(nodes,[1000,1300,1200,1500,1300]))
        z=100*a
        for r,items in enumerate([
            [('D','A',450),('B','C',100-2*z)],
            [('A','D',350),('E','B',100-3*z)],
            [('D','A',250),('B','E',100-6*z)],
            [('A','D',150),('C','B',100-8*z)]],1):
            one_round(l,items)
            report(f'另构第{r}轮',l)
        assert by_name(l)==[1200,1300-3*z,1200+6*z,1300,1300-3*z]
        verify_round(val(l),[12,13,12,13,13],'1.6087','1.2')

def four_jobs():
    # 另起一批 50 项。工作量放大 1000 倍，统一数值核对时再换算为原来的 100 倍。
    tasks=([1500,7900,50,4500,991]+[50]*19+[12009,976,800]+[50]*7+
           [3000]+[50]*7+[9324,2500,3500,8000,994,1200,982,3124])
    assert len(tasks)==50 and sum(tasks)==63000
    task={k:F(p,10) for k,p in enumerate(tasks,1)}
    left=dict.fromkeys(nodes,0)
    right=left.copy()
    loc1={j:i for i,js in zip(nodes,[[26,43],[35,2],[5,25,44],[1,45,46,27,48],[49,47,50,4]]) for j in js}
    small=[j for j in task if task[j]==5]
    assert len(small)==34
    loc1.update(zip(small,'A'*14+'B'*2+'C'*10+'E'*8))
    loc2={}
    minimum_gain=F(99)
    saved=[]
    for j,p in task.items():
        left[loc1[j]]+=p
        i=min(nodes,key=right.get)
        loc2[j]=i
        if j>1:
            old=entropy(right)
        right[i]+=p
        lo,hi=entropy(right)
        gain=''
        if j>1:
            assert lo>old[1]
            minimum_gain=min(minimum_gain,lo-old[1])
            gain=f'{float(lo-old[1]):.10f}'
        saved.append([j,int(10*p),loc1[j],i,*[int(10*v) for v in by_name(right)],f'{float(lo):.10f}',gain])
    with Path(__file__).with_name('四轮五十项.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['任务编号','工作量乘1000','指定左列去向','最大熵增去向','A乘1000','B乘1000','C乘1000','D乘1000','E乘1000','右列当步熵','右列当步熵增'])
        writer.writerows(saved)
    print('另构四轮的 49 次分派，最小熵增',float(minimum_gain))
    assert by_name(right)==[1000,1300,1200,1500,1300]
    assert by_name(left)==[1100,1100,1600,1500,1000]
    report('另构左列调度',left)
    report('另构右列调度',right)
    for j in [44]+small[16:26]+[27,48]:
        s,t=('C','E') if j not in [27,48] else ('D','A')
        assert loc1[j]==s
        step(left,s,t,task[j])
        loc1[j]=t
    assert by_name(left)==[1300,1100,1300,1300,1300]
    report('另构左列迁移',left)
    h0=F('1.608')
    for r,actions in enumerate([[('D','A',4),('B','C',47)],[('A','D',45),('E','B',5)],
                                [('D','A',44),('B','E',49)],[('A','D',1),('C','B',26)]],1):
        assert entropy(right)[1]<h0
        for s,t,j in actions:
            assert loc2[j]==s and task[j]>=95
            loc2[j]=t
        source,receiver=one_round(right,[(s,t,task[j]) for s,t,j in actions])
        assert not receiver and len(source)==1
        report(f'另构右列第{r}轮',right)
    assert entropy(right)[0]>h0
    verify_round(val(right),[12,13,12,13,13],'1.6087','1.2')
    for l,loc in ((left,loc1),(right,loc2)):
        assert all(l[i]==sum(task[j] for j in loc if loc[j]==i) for i in nodes)

if __name__=='__main__':
    fifty()
    family()
    four()
    four_jobs()
