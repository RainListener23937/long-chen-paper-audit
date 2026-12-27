"""Prove the 10-job counterexample and the alternative final two placements.
Run with Python 3.9 or later, standard library only. All comparisons use closed
rational intervals. Decimal strings are for display only.
"""
from pathlib import Path
import itertools
import csv
from fractions import Fraction as F
import sys
import weights as w
from alternatives import metrics,better
N=w.NAMES
start='DCAEB'
base=start*2
greedy=start+'ABECD'
swapped=start+'ABEDC'
integer=((8,8,8),(5,5,11),(2,2,5),(6,6,3),(1,1,10),
         (7,7,7),(11,11,5),(9,9,6),(4,4,7),(10,10,1))
left=[(u,u,u)for u in w.LEFT]
right=[(9,9,12),(12,12,15),(9,9,18),(18,18,9),(15,15,9)]
third=[(9,9,12),(12,12,15),(15,15,12),(12,12,15),(15,15,9)]

def save(out,name,header,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        c=csv.writer(f)
        c.writerow(header.split())
        c.writerows(rows)

def terminal(seq,path):
    assert len(seq)==len(path)
    state=[(0,0,0)]*5
    for v,i in zip(seq,path):
        state=w.newstate(state,N.index(i),v)
    return state

def score_after(matrix,prior=None):
    return w.score(matrix,w.entweights(matrix if prior is None else prior))

def verify_path(seq,path,rows,alternative=False):
    y=[(0,0,0)]*5
    gap=2
    for i,(v,j)in enumerate(zip(seq,path)):
        k=N.index(j)
        if i==0:
            assert j==start[0]
            y=w.newstate(y,k,v)
            continue
        c=[w.newstate(y,r,v) for r in range(5)]
        now=score_after(y)
        for tag,prior in zip(('重算','先沿用'),(None,y)):
            scores=[score_after(z,prior) for z in c]
            eq=[r for r in range(5)if y[r]==y[k]]
            other=[r for r in range(5)if r not in eq]
            assert all(scores[r]==scores[k] for r in eq)
            assert j==min([N[r]for r in eq],key=start.index)
            if i>=5:assert len(eq)==1
            above=scores[k][0]-now[1]
            beat=scores[k][0]-max(scores[r][1]for r in other)
            if alternative and i==len(path)-2:
                assert j in 'CD' and scores[N.index(path[-1])][0]>scores[k][1]
                assert all(scores[k][0]>scores[t][1]for t in [0,1,4])
                assert above>0
                gap=min(gap,above)
            else:
                assert min(above,beat)>0
                gap=min(gap,above,beat)
            rows.append((path,i+1,*[str(x)for x in v],tag,j,w.display(now),
                         *map(w.display,scores),str(above),str(beat)))
        y=c[k]
    assert y==terminal(seq,path)
    return y,gap

def migration(seq,go,rows,greedy=greedy):
    W=score_after(go)
    batch={''.join(p) for p in itertools.product(*[(k+'AC' if k in 'BDE' else k)for k in greedy])}
    batch.remove(greedy)
    single={greedy[:i]+k+greedy[i+1:] for i in range(10)for k in N if k!=greedy[i]}
    assert (len(batch),len(single),len(batch|single))==(728,40,756)
    sub={k:[[],[]]for k in ('单项','重到轻','合并')}
    for p in sorted(batch|single):
        z=terminal(seq,p)
        H1,H2=score_after(z),score_after(z,go)
        assert max(H1[1],H2[1])<W[0]
        for tag,ok in (('单项',p in single),('重到轻',p in batch),('合并',True)):
            if ok:
                sub[tag][0].append((H1[1],p))
                sub[tag][1].append((H2[1],p))
    for k,b in sub.items():
        for name,lst in zip(('重算','先沿用'),b):
            peak,path=max(lst)
            rows.append((k,name,len(lst),path,str(peak),float(peak),str(W[0]-peak)))
    return sub

def test(out,seq,head,base=base,greedy=greedy,swapped=swapped,targets=(left,right,third),final=(10,13,14,13,13)):
    assert len(seq)==len(base)==len(greedy)==len(swapped) and min(map(min,seq))>0
    assert greedy[:-2]==swapped[:-2] and greedy[-2:]==swapped[-2:][::-1]
    left,right,third=targets
    out.mkdir(parents=True,exist_ok=True)
    rows=[];meas=[];mig=[]
    init=terminal(seq,base)
    assert init==left
    go,m0=verify_path(seq,greedy,rows)
    other,m1=verify_path(seq,swapped,rows,True)
    assert go==right
    assert other==third
    if head=='半点':
        assert len({tuple(c)for c in zip(*seq)})==3
        assert all(len(set(v))==3 for v in seq)
    for path,obj,values in zip([base,greedy,swapped],[init,go,other],[w.LEFT,w.RIGHT,final]):
        if path!=swapped or head!='半点':
            assert [sum(x) for x in obj]==[3*y for y in values]
            assert len(set(tuple(sorted(x)) for x in zip(*obj)))==1
        data=metrics(obj)
        for label,u in zip(['综合','CPU','内存','磁盘'],data):
            meas.append((path,label,*map(w.display,u),*(str(b)for pair in u for b in pair)))
    a,b,c=[metrics(x) for x in (init,go,other)]
    assert all(better(a[j],b[j])for j in range(1,4)) and better(b[0],a[0])
    assert all(better(c[j],src[j]) for j in range(4) for src in (a,b))
    assert c[0][0][0]-b[0][0][1]>(F(12,10000) if head=='半点' else F(235,100000))
    if len(seq)==10:
        migration(seq,go,mig,greedy)
        prove_max(out,seq,greedy,swapped,head)
    assert all(sum(c)==63 for c in zip(*go))

    save(out,head+'逐项','次序 项次 CPU 内存 磁盘 权重 选择 起点 A B C D E 增量下界 对其他非对称候选领先下界',rows)
    save(out,head+'比较','次序 对象 熵 最高使用率 离差平方和 熵下界 熵上界 峰值下界 峰值上界 平方和下界 平方和上界',meas)
    if mig:save(out,head+'迁移','方式 权重 枚举数 最高熵对应分配 最大熵上界 近似值 与原状态差值下界',mig)
    print(head,'最小裕量',float(m0),float(m1))
    print('比较',*[v[1:5]for v in meas[::4]])
    print('迁移',*[v[:4]+(v[5],)for v in mig])
def expand():
    # Server offsets: both controls absorb 20/400 per server, greedy has 40/400 on B and 60/400 on E.
    u=F(1,400)
    d=dict(D=0,A=20,E=-20,C=0,B=-20)
    a=[tuple(v+d[j]*u for v in t)for t,j in zip(integer[:5],start)]
    b=[tuple(v-(20+d[j])*u for v in t)for t,j in zip(integer[5:],start)]
    jobs=a+b[:1]+[(u*2,)*3]*20+b[1:2]+[(u*3,)*3]*20+b[2:]
    assert min(map(min,jobs))>0
    path=start+'A'+'B'*21+'E'*21
    return jobs,start*10,path+'CD',path+'DC'

def prove_max(out,seq,greedy,swapped,head):
    rows=[]
    for k in N:
        prev=greedy[:8]+k
        y=terminal(seq[:9],prev)
        for j in N:
            g=terminal(seq,prev+j)
            rows.append((score_after(g),k,j,score_after(y),score_after(g,y)))
    rows.sort(reverse=True)
    for i,sol in enumerate((swapped[-2:],greedy[-2:])):
        h,k,j,_,_=rows[i]
        assert k+j==sol and h[0]>max(other[0][1] for other in rows[i+1:])
    if head=='半点':
        assert rows[0][4][0]>rows[1][4][1]+F(16,10000)
    save(out,head+'末两项','第9项 第10项 第9项后熵 终局重算 第10项先沿用第9项权重时 终局下界 终局上界',
         [(k,j,w.display(pre),w.display(h),w.display(lag),*map(str,h)) for h,k,j,pre,lag in rows])

other_seq=((10,12,3),(7,6,6),(2,7,1),(3,5,2),(6,5,5),
           (7,5,8),(9,10,10),(9,4,10),(8,6,6),(2,3,12))
other_go='DCAEBAEBDC'
other_swap='DCAEBAEBCD'
other_expected=(
    [(11,11,11),(8,8,17),(16,16,16),(17,17,11),(11,11,8)],
    [(9,12,9),(15,9,15),(9,9,18),(18,18,9),(12,15,12)],
    [(9,12,9),(15,9,15),(15,12,12),(12,15,15),(12,15,12)],
)

half_seq=tuple(tuple(F(x,2)for x in row)for row in (
    (15,17,24),(11,25,14),(5,1,20),(17,7,14),(1,21,10),
    (13,17,4),(23,3,20),(13,23,4),(7,11,4),(21,1,12)))
half_expected=(
    [(9,12,12),(11,11,11),(17,14,17),(14,17,14),(12,9,9)],
    [(9,9,12),(12,12,15),(9,18,9),(18,9,18),(15,15,9)],
    [(9,9,12),(12,12,15),(16,13,13),(11,14,14),(15,15,9)],
)
if __name__=='__main__':
    out=Path(sys.argv[1])
    test(out,integer,'十项')
    jobs,p,q,s=expand()
    test(out,jobs,'五十项',p,q,s)
    test(out,other_seq,'异列',base,other_go,other_swap,other_expected,(10,13,13,14,13))
    test(out,half_seq,'半点',targets=half_expected)
    save(out,'四份输入','名称 项数 编号 CPU 内存 磁盘 轮转 最大正熵增 交换末两项',
         [(name,len(t),i+1,*map(str,u),r[i],g[i],b[i])for name,t,r,g,b in
           [('十项',integer,base,greedy,swapped),('五十项',jobs,p,q,s),('异列',other_seq,base,other_go,other_swap),
            ('半点',half_seq,base,greedy,swapped)]for i,u in enumerate(t)])
