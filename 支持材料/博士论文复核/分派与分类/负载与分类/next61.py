"""文献 [1] 表 6-1 右列的三个不同后续。Python 3.11+ 标准库，正十进制输入，独立复核。"""
from decimal import Decimal as D, getcontext
from itertools import accumulate, permutations

getcontext().prec=40
LOWER=D('0.20')
TOL=D('1e-30')
ORDER=(4,3,1,2,5)
EXPECTED=ORDER+(1,)*40+(1,5,2,3,4)
HISTORY=[
    ('11.59','11.59','3.59'),('3.18','3.18','13.18'),('.77','.77','7.77'),
    ('2.96','2.96','9.96'),('6.10','.10','1.10'),
]+[('.025',)*3]*40+[
    ('3.2','3.2','11.2'),('12.6','12.6','2.6'),('10','10','3'),
    ('7.8','7.8','.8'),('2.4','8.4','7.4')]
HISTORY=[tuple(map(D,v)) for v in HISTORY]
START=[(D(v),)*3 for v in ('.03','.04','.02','.01','1.30')]
NEXT=tuple(map(D,('1.5','2','6')))
RIGHT=[(5,5,20),(13,13,13),(11,11,14),(14,20,11),(20,14,5)]
SELECT={'123':(3,), '132':(1,), '213':(3,), '231':(), '312':(1,), '321':()}


def ent(v):
    assert min(v)>0
    p=[x/sum(v) for x in v]
    return -sum(t*t.ln() for t in p)


def score(state,coeff=None):
    if coeff is None:
        c=[D(5).ln()-ent(col) for col in zip(*state)]
        assert min(c)>0
        coeff=tuple(t/sum(c) for t in c)
    load=tuple(sum(x*w for x,w in zip(row,coeff)) for row in state)
    return ent(load),load,coeff


def add(state,node,request):
    rows=state.copy()
    rows[node-1]=tuple(x+d for x,d in zip(rows[node-1],request))
    assert max(rows[node-1])<100
    return rows


def candidates(state,d,coeff=None):
    return [score(add(state,i,d),coeff)[0] for i in range(1,6)]


def summary(label,v):
    print(label,*[f'{x:.9f}' for x in v])



def compare(rr, state):
    """按 [1] 第 78 页实际代入的五机离均差平方和，再核对每列的集中程度。"""
    def describe(label, values, target):
        v=list(values)
        assert len(v)==5 and abs(sum(v)-63)<TOL
        q=sum((x-D('12.6'))**2 for x in v)
        assert abs(q-D(target))<TOL
        print(label, f'H={ent(v):.9f}', f'Q={q:.1f}', f'峰值={max(v):.0f}',
              '降序累加',*(f'{x:.0f}' for x in accumulate(sorted(v, reverse=True))))
    for title, X, Q, q in [('轮转',rr,'29.2','29.2'),('最大增熵',state,'13.2','117.2')]:
        _,loads,w=score(X)
        assert all(abs(3*t-1)<TOL for t in w)
        describe(title+'综合',loads,Q)
        for resource,col in zip(('CPU','内存','磁盘'),zip(*X)):
            describe(title+resource,col,q)
        gap=sum((row[i]-row[j])**2 for row in X for i,j in ((0,1),(1,2),(0,2)))
        assert gap/9==D(q)-D(Q)
        print(title,'三对资源逐机差的平方总和',float(gap))
    assert all(sum(sorted(col,reverse=True)[:k])>sum(sorted(lcol,reverse=True)[:k])
               for col,lcol in zip(zip(*state),zip(*rr)) for k in range(1,5))


def main():
    base=[]
    traces={}
    for perm in permutations(range(3)):
        label=''.join(str(j+1) for j in perm)
        state=rr=START
        gaps=[]
        for k,d in enumerate(HISTORY,1):
            req=tuple(d[j] for j in perm)
            h,l,w=score(state)
            assert h>LOWER
            hs=candidates(state,req)
            target=1+hs.index(max(hs))
            assert target==EXPECTED[k-1]
            gaps.append((max(hs)-h,max(hs)-sorted(hs)[-2]))
            state=add(state,target,req)
            rr=add(rr,ORDER[(k-1)%5],req)
            trace=(h,*l,*hs)
            if label=='123':
                base.append(trace)
            else:
                assert max(abs(x-y) for x,y in zip(trace,base[k-1]))<TOL
        assert min(x for x,y in gaps)>D('.00079')
        assert min(y for x,y in gaps)>D('.00036')
        assert rr==[(D(k),)*3 for k in (11,11,16,15,10)]
        assert state==[tuple(D(v[j]) for j in perm) for v in RIGHT]
        assert all(sorted(col)==[5,11,13,14,20] for col in zip(*state))
        h,l,w=score(state)
        assert h>D('1.60')
        assert all(abs(x-D(y))<TOL for x,y in zip(l,[10,13,12,15,13]))
        assert all(abs(x*3-1)<TOL for x in w)
        if label=='123':
            compare(rr,state)
            print('初态及第 5、45、50 项后实际系统熵')
            summary(' ',[base[0][0],base[5][0],base[45][0],h])
            summary('前 50 步最小正增量、最小第一二名分差',[min(x) for x in zip(*gaps)])
            summary('轮转后每机负载',score(rr)[1])
            summary('最大增熵后每机负载',l)
            summary('两列系统熵',[score(rr)[0],h])
            print('第 51 项。先列本步沿用当前权重的五个候选，再列三列六种排列分别重算的结果。')
            summary('旧权',candidates(state,NEXT,w))
        old=candidates(state,NEXT,w)
        assert old[0]>max(max(old[1:]),h)
        traces[label]=(state,score(add(state,1,NEXT)))
        hs=candidates(state,NEXT)
        assert min(abs(x-h) for x in hs)>D('.00023')
        good=tuple(i for i,x in enumerate(hs,1) if x>h)
        assert good==SELECT[label]
        summary(label,hs)
    print('若给 1，只有未接新请求的第 4、5 台综合读数不同')
    a,(ha,la,wa)=traces['132']
    b,(hb,lb,wb)=traces['231']
    assert a[:3]==b[:3] and a[3:]!=b[3:]
    assert max(abs(x-y) for x,y in zip(la[:3]+wa,lb[:3]+wb))<TOL
    assert abs(sum(la)-sum(lb))<TOL and ha>h>hb
    assert la[3]-la[4]<lb[3]-lb[4] and la[3]>la[4] and lb[3]>lb[4]
    summary('同样的三个新权重',wa)
    summary('132 的五项综合数',la)
    summary('231 的五项综合数',lb)


if __name__=='__main__':
    main()
