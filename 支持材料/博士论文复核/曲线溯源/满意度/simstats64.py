"""模拟图和原图用同样的错位筛查。用法见实验方案.md。"""
import sys, hashlib
from pathlib import Path
import numpy as np
from compare64 import NAMES, inputs, export, compare, windows
from floor64 import all_search
from lag64 import rules, PAIR
from itertools import combinations

def projection(z):
    m=z.shape[1]; x=np.arange(m)
    s=x.sum(); t=x@x; h=m*t-s*s
    sy=z.sum(1);sxy=z@x
    A=t*sy-s*sxy
    B=m*sxy-s*sy
    err=(z*z).sum(1)*h-sy*A-sxy*B
    return err,A,B,h

def linear(z,train,den):
    e,A,B,d=projection(z[:,:train])
    j=train
    r=np.maximum(abs(A+j*B-d*z[:,j]),abs(A+(j+1)*B-d*z[:,j+1]))
    return e/(d*train*den**2),3*r<=2*d*den

def train_screen(Y):
    # 采用 lag64.py 的 210 个候选和排序。平手取第一个，不用末两档选。
    P=Y[:,[2,0,1]]
    best=np.full(len(Y),np.inf)
    hit=np.zeros(len(Y),bool);chosen=np.zeros(len(Y),bool)
    all_full=np.zeros(len(Y),bool);any_split=all_full.copy()
    ref,_,_,refd=projection(np.array([[80,174,270,363,456,551]]))
    for j,k,t,a,b in rules(4):
        i=max(t,0);h=max(-t,0)
        z=a*P[:,j,i:8-h]+b*P[:,k,h:8-i]
        err,ok=linear(z,6-abs(t),a+abs(b))
        # 事后扩展检验。额外标记全八档任意入选，以及不要求训练居首的任一候选。
        any_split|=(err<=1/24+1e-12)&ok
        E,_,_,D=projection(z)
        all_full|=E*(refd*6*9)<=ref[0]*(D*z.shape[1]*(a+abs(b))**2)
        lower=err<best
        hit[lower]=ok[lower];chosen[lower]=(j,k,t,a,b)==PAIR
        best[lower]=err[lower]
    return best<=1/24+1e-12,hit,chosen,all_full,any_split

def evaluate(n,P,Y):
    tally=[]
    for allwin in [False,True]:
        best=np.full(len(Y),np.inf)
        for (p,q,i,j,m),x in windows(n,0,6,allwin,False):
            err,T=compare(Y[:,p,i:i+m],Y[:,q,j:j+m],x)
            best=np.minimum(best,err)
        tally.append(best<=961/20824+1e-12)
    z=Y[:,0,2:]+2*Y[:,1,:6]
    z0=P[0,2:]+2*P[1,:6]
    direct=projection(z)[0]<=projection(z0[None])[0][0]
    train,pred,chosen,full,any_split=train_screen(Y)
    anyrule,count=all_search(n,Y,0,6,True)
    assert count==84
    same=np.any(np.stack([np.all(Y[:,a]==Y[:,b],1) for a,b in combinations(range(3),2)]),0)
    strict=(np.diff(Y,axis=2)>0).all((1,2))
    close=strict & (~same)& (Y[:,2:3,1:]>Y[:,:2,1:]).all((1,2)) & (abs(Y[:,:2,-1].sum(1)-425)<=85)
    tally=np.stack([*tally,direct,train,train&pred,train&pred&chosen,anyrule<=15,same,full,any_split],axis=1)
    return [(name,a) for name,a in [('全部',np.ones(len(Y),bool)),('严格上升',strict),('近似分离',close)]],tally

def main(src,path,out):
    out.mkdir(exist_ok=True,parents=True)
    n,P=inputs(src)
    checks,hits=evaluate(n,P,P[None])
    assert hits.tolist()==[[True]*7+[False,True,True]] and all(x[0] for _,x in checks)
    rows=[['情形','数据集','图数','全重叠实权重','任取区间实权重','只看错两档1和2','前六档筛选','筛选且末两档','再限定选中原关系','取整式','有完全重合的行','210项全图任一','任一候选均过两关']]
    avg=[['情形','策略',*n]]
    for g in range(1,9):
        f=path/(str(g)+'.dat')
        blob=f.read_bytes()
        Y=np.frombuffer(blob,dtype='<u2').astype(np.int64).reshape(-1,3,8)
        assert len(Y)==(10000 if g in (6,7) else 50000)
        assert (Y[:,2,7]==330).all()
        print(g,hashlib.sha256(blob).hexdigest(),flush=True)
        checks,hits=evaluate(n,P,Y)
        for label,test in checks:
            row=[g,label,int(test.sum()),*list(map(int,hits[test].sum(0)))]
            print(*row,flush=True)
            rows.append(row)
        for row0,id0 in zip(Y.mean(0),NAMES):
            avg.append([g,id0,*[f'{v:.6f}' for v in row0]])
        export(out,'图6-4调度对照',rows)
        export(out,'图6-4调度均值',avg)
if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
