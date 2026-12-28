"""按正文两种条件独立反求五个非负整数。只用 Python 3.12 标准库。"""
from decimal import Decimal as D, getcontext
from math import log
import csv
from pathlib import Path
import sys
getcontext().prec=54
def parts(n,k=5,m=0):
    if k==1:
        if n>=m:yield (n,)
        return
    for a in range(m,n//k+1):
        for r in parts(n-a,k-1,a):yield (a,)+r
def entropy(v):
    s=sum(v)
    return s.ln()-sum(x*x.ln() for x in v if x)/s
def test(out):
    out.mkdir(exist_ok=True,parents=True)
    dh,dq=D('0.00005'),D('0.05')
    targets=[(D('1.5914'),D('29.2')),(D('1.6010'),D('13.2'))]
    limits=[(5*(q+dq)/(D(5).ln()-h-dh)).sqrt() for h,q in targets]
    print('总量上界',list(map(str,limits)))
    a,b=[[] for _ in targets],[[] for _ in targets]
    rows=[[] for _ in targets]
    logvals=[D(i)*D(i).ln() if i else D(0) for i in range(int(max(limits))+1)]
    for n in range(1,int(max(limits))+1):
        ln=D(n).ln()
        for r in parts(n):
            q5=5*sum(t*t for t in r)-n*n
            if n!=63 and q5 not in (146,66):continue
            h=ln-sum(logvals[i] for i in r)/n
            for i,(H,Q) in enumerate(targets):
                rec=(abs(h-H),r,h,n,D(q5)/5)
                if n==63:a[i].append(rec)
                if n<=limits[i] and abs(D(q5)/5-Q)<=dq:b[i].append(rec)
    with (out/'正文反查.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['列','已知量','检查熵的候选数','名次','五项从小到大','总量','离均差平方和','复算熵','与正文绝对差','落在末位容差内'])
        for i,name in enumerate(['FCFS','QoSbased']):
            for method,series in [('均值与熵',a),('平方和与熵',b)]:
                t=sorted(series[i])
                assert t[0][0]<dh<t[1][0]
                assert t[0][1]==sorted(a[i])[0][1]==sorted(b[i])[0][1]
                assert abs(t[0][2]-entropy(tuple(map(D,t[0][1]))))<D('1e-49')
                print(name,method,len(t),t[0][1],float(t[0][0]),float(t[1][0]))
                for j,(delta,v,h,n,q) in enumerate(t[:5],1):
                    writer.writerow([name,method,len(t),j,' '.join(map(str,v)),n,q,h,delta,int(delta<=dh)])
if __name__=='__main__':
    test(Path(sys.argv[1]))
