"""A constructed 50-job example, in quarter units. Only stdlib needed."""
from functools import lru_cache
from math import prod,log
import csv

SCALE=4
jobs=(17,5,48,21)+(1,)*41+(19,31,8,31,31)
F=(11,11,16,15,10)
R=(10,13,12,15,13)
FM=(13,11,13,13,13)
RM=(12,13,12,13,13)
names="ABCDE"

@lru_cache(None)
def hbase(z):
    n=sum(z)
    # H(z)=ln(N/Q)/n. The common divisor SCALE cancels.
    return n**n,prod(a**a for a in z if a),n

def greater(a,b):
    A,B,t=hbase(a)
    C,D,u=hbase(b)
    return A**u * D**t > B**u * C**t

def entropy(z): # Rounded table for readers, not used in decisions.
    n=sum(z)
    return -sum(v/n*log(v/n) for v in z if v)

def compound(z,i,u):
    y=list(z)
    y[i]+=u
    return tuple(y)

def classify(a,b):
    return '>' if greater(a,b) else '<' if greater(b,a) else '='

def scaled(z):
    return tuple(i*SCALE for i in z)

def assign():
    assert len(jobs)==50 and sum(jobs)==63*SCALE and min(jobs)>0
    rr=gr=(0,)*5
    rid,gid=[],[]
    with open("rr50.csv","w",newline="") as f:
        wr=csv.writer(f)
        wr.writerow(["id","quarter_units","rr","greedy",*("rr_"+i for i in names),*("greedy_"+i for i in names),
                     "greedy_H", "greedy_vs_previous",*("greedy_vs_"+i for i in names)])
        for j,t in enumerate(jobs):
            k=j%5
            rr=compound(rr,k,t)
            rid.append(k)
            m=min(range(5),key=gr.__getitem__)
            candidates=[compound(gr,i,t) for i in range(5)]
            old=gr
            gr=candidates[m]
            gid.append(m)
            gain=classify(gr,old) if j else 'initial'
            comparisons=[classify(gr,v) for v in candidates]
            assert j==0 or gain=='>'
            assert '<' not in comparisons
            wr.writerow([j+1,t,names[k],names[m],*rr,*gr,f'{entropy(gr):.12f}',gain,*comparisons])
    assert rr==scaled(F) and gr==scaled(R)
    print("Rows in the published scale:", F, R)
    print("Guaranteed strict entropy growth after job one. All 50 choices maximize entropy.")
    print("F and R entropies for the 2016 figure (as exact integer loads):", entropy(F),entropy(R))
    return rid,gid

def migrate(label,owner,target,transfers,wr):
    def totals():
        return tuple(sum(w for w,k in zip(jobs,owner) if k==c) for c in range(5))
    z=totals()
    for a,b,ids in transfers:
        for i in ids:
            assert owner[i-1]==a
            owner[i-1]=b
            old,z=z,totals()
            assert greater(z,old)
            wr.writerow([label,i,names[a],names[b],jobs[i-1],*z,f'{entropy(z):.12f}',">"])
    assert z==scaled(target)
    print(label,"after constructed transfers",target,entropy(z))

if __name__=="__main__":
    rid,gid=assign()
    with open("rr_moves.csv","w",newline="") as f:
        wr=csv.writer(f)
        wr.writerow(["scheme","id","from","to","quarter_units",*names,"H","gain"])
        migrate("rr",rid,FM,[(2,4,[48,8,13,18,23]),(3,0,list(range(9,45,5)))],wr)
        migrate("greedy",gid,RM,[(3,0,[48])],wr)

