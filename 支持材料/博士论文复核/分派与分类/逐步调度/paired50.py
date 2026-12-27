"""Contrasting 50-job witness for routing50.py using the same two routes."""
from fractions import Fraction as F
import csv
from weights import NAMES,LEFT,RIGHT,display
from routing50 import ORDER,h,assigned,test

EIGHTHS=(96,24,16,3,7,1,9,2)+(1,)*34+(8,8,10,24,48,88,70,56)
ROUTE='CADBEBBEEEEEBEBEBEDBEDBEDBEDBEDBEDBEDBEDBEADBEADBE'
RR=ORDER*10
TARGET_RR=(13,11,13,13,13)
TARGET_GREEDY=(12,13,12,13,13)
MOVES_RR=[('C','E',[46]),('D','A',[3])]
MOVES_G=[('D','A',[3])]
JOBS=tuple((F(t,8),)*3 for t in EIGHTHS)

def raw(z):return tuple((t,t,t) for t in z)
def totals(owner):return tuple(x[0] for x in assigned(JOBS,owner))
def move(wr,name,owner,moves,target):
    owners=list(owner)
    old=totals(owners)
    for source,dst,indices in moves:
        for i in indices:
            assert owners[i-1]==source
            owners[i-1]=dst
            z=totals(owners)
            assert h(z)[0]>h(old)[1]
            wr.writerow([name,i,source,dst,EIGHTHS[i-1],*z,display(h(z))])
            old=z
    assert old==target
    print(name,'after optional transfers',target)

if __name__=='__main__':
    assert len(EIGHTHS)==50 and sum(EIGHTHS)==8*63 and min(EIGHTHS)>0
    assert assigned(JOBS,RR)==raw(LEFT)
    with open('paired_steps.csv','w',newline='') as f,open('paired_transfers.csv','w',newline='') as g:
        wr,mw=csv.writer(f),csv.writer(g)
        wr.writerow(('n','rule','id','to','weight','H_before','H_A','H_B','H_C','H_D','H_E','lower_bound_margin'))
        mw.writerow(('rule','id','from','to','eighth_units','after_A','after_B','after_C','after_D','after_E','H_after'))
        assert test(JOBS,ROUTE,True,wr,True)==raw(RIGHT)
        assert test(JOBS,ROUTE,True,wr,False)==raw(RIGHT)
        move(mw,'RR',RR,MOVES_RR,TARGET_RR)
        move(mw,'greedy',ROUTE,MOVES_G,TARGET_GREEDY)
    for i in (5,8,42,45,46,47,48,49,50):
        z=tuple(x[0]*8 for x in assigned(JOBS[:i],ROUTE[:i]))
        print(i,list(map(int,z)),display(h(z)))

