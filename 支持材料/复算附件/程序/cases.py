"""按报告中的有限反例逐项验算，仅读取明示常数，输出保存在当前目录。"""
from math import log,exp,prod,isclose
from itertools import product
from fractions import Fraction
import csv
def h(v):
 t=sum(v)
 return log(t)-sum(x*log(x) for x in v if x)/t
def report(v): print(v,'H=',round(h(v),10),'max share',max(v)/sum(v))
def add(a,b,j):return tuple(x+b*(i==j) for i,x in enumerate(a))
def greedy():
 a=(1,2,5);b=(3,2,5);c=(1,4,5)
 for x,d in [(a,2),(b,3),(c,3)]:
  print('state',x,'H',h(x),'add',d)
  for j in range(3):report(add(x,d,j))
 assert h(c)>h(a)>.89 and h(b)>h(c)
 assert h((4,4,5))>h((3,5,5))>h(b)
 for v in [(2,1),(1,2),(3,0),(.5,.49,.01),(.6,.2,.2),(4,1),(2,2),(1,2),(1,1),(0,1),(12,12,9),(13,10,10)]: report(v)
def discrete():
 rows=[]
 for f in product(range(3),repeat=6):
  v=[0]*3
  for j,w in zip(f,(4,4,4,6,6,9)):v[j]+=w
  rows.append([*f,*v,max(v),h(v)])
 with open('assignments729.csv','w',newline='',encoding='utf-8') as a:
  w=csv.writer(a);w.writerow(['job'+str(k) for k in range(1,7)]+['A','B','C','max','H']);w.writerows(rows)
 best=max(r[-1] for r in rows)
 x={tuple(sorted(r[6:9])) for r in rows if isclose(r[-1],best)}
 y={tuple(sorted(r[6:9])) for r in rows if r[-2]==12}
 print('entropy argmax',x,'time argmin',y)
 assert x=={(10,10,13)} and min(r[-2] for r in rows)==12
def eqweights(m):
 n=len(m)
 d=[1-h(q)/log(n) for q in zip(*m)]
 if sum(d)<1e-12:return None
 k=[v/sum(d) for v in d]
 L=tuple(sum(c*w for c,w in zip(row,k)) for row in m)
 print('columns',m,'weights',k,'L',L,'H',h(L))
 return L
def model():
 x=eqweights([(.1,.9,.1),(.1,.3,.1)])
 y=eqweights([(.3,.9,.1),(.1,.3,.1)])
 assert all(a>b for a,b in zip(x,y)) and isclose(h(x),h(y))
 m=[(.1,.2,.3),(.2,.3,.1),(.3,.1,.2)]
 z=eqweights(m)
 assert isclose(h(z),log(3))
 for j in range(3):
  r=eqweights([tuple(t+.1*(i==j) for t in row) for i,row in enumerate(m)])
  assert h(r)<h(z)
 for s in [[1,2,5],[3,2,5],[3,5,5],[1,4,5],[4,4,5]]:
  z=eqweights([(t/10,)*3 for t in s]);assert isclose(h(z),h(s))
 print('fixed',exp(-.005)+exp(-2/3),exp(-1/3)+exp(-.015))
 print('exp',exp(-.005)+.75*exp(-1/3),exp(-1/3)+100/101*exp(-.005))
 print('common factorial',exp(-.1)+exp(-.6),2*exp(-.35))
 print('maximum',1+exp(-1))
 print('P4 %',[(y-x)/y*100 for x,y in zip([1.215,1.736,2.485,4.387],[1.268,1.859,2.659,4.753])])
for fn in (greedy,discrete,model):fn()
