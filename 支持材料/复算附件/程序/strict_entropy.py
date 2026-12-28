"""条件检验，仅适用于严格增熵、无出队、正整数增量、同一任务加到各机器的工作量一样。
放宽首项、门限和初始状态约束。非均值监测，不假定原论文确用整数。
"""
from functools import cache
from itertools import combinations_with_replacement
from math import prod,log
import csv
target=(10,12,13,13,15)
def admissible(v): return all(a<=b for a,b in zip(v,target))
@cache
def entparts(x):
 s=sum(x)
 return s,s**s,prod(u**u for u in x if u)
def strict(x,y):
 # exp[H(v)] = (S**S/P)**(1/S). 全零向量允许任意首项。
 s,m,p=entparts(x); t,n,q=entparts(y)
 return not s or n**s*p**t > m**t*q**s
def forward():
 states=[v for v in combinations_with_replacement(range(16),5) if admissible(v)]
 count={v:0 for v in states}
 prev={}
 for x in sorted(states,key=sum):
  for v in range(x[0]+1,16):
   y=tuple(sorted(x[1:]+(v,)))
   if y in count and count[x]+1>count[y] and strict(x,y):
    count[y]=count[x]+1
    prev[y]=x
 path=[target]
 while path[-1] in prev:path.append(prev[path[-1]])
 return count,path[::-1]
@cache
def reverse(y):
 # 正向状态枚举之外，逆向枚举每种可能删去的工作量。
 best=0
 for v in set(y):
  rest=list(y);rest.remove(v)
  for prior in range(min(v,1+min(rest))):
   x=(prior,)+tuple(rest)
   if strict(x,y): best=max(best,1+reverse(x))
 return best
def make_path(units, actions, out):
 # 按 units 倍将所有数变为整数后精确验证
 x=[0]*5
 for k,(d,j) in enumerate(actions):
  old=tuple(x)
  assert x[j]==min(x) and d>0
  x[j]+=d
  assert strict(old,tuple(x))
  s=sum(x)
  h=log(s)-sum(v*log(v) for v in x if v)/s
  out.writerow([units,k+1,d/units,chr(65+j),*[v/units for v in x],round(h,10)])
 assert tuple(sorted(x))==tuple(u*units for u in target)
if __name__=='__main__':
 counts,path=forward()
 n=reverse(target)
 assert n==counts[target]==len(path)-1==44
 # 每个子状态也交叉比对
 assert all(reverse(x)==c for x,c in counts.items())
 print('全量状态',len(counts),'正向最优',counts[target],'逆向最优',n,'全部状态计数一致')
 print('正向最优路径之一',path[0],[sum(b)-sum(a) for a,b in zip(path,path[1:])])
 last=[(3,1),(3,4),(2,2)]
 ip=[(15,3)]+[(1,j) for _ in range(10) for j in [0,1,2,4]]+last
 hp=[(30,3)]+[(1,j) for _ in range(2) for j in [0,1,2,4]]+[(1,0),(1,1),(2,2),(2,4),(1,0),(1,1)]+[(2,j) for _ in range(8) for j in [0,1,2,4]]+[(2*d,j) for d,j in last]
 assert len(ip)==44 and len(hp)==50
 with open('entropy_paths.csv','w',encoding='utf-8',newline='') as f:
  w=csv.writer(f);w.writerow(['denominator','step','increment','node','A','B','C','D','E','entropy'])
  make_path(1,ip,w);make_path(2,hp,w)
 print('整单位 44 步、半单位 50 步均逐步证实。门限条件未加。')
