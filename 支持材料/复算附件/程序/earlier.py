"""与深圳大学学报原件比对。两个时间轴均人工读标，非作者仪器记录。
该脚本另从文献3的PDF文字层检验引文编号及单位，核对逐点读数文件。
"""
import sys,csv,re
from pathlib import Path
from decimal import Decimal as D
import pymupdf as f
root=Path(sys.argv[1])
a=list(map(D,'0 0.03 0.04 0.14 0.15 2 4 6 8 10 10.1 10.2 10.3 10.4 10.5 10.6 10.7'.split()))
b=list(map(D,'0 0.03 0.04 0.14 0.15 2 4 6 8 9.6 9.8 10 10.1 10.2 10.3 10.4'.split()))
marks=list(csv.reader(open('extra.csv',encoding='utf-8-sig')))[1:]
assert b==[D(q[2]) for q in marks if q[1]=='3']
d=f.open(next(root.glob('文献3_*.pdf')))
t=[' '.join(p.get_text().split()) for p in d]
body=' '.join(t).split('References')[0]
print('正文常规数字引文',re.findall(r'\[[\d\-,– ]+\]',body))
assert 'Sun, H.Y.' in t[19] and '[20]' not in body and '10.4 ms' in t[14]
assert 'on the' in t[13] and '10 nodes' in t[15] and 'nine' in t[15]
prefix=next(k for k,(x,y) in enumerate(zip(a,b)) if x!=y)
print('两图点数',len(a),len(b),'共同时刻',len(set(a)&set(b)),'起首标签相同数',prefix)
print('只在2007',*sorted(set(a)-set(b)),'只在2014',*sorted(set(b)-set(a)))
print('前九个时间标签之间的间隔，以分钟计',*[y-x for x,y in zip(a[:prefix-1],a[1:prefix])])
print('末刻度与各自运行时间图中正文所给最优时长数字相同，单位在2014年不一样。')
print('0.15到9.8分钟相距毫秒数',D('9.65')*60000,'0.04到10.2分钟相距毫秒数',D('10.16')*60000)
with open('原图时间标签.csv','w',newline='',encoding='utf-8-sig') as fout:
 w=csv.writer(fout)
 w.writerow(['分钟标签（人工校读）','2007图4从1数起的序号','2014图3从1数起的序号','同一位置'])
 for x in sorted(set(a+b)):
  i=a.index(x)+1 if x in a else ''
  j=b.index(x)+1 if x in b else ''
  w.writerow([x,i,j,int(i==j)])
print('峰值相对增幅 2007, 2014',float(D('0.11')/D('0.73')),float(D('0.09')/D('0.74')))
print('声明的运行时间短于刻度差，十节点两法的图读时长单位为 ms')
for m in marks:
 if m[1]=='1' and m[2]=='10':
  print(m[3],m[6],float(D(579000)/D(m[6])))

