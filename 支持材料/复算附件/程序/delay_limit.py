"""[4] 图6(d) 图上是否存在明显超过5ms的观测标记。坐标为原嵌图，右、下为正。"""
import csv
from pathlib import Path
from itertools import product
import sys
import numpy as np
from pypdf import PdfReader
paper=PdfReader(next(Path(sys.argv[1]).glob('文献4_*.pdf')))
a=np.asarray(paper.pages[7].images[3].image.convert('RGB')).astype(int)
assert a.shape==(603,759,3)
r,g,b=a.transpose(2,0,1)
strength=g-np.maximum(r,b)
top,bottom=16.82,554.18
level=bottom-5*(bottom-top)/14
print("图6(d) 独立检查，5ms像素行",level)
def to_ms(j,u,d):return 14*(d-j)/(d-u)
with open('delay_limit.csv','w',encoding='utf-8',newline='') as f:
 w=csv.writer(f)
 w.writerow(['first_column','last_column','column','row','contrast','pixel_value_ms','minimum_with_4px_extra_and_2px_axes_ms'])
 for k in range(50,731,90):
  cut=min(731,k+90)
  y,x=np.nonzero(strength[150:,k:cut]>220)
  j,u=int(y[0]+150),int(x[0]+k)
  low=min(to_ms(j+4,top+i,bottom+m) for i,m in product([-2,2],repeat=2))
  assert low>5
  result=[k,cut-1,u,j,int(strength[j,u]),round(to_ms(j,top,bottom),6),round(low,6)]
  print(result); w.writerow(result)
print("读数只用于说明图中存在明显高于5ms的标记，不能估计超时总次数或逐次记录。")
