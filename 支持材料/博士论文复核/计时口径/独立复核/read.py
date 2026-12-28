"""用项目中 rp.narrow 的原口径读取本次单批证明需要的端点。"""
from pathlib import Path
from math import ceil,floor
import sys,csv
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root/'支持材料'/'博士论文复核'/'曲线溯源'/'七档刻度'))
import rp
out=Path(__file__).with_name('edges.csv')
with out.open('w',newline='') as f:
 w=csv.writer(f)
 w.writerow('D q100 q130 q160 q190 f100 f130 f160 f190 l190'.split())
 for t in range(20,51):
  try:
   q=rp.narrow(t,0,0)[1][3:]
   u=rp.narrow(t,1,0)[0][3:]
   z=rp.narrow(t,2,0)[0][-1:]
   w.writerow([t]+[ceil((x-rp.origin)/rp.scale) for x in q]+[floor((x-rp.origin)/rp.scale) for x in u+z])
   f.flush()
  except AssertionError: print(t,'笔画不相连')
