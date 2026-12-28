"""枚举在共同整百约束下通过全部 480 处的解。"""
import sys,csv
from pathlib import Path
from collections import defaultdict
from check_fig63 import image,axes,segments,edges
def run(paper,out):
    gray,d,c=image(paper)
    geom=axes(gray)
    families=[]
    for ok in ((d>=40)&(c>0),(d>=40)&(c<0)):
        lines=defaultdict(list)
        a,b,t=[edges(ok,s) for s in segments(geom)]
        for u in a:
            for v in a[u]:
                for y in b.get(v,()):
                    for z in t.get(y,()):
                        if u%100==v%100==y%100==z%100:lines[u%100].append((u,v,y,z))
        families.append(lines)
    red,blue=families
    hist=[[q,*u,*v,*[a-b for a,b in zip(u,v)]] for q in sorted(red.keys()&blue.keys()) for u in red[q] for v in blue[q]]
    print('全部同余解',hist)
    with (out/'图6-3整百全解.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['余数']+[name+str(n) for name in ['红','蓝','差'] for n in [100,130,160,190]])
        w.writerows(hist)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
