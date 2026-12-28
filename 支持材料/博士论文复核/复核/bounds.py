"""从原有图6-3读数检验不同计时定义下的增长上界，并核对连续值反例。"""
from pathlib import Path
from math import log
import csv,sys
def run(archive, out):
    out.mkdir(parents=True,exist_ok=True)
    with (archive/'fig6-3.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    with (out/'图6-3计时界.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['组别','起点','终点','起点图值','终点图值','原增长倍数','按各12向内放宽','按各23向内放宽','响应和上界','从首项起累加完工时刻上界','横坐标各放宽1后较宽的上界'])
        for label in ('FCFS','LCFS','QoSbased'):
            T={int(r['推定横值']):float(r['线段估计纵值']) for r in rows if r['组别']==label and int(r['推定横值'])>=100}
            for i in sorted(T):
                for j in sorted(T):
                    if j<=i:continue
                    a,b=T[i],T[j]
                    lo=(b-12)/(a+12)
                    lim=(j+1)*j/((i-1)*(i-2))
                    if (i,j)==(130,190):assert lo>lim
                    w.writerow([label,i,j,a,b,b/a,lo,(b-23)/(a+23),j*(j+1)/(i*(i+1)),j*(j-1)/(i*(i-1)),lim])
    # 以下考察未取整的五个实数。
    for a,H,Q in [([9.3,11.7,12.6,12.616733,16.783267],1.5914,29.2),([10.6,10.7,13.6,13.611252,14.488748],1.6010,13.2)]:
        assert abs(sum(a)-63)<1e-10
        h=sum(t/63*log(63/t) for t in a)
        q=sum((t-12.6)**2 for t in a)
        assert abs(h-H)<.00005 and abs(q-Q)<.05
        print('构造的连续值',a,'熵',h,'离均差平方和',q)
    print('对调颜色并放宽23',(3548.0206-23)/(755.3792+23))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
