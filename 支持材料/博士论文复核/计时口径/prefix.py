"""读取图 6-3 的原始位图。运行 python3 -B prefix.py 项目根目录 新读数目录。"""
from pathlib import Path
from math import ceil, floor
import csv, sys

root = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2])
out.mkdir(parents=True,exist_ok=True)
source = root/"支持材料"/"博士论文复核"/"曲线溯源"/"七档刻度"
sys.path.insert(0,str(source))
import rp

def save(name, header, rows):
    with (out/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(header.split())
        w.writerows(rows)

def read(threshold):
    tab={}
    for color,k in zip("QFL",range(3)):
        lo,hi,_=rp.narrow(threshold,k,0)
        for n,a,b in zip(rp.N,lo,hi):
            tab[color,int(n)]=((a-rp.origin)/rp.scale,(b-rp.origin)/rp.scale)
    return tab

def bounds(tab):
    def low(key):
        return floor(tab[key][0])
    def high(key):
        return ceil(tab[key][1])
    a,b,c,d = [high(("Q",k)) for k in (100,130,160,190)]
    f,g,h,i = [low(("F",k)) for k in (100,130,160,190)]
    l=low(("L",190))
    # 同时到达、清单正逆序的三类上界
    last=max(d+b,d+c-(g-b),2*d-(h-c))
    # 任意到达。数值不够排除的阈值留空。
    rmax=2*(2*d-i)
    alpha, beta, gamma=f-a,g-b,h-c
    spare=min(beta-alpha-(gamma-beta),g-gamma-rmax)
    conditions=[l>d+c, rmax<beta, min(alpha,beta,gamma)>0,
                beta-alpha>=a, gamma-rmax/2>=b+rmax/2-alpha,
                spare>=0, low(("F",130))>high(("F",100)),
                low(("F",160))>high(("F",130)), low(("F",190))>high(("F",160))]
    v_red=gamma-b+alpha
    extra=g-alpha+spare
    v_blue=2*d-l
    pj=2*l-3*d
    gap=v_blue-v_red
    proven=all(conditions) and gap>0
    result=[a,b,c,d,f,g,h,i,l,last,l-last,rmax,l-d-c]
    result += [v_red,extra,v_blue,pj,gap,ceil((extra+pj)/gap)] if proven else [""]*6
    return result

assert __debug__
tab=read(40)
with (source/"读数"/"outer.csv").open(encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        k,n=int(row["strategy"][1]),int(row["n"])
        a,b=tab["QFL"[k],n]
        assert a<=b and abs(float(a)-float(row["outer_min"]))<1e-8
        assert abs(float(b)-float(row["outer_max"]))<1e-8
save("图面外界","策略 档位 向下取整 向上取整 下端 上端",
    ((c,n,floor(a),ceil(b),float(a),float(b)) for (c,n),(a,b) in tab.items()))
assert bounds(tab)==[559,885,1370,1996,743,1644,2447,3832,3531,2915,616,320,165,376,1707,461,1074,85,33]
assert ceil(tab["F",7][1])==40 and ceil(tab["F",30][1])==128
assert floor(tab["F",190][0])-ceil(tab["F",160][1])==1364
assert (29-1)+(6-1)>=191-159
sens=[]
for t in range(20,51):
    line=bounds(tab if t==40 else read(t))
    assert line[10]>=436 and line[12]>0
    if t>=38:
        assert line[-1]>31
    sens.append([t]+line)
save("笔画阈值","亮度差 Q100上 Q130上 Q160上 Q190上 F100下 F130下 F160下 F190下 L190下 同时提交上界 同时提交缺口 红末项最晚到达 等待超过旧耗时 红系数 红常数 蓝系数 蓝扣除 系数差 所需机器数下界",sens)
print("图面外界、同时到达和任意到达检验通过。",bounds(tab))
