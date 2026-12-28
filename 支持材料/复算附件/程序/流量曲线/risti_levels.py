"""[6] 图 5 中所有整数竖移的最佳单档、双档、三档覆盖，横向错位对照。
python3 -B risti_levels.py 论文目录或文献6PDF 输出目录
与 risti_ink.py 放在一起运行。需 Python 3.10+、numpy、Pillow、pypdf。
"""
from pathlib import Path
from itertools import combinations
from fractions import Fraction
from risti_ink import LEFT,RIGHT,separate,image,masks,direct,save
import sys

def vertical_sets(bits,origin):
    # 对每种移量 k，标记双向完全覆盖的所有横坐标。各列权重相等。
    by_k={}
    for i,b in enumerate(bits):
        while b:
            v=b&-b
            b-=v
            k=origin+v.bit_length()-1
            by_k[k]=by_k.get(k,0)|(1<<i)
    return by_k

def union_size(by_k,keys):
    result=0
    for k in keys:
        result|=by_k.get(k,0)
    return result.bit_count()

def maximize(by_k,m):
    # 枚举最多 m 个档位。只剔除即使剩余各档完全不重叠也赶不上已有结果的组合。
    weights=sorted([(s.bit_count(),k,s) for k,s in by_k.items()],reverse=True)
    best=0
    systems=[]
    def visit(prefix,used,start):
        nonlocal best,systems
        n=used.bit_count()
        if len(prefix)==m:
            if n>best:
                best=n
                systems=[]
            if n==best:
                systems.append(tuple(sorted(prefix)))
            return
        for j in range(start,len(weights)):
            w,k,word=weights[j]
            if n+w*(m-len(prefix))<best:
                break
            visit(prefix+[k],used|word,j+1)
    visit([],0,0)
    return best,sorted(systems)

def enumerate_all(by_k,m):
    # 对关键结论再直接遍历所有组合，核对最优值和全部并列最优档位。
    best=0
    winners=[]
    for keys in combinations(sorted(by_k),m):
        score=union_size(by_k,keys)
        if score>best:
            best=score
            winners=[]
        if score==best:
            winners.append(keys)
    return best,winners

def names(systems):
    return ' / '.join('+'.join(map(str,v)) for v in systems)

def column_range(t1,t2):
    # 沿用主文的横轴校准，按时段 t1 < t <= t2。
    x=lambda t:81.7+818.9*t/288
    return max(LEFT,int(x(t1))+1),min(RIGHT,int(x(t2)))

def sub(bits,start,end,origin):
    return vertical_sets(bits[start-LEFT:end-LEFT+1],origin)

def table_values():
    # 输入为表 1 门限印刷值乘 10000。量化误差按两端各 ±0.00005。
    report=[]
    for t,lower,upper in [(50,7935,8997),(100,6796,8031),(200,7167,8212)]:
        gap=Fraction(upper-lower,9500)
        scale=Fraction(64500,35)
        k=gap*scale
        error=scale/9500
        report.append([t,lower/10000,upper/10000,round(float(gap),9),round(float(k),7),round(k),
                       round(float(k-error),7),round(float(k+error),7),round(k-error),round(k+error)])
    return report

def run(source,destination):
    out=Path(destination)
    out.mkdir(exist_ok=True,parents=True)
    a,b=separate(image(source))
    M,origin=masks(a,b,80,30,1)
    whole=[row[i] for i,row in enumerate(M)]
    frames=[('全图',0,288),('前六小时',0,72),('原文白昼',96,264),('前七小时',96,180),('后七小时',180,264)]
    # 先从前半段确定所有并列最优，再原样用于后半段。
    first=sub(whole,*column_range(96,180),origin)
    frozen=[maximize(first,m)[1] for m in (1,2,3)]
    report=[]
    for name,t1,t2 in frames:
        start,end=column_range(t1,t2)
        by_k=sub(whole,start,end,origin)
        for m in (1,2,3):
            score,winners=maximize(by_k,m)
            assert (score,winners)==enumerate_all(by_k,m)
            forecasts=[union_size(by_k,s) for s in frozen[m-1]]
            row=[name,start,end,end-start+1,len(by_k),m,score,len(winners),names(winners),
                 names(frozen[m-1]),min(forecasts),max(forecasts)]
            report.append(row)
            if m==3:
                print(*row)
    save(out/'图5移量组合.csv','范围 起列 末列 总列数 可用移量数 档数 最高覆盖列数 并列组合数 所有最优组合 前七小时组合 冻结组合最低覆盖 冻结组合最高覆盖',report)
    start,end=column_range(96,264)
    data=[]
    for side in ['固定红线','固定蓝线']:
        for dx in range(LEFT-start,RIGHT-end+1):
            indices=range(start-LEFT,end-LEFT+1)
            bits=[M[i][i+dx] if side=='固定红线' else M[i+dx][i] for i in indices]
            by_k=vertical_sets(bits,origin)
            values=[maximize(by_k,m) for m in (1,2,3)]
            data.append([side,dx,*(v[0] for v in values),sum(bool(v) for v in bits),
                         union_size(by_k,(184,203,240)),union_size(by_k,(185,203,240))])
    save(out/'图5白昼错位.csv','固定曲线 候选起列相对原位 单档最优 双档最优 三档最优 各列竖移不限 档位184及203及240 档位185及203及240',data)
    for delta in (1,2,3):
        print('错开至少',delta,'列时单双三档和不限档最高值',*[max(t[i] for t in data if abs(t[1])>=delta) for i in (2,3,4,5)])
    check=[]
    for q in (60,70,80,90):
        for l in (20,30,40,50):
            k,up,down=direct(a,b,q,l,1)
            cover=(up+down)[:,start-LEFT:end-LEFT+1]==0
            by_k={int(s):sum(1<<i for i,x in enumerate(c) if x)
                  for s,c in zip(k,cover) if c.any()}
            if (q,l)==(80,30):
                assert by_k==sub(whole,start,end,origin)
            triple,winners=maximize(by_k,3)
            check.append([q,l,triple,len(winners),names(winners),
                          union_size(by_k,(184,203,240)),union_size(by_k,(185,203,240))])
    save(out/'图5白昼门限.csv','深色下限 浅色下限 三档最优 并列组合数 所有最优组合 档位184及203及240 档位185及203及240',check)
    table=table_values()
    print('表1的换算',table)
    save(out/'图5表1间距换算.csv','时段 蓝门限 红门限 H差中心值 行差中心值 最近整数行 考虑印刷精度最小行差 考虑印刷精度最大行差 最近整数下限 最近整数上限',table)

if __name__=='__main__':
    if len(sys.argv) not in (2,3):
        raise SystemExit('用法 python3 -B risti_levels.py 论文目录或文献6PDF 输出目录')
    run(sys.argv[1],sys.argv[2] if len(sys.argv)==3 else Path.cwd())
