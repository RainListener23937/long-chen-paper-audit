"""把固定类别和到达次序送进同一台机器，以两种口径读出结果，再对回原 PDF。
用法  python3 -B check.py 论文目录或文献1原件 [输出目录]
依赖 NumPy、Pillow、pypdf。输入在本脚本旁。此为看图后构造的相容例。
"""
from collections import Counter
import csv
from decimal import Decimal as D, getcontext
from io import BytesIO
from pathlib import Path
import platform
import sys
import numpy as np
import pypdf
import PIL
from PIL import Image

BASE = Path(__file__).resolve().parent
# 时间的整数单位为图 6-3 一个纵轴单位的千万分之一。标称相邻到达间隔为 100 个这样的单位。
UNIT = 10_000_000
GAPS = (50, 100, 120)
METHODS = ('FCFS', 'LCFS', 'QoSbased')
NT = (7, 30, 70, 100, 130, 160, 190)
NS = (7, 30, 50, 70, 110, 130, 160, 190)
SCORE = (
    (12,28,58,110,140,167,184,205),
    (11,32,65,98,136,173,198,220),
    (14,74,115,154,235,264,305,330),
)
getcontext().prec = 48

def read(name):
    with open(BASE/name, encoding='utf-8-sig', newline='') as f:
        return list(csv.reader(f))[1:]

def save(path, rows):
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        csv.writer(f).writerows(rows)

def tick(s):
    q = D(s) * UNIT
    assert q == int(q) and q > 0
    return int(q)

def fmt(t):
    return f'{D(t)/UNIT:.7f}'

def inputs():
    types = {c:(tick(p),tick(d)) for c,p,d in read('类别.csv')}
    batches = {int(n):order for n,order in read('批次.csv')}
    assert len(types)==11 and set(batches)==set(NT)|set(NS)
    assert set(''.join(batches.values()))==set(types)
    for n,order in batches.items():
        assert n==len(order)
        assert types[order[0]][0]>(n-1)*max(GAPS)
    return types,batches

def run(method, order, types, gap, rows):
    n = len(order)
    p,d = zip(*(types[c] for c in order))
    arrivals = [i*gap for i in range(n)]
    # 0 号先到空机。它完工前余者已全部抵达，均在等待。
    assert 0<gap and arrivals[-1]<p[0]
    logp = {u:D(u).ln() for u in set(p)}
    history, pending = [], set(range(n))
    t = total = 0
    score = D(0)
    minsep = D('Infinity')
    while pending:
        if not history:
            i = 0
        elif method == 'FCFS':
            i = min(pending)
        elif method == 'LCFS':
            i = max(pending)
        else:
            # 逐次重算全体候选。对优先级取对数，去掉共同项 ln(UNIT)。
            def priority(j):
                return (-D(t-arrivals[j])/d[j]-logp[p[j]],-d[j],-arrivals[j])
            ranks = sorted(((priority(j),j) for j in pending),reverse=True)
            i = ranks[0][1]
            if len(ranks)>1:
                minsep = min(minsep,ranks[0][0][0]-ranks[1][0][0])
            # 独立核对先在各类选最新，再跨类比较的写法。
            latest = {}
            for j in pending:
                latest[order[j]] = max(latest.get(order[j],-1),j)
            assert i==max(latest.values(),key=priority)
        w = t-arrivals[i]
        assert w>=0
        s = (-D(w)/d[i]).exp()
        finish = t+p[i]
        total += finish-arrivals[i]
        score += s
        if rows is not None:
            rows.append([n,method,len(history)+1,i,order[i],fmt(p[i]),fmt(d[i]),
                         fmt(arrivals[i]),fmt(t),fmt(finish),fmt(w),fmt(w+p[i]),f'{s:.16E}'])
        pending.remove(i)
        history.append(i)
        t=finish
    assert t==sum(p) and sorted(history)==list(range(n))
    assert total==sum((n-k)*p[j] for k,j in enumerate(history))-sum(arrivals)
    if method=='QoSbased':
        # 仅对这张小表核对可预见的顺序，实际执行按动态比较。
        expected=[0]+sorted(range(1,n), key=lambda i:(p[i],-d[i],-i))
        assert history==expected and minsep>D('1e-10')
    return total,score*10,history,minsep

def check_rank(types,n,order):
    # 到达间隔可逐项独立改变。只需核对本批 0 号开工后尚余的各类。
    used=sorted(set(order[1:]),key=lambda c:(types[c][0],-types[c][1]))
    t0=types[order[0]][0]
    latest=(n-1)*max(GAPS)
    for a,c in enumerate(used):
        pa,da=types[c]
        for other in used[a+1:]:
            pb,db=types[other]
            assert pa<=pb and da>=db
            # 最不利的到达时刻分配为较优类最早到、较差类最晚到。
            # 下式是两者对数优先级之差的下界，对 t>=t0 单调不减。
            z=(D(pb)/pa).ln()+D(t0-latest)/db-D(t0)/da
            assert z>D('1e-8'),(n,c,other,z)

def hue_report(checks, out):
    # 额外统计预测位置足够分离时的颜色。保留所有距离门槛，避免把重叠当成支持特定颜色。
    rows=[['PDF物理页','方法','距其他预测线最少行数','列点数','色别不符']]
    for page in (89,90):
        coords=np.array([[[r[2],r[3],r[5]] for r in checks[1:]
                           if r[0]==page and r[1]==method] for method in METHODS])
        x=coords[0,:,0]
        y=coords[:,:,1]
        c=coords[:,:,2]
        ok=np.stack([c[0]>0,c[1]<0,abs(c[2])<=5])
        for j,method in enumerate(METHODS):
            dist=np.min(abs(y[j]-np.delete(y,j,axis=0)),axis=0)
            for k in range(11):
                keep=dist>=k
                rows.append([page,method,k,int(keep.sum()),int((keep&~ok[j]).sum())])
        first=x<=557
        print('首段',page,'起止列',x[first][[0,-1]],'三色各自符合的列数',ok[:,first].sum(axis=1),
              '三线同一行列数',int((np.ptp(y[:,first],axis=0)==0).sum()),
              '红蓝同一行列数',int((y[0,first]==y[1,first]).sum()))
        if page==89:
            assert np.ptp(y[:,first],axis=0).max()==1
        if page==90:
            assert np.all(ok[:,(x>=535)&first])
    save(out/'色别.csv',rows)

def image_data(path,page):
    pg=pypdf.PdfReader(path).pages[page-1]
    obj=next(iter(pg['/Resources']['/XObject'].get_object().values())).get_object()
    im=Image.open(BytesIO(obj.get_data())).convert('RGB')
    assert im.size==(1440,2036)
    rgb=np.asarray(im,dtype=np.int32)
    gray=255-rgb.mean(axis=2)
    r,g,b=rgb.transpose(2,0,1)
    dark=(255000-299*r-587*g-114*b)/1000
    def line(signal,ticks,seeds):
        centers=[]
        for seed in seeds:
            u=np.flatnonzero(abs(np.arange(len(signal))-seed)<=2)
            centers.append(np.average(u,weights=(signal[u]-10).clip(0)))
        return np.polyfit(ticks,np.array(centers),1)
    if page==90:
        top,bottom,x0,y0,step,unit,num=710,976,477.3,985.3,51.12,50,7
    else:
        top,bottom,x0,y0,step,unit,num=1410,1692,477.8,1697.8,44.9,500,8
    u,v=np.arange(10)*20,np.arange(num)*unit
    sx,bx=line(np.median(gray[top:bottom],axis=0),u,x0+2.668*u)
    sy,by=line(np.median(gray[:,665:1004],axis=1),v,y0-step*v/unit)
    return dark,r-b,(sx,bx,sy,by)

def compare(path,out,totals):
    checks=[['PDF物理页','方法','列','标称行','标称亮度差','红减蓝','最小可能行','最大可能行','最小亮度差']]
    for page,counts,threshold in ((89,NT,45),(90,NS,50)):
        dark,hue,(sx,bx,sy,by)=image_data(path,page)
        X=bx+np.asarray(counts)*sx
        columns=np.arange(int(np.ceil(X[0])),int(np.ceil(X[-1])))
        assert len(columns)==488
        for method in METHODS:
            candidates=[]
            for gap in GAPS:
                values=[float(totals[gap,n,method][page-89]) for n in counts]
                candidates.append(np.rint(by+sy*np.interp(columns,X,values)).astype(int))
            md,mm,num=300,300,0
            for j,x in enumerate(columns):
                y=candidates[1][j]
                low,high=min(z[j] for z in candidates),max(z[j] for z in candidates)
                rr=np.arange(low,high+1)
                # 将整段允许范围都检验，包括端点行间可能的每个像素。
                assert min(dark[rr,x])>=threshold,(page,method,x,rr)
                if page==89 and x>=705:
                    colors=hue[rr,x]
                    if method=='FCFS':
                        assert np.all(colors>0)
                    elif method=='LCFS':
                        assert np.all(colors<0)
                    else:
                        assert np.all((abs(colors)<=5)&(rr>=1500)&(rr<=1664))
                checks.append([page,method,x,y,f'{dark[y,x]:.3f}',hue[y,x],low,high,f'{min(dark[rr,x]):.3f}'])
                md=min(md,dark[y,x])
                mm=min(mm,min(dark[rr,x]))
                num+=len(rr)
            print(page,method,len(columns),'标称最小亮度差',md,'全范围',mm,'需检像素',num)
    assert len(checks)==1+2928
    save(out/'笔画.csv',checks)
    hue_report(checks,out)

def main(source,out):
    if source.is_dir():
        files=list(source.glob('文献1_*.pdf'))
        if len(files)!=1:
            raise ValueError('请给出唯一的文献 1 原件或所在论文目录')
        source=files[0]
    out.mkdir(exist_ok=True,parents=True)
    print('Python',platform.python_version(),'NumPy',np.__version__,'Pillow',PIL.__version__,'pypdf',pypdf.__version__)
    types,batches=inputs()
    details=[['请求数','方法','开工序号','请求号','类别','耗时','期限','到达','开工','完工','等待','响应','单项得分']]
    summary=[['请求数','方法','总响应时间','图6-3有标记','总分乘十','图6-4有标记','整数候选','与候选差值']]
    byclass=[['请求数',*types,'最短耗时','最长耗时','最长除最短']]
    res={}
    errors=[]
    for n,order in batches.items():
        check_rank(types,n,order)
        counts=Counter(order)
        p=[types[c][0]for c in order]
        byclass.append([n,*[counts[c]for c in types],fmt(min(p)),fmt(max(p)),f'{max(p)/min(p):.6f}'])
        for gap in GAPS:
            runs=[run(method,order,types,gap,details if gap==100 else None) for method in METHODS]
            assert runs[0][0]+runs[1][0]==n*(p[0]+sum(p))-n*(n-1)*gap
            assert runs[0][0]-runs[1][0]==sum((n-2*i)*p[i]for i in range(1,n))
            for j,(method,(t,y,_,_)) in enumerate(zip(METHODS,runs)):
                res[gap,n,method]=(D(t)/UNIT,y)
                s0=SCORE[j][NS.index(n)] if n in NS else None
                if s0 is not None:
                    assert abs(y-s0)<D('0.5')
                if gap==100:
                    if s0 is not None:
                        errors.append(abs(y-s0))
                    summary.append([n,method,fmt(t),int(n in NT),f'{y:.10f}',int(n in NS),
                                    s0 or '',f'{y-s0:.10f}' if s0 else ''])
    assert len(details)==1+3*847 and len(errors)==24
    print('标称分数最大偏差',max(errors))
    compare(source,out,res)
    for name,rows in [('构造逐项',details),('构造结果',summary),('类别计数',byclass)]:
        save(out/(name+'.csv'),rows)

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else BASE/'读数')

