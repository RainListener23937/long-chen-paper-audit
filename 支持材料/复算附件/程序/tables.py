"""三份调度表与两份迁移表。期刊按原坐标读取。博士论文为扫描件，给出第 91 页表区和校读的 OCR 记录。"""
from pathlib import Path
import csv, sys, math, re
import pymupdf as fitz
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('核心论文包')
base=Path(__file__).resolve().parents[1]
def get(di,n):
    return fitz.open(next(root.glob(f'文献{di}*.pdf')))[n-1]
def crop(p,roi,fn):
    w,h=p.rect.width,p.rect.height
    x0,y0,x1,y1=roi
    p.get_pixmap(dpi=230,clip=fitz.Rect(x0*w,y0*h,x1*w,y1*h)).save(fn)
def journal(d,n,yrange,roi,filename):
    p=get(d,n)
    crop(p,roi,filename)
    words=[(b/p.rect.height,a/p.rect.width,t) for a,b,c,e,t,*_ in p.get_text('words')
           if yrange[0]<b/p.rect.height<yrange[1]]
    yy=sorted((y,k) for y,x,k in words if k in list('ABCDE'))
    assert [s for _,s in yy]==list('ABCDE')
    rows=[]
    for y,_ in yy:
        r=[int(t) for x,t in sorted((x,t) for a,x,t in words if abs(a-y)<.004 and x>.4 and re.fullmatch('[0-9]+',t))]
        assert len(r)==2
        rows.append(tuple(r))
    hs=tuple(t for x,t in sorted((x,t) for a,x,t in words if re.fullmatch(r'1[.]\d{4}',t)))
    assert len(hs)==2
    return rows,hs
def h(x):
    s=sum(x)
    return math.fsum(-(v/s)*math.log(v/s) for v in x if v)
def stats(v):
    s=sum(v); m=s/len(v); ss=math.fsum((a-m)**2 for a in v)
    return [s,m,round(h(v),10),round(ss,8),round(ss/len(v),8)]
def dissertation():
    p=get(1,91)
    crop(p,(.216,.103,.797,.344),'D1_77.png')
    assert not p.get_text().strip()
    t=(base/'底稿'/'表6-1扫描识读.txt').read_text(encoding='utf-8').splitlines()
    assert t[5]=='FCFS' and t[18]=='QoSbased'
    assert t[6:11]==[f'节点{i}' for i in range(1,6)]
    return list(zip(map(int,t[12:17]),map(int,t[19:24]))),(t[17],t[24])
def main():
    a=journal(2,7,(.772,.86),(.15,.718,.858,.865),'D2_17.png')
    b=journal(3,14,(.151,.255),(.193,.091,.808,.26),'D3_5690a.png')
    c=dissertation()
    u=journal(2,8,(.30,.410),(.142,.240,.860,.422),'D2_18.png')
    v=journal(3,14,(.495,.60),(.19,.43,.81,.60),'D3_5690b.png')
    assert a==b==c and u==v
    infos=[(2,17,'1','traditional','new',a),(3,5690,'1','TTVBLB','MEMBLB',b),(1,77,'6-1','FCFS','QoSbased',c),
           (2,18,'2','traditional','new',u),(3,5690,'2','TTVBLB','MEMBLB',v)]
    with open('tables.csv','w',encoding='utf-8-sig',newline='') as f,open('tables_statistics.csv','w',encoding='utf-8-sig',newline='') as g:
        q,w=csv.writer(f),csv.writer(g)
        q.writerow(['文献','印刷页','表','节点','左列标签简写','左值','右列标签简写','右值','右减左'])
        w.writerow(['文献','印刷页','表','算法列','合计','均值','复算熵','离均差平方和','总体方差','刊载熵'])
        for d,n,t,l,r,(rows,hs) in infos:
            for j,(x,y) in enumerate(rows): q.writerow([d,n,t,'ABCDE'[j] if d!=1 else j+1,l,x,r,y,y-x])
            for name,col,entropy in zip((l,r),zip(*rows),hs):
                assert f'{h(col):.4f}'==entropy
                w.writerow([d,n,t,name,*stats(col),entropy])
                print(d,n,t,name,*col,*stats(col),entropy)
    print('按原行序比较，三表调度结果及刊载熵相同，两表迁移结果及刊载熵相同。')
    print('两算法从调度后至迁移后的逐节点净差',[[b0-a0 for a0,b0 in zip(x,y)] for x,y in zip(zip(*a[0]),zip(*u[0]))])
    print('同一批权重可以按算术配出四列，不表示算法能产生它们。各机权重 2 的任务数固定为 3,3,3,2,2。')
    for col in (*zip(*a[0]),*zip(*u[0])):
        singles=[x-2*t for x,t in zip(col,[3,3,3,2,2])]
        assert min(singles)>=0 and sum(singles)==37
        print('负载',col,'权重 1 的任务数',singles)
if __name__=='__main__': main()
