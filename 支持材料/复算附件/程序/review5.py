"""从文献5原PDF的描边路径逐一复算32根柱和44个点。不依赖此前提取的CSV。
python review5.py [核心论文包目录或原PDF路径] [输出目录]
"""
import csv
from itertools import pairwise
from pathlib import Path
from sys import argv
from pypdf import PdfReader
from pypdf.generic import ContentStream

source=Path(argv[1]) if len(argv)>1 else Path('核心论文包')
out=Path(argv[2]) if len(argv)>2 else Path.cwd()
out.mkdir(parents=True,exist_ok=True)
pdf=PdfReader(next(source.glob('文献5_*.pdf')) if source.is_dir() else source)
sizes=['16KB','32KB','64KB','128KB','256KB','512KB','1MB','2MB','4MB','8MB','16MB']
drives=['Xen','eCryptofs','dm-crypt','TCCVSS']
ops=['read','write']

def save(name,heads,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(heads.split())
        for r in rows:
            assert len(r)==len(heads.split())
            w.writerow([round(v,7) if isinstance(v,float) else v for v in r])

def paths(num):
    # 仅取描边，剔除后绘的图例和图例框。所有轴线、柱顶、符号都在同一纵向变换下，故比值直接用内部单位。
    p=pdf.pages[11 if num<74 else 12]
    stream=p['/Resources']['/XObject'][f'/Fm{num}'].get_object()
    ops=ContentStream(stream,pdf).operations
    stroke=[]
    points=[]
    for val,cmd in ops:
        if cmd==b'rg' and list(val)==[1,1,1]:
            break
        if cmd==b'w': width=float(val[0])
        if cmd==b'cm': transform=tuple(map(float,val))
        if cmd==b'm': points=[]
        if cmd in (b'm',b'l',b'c'):
            points.append((float(val[-2]),-float(val[-1])))
        if cmd==b'S':
            assert transform in [(1,0,0,-.999997,0,0),(.999999,0,0,-1,0,0)]
            stroke.append((width,points))
    verticals=[p for w,p in stroke if len(p)==2 and p[0][0]==p[1][0]]
    axis=max(verticals,key=lambda p:abs(p[1][1]-p[0][1]))
    x0=axis[0][0]
    y0,y1=sorted(pt[1] for pt in axis)
    return x0,y0,y1,stroke

def figure7():
    rows=[]
    vals={}
    checks=[]
    for j,(access,size,limit) in enumerate([('sequential','512B',6),('sequential','64KB',60),('random','512B',5),('random','64KB',40)]):
        panel='abcd'[j]
        x0,y0,y1,st=paths(70+j)
        bars=sorted([(p[0][0],p[1][0],p[0][1],w) for w,p in st if len(p)==2 and
                     230<p[1][0]-p[0][0]<270 and p[1][1]==p[0][1]])
        assert len(bars)==8
        for k,(left,right,y,width) in enumerate(bars):
            # 柱的两条垂直侧边也必须从零轴延伸至该柱高。
            for x in [left,right]:
                assert any(len(p)==2 and p[0][0]==p[1][0]==x and sorted([p[0][1],p[1][1]])==[y0,y] for w,p in st)
            drive,operation=drives[k//2],ops[k%2]
            value=(y-y0)*limit/(y1-y0)
            error=width*limit/(y1-y0)
            rows.append([panel,access,size,drive,operation,y0,y1,limit,left,right,y,width,value,error])
            vals[panel,drive,operation]=(value,error)
    save('fig7_32.csv','panel access block_size bar_label operation y_origin y_max axis_MB_s x_left x_right y_bar stroke_width value_MB_s stress_MB_s',rows)
    def compare(p,d,q,e,o):
        a,i=vals[p,d,o]
        b,j=vals[q,e,o]
        checks.append([p,d,q,e,o,a,b,a-b,100*(a/b-1),a-b-i-j,a-b+i+j])
    for o in ops:
        for p in 'abcd':
            for d in drives[1:]:
                compare(p,d,p,'Xen',o)
            for d in drives[1:3]:
                compare(p,'TCCVSS',p,d,o)
        for p,q in [('a','c'),('b','d')]:
            for d in drives:
                compare(p,d,q,d,o)
    assert len(checks)==56
    save('fig7_56comparisons.csv','panel_A drive_A panel_B drive_B operation A_MB_s B_MB_s A_minus_B_MB_s A_vs_B_pct stress_min_diff stress_max_diff',checks)
    for z in checks:
        if z[0]==z[2] and ((z[3]=='dm-crypt' and z[7]>0) or (z[3]=='eCryptofs' and z[7]<0)):
            print('图7方向例外',z)
        if z[3]=='Xen' and z[0]==z[2]:assert z[-1]<0
        if z[0]!=z[2]:assert z[-2]>0
        if z[0]==z[2] and z[3] in drives[1:3]:assert z[-2]*z[-1]>0
    return vals

def figure8():
    rows=[]
    trends=[]
    for num,op,limit in [(74,'write',14000),(75,'read',12000)]:
        x0,y0,y1,st=paths(num)
        scale=limit/(y1-y0)
        # 闭合矩形由四个角组成，圆描边为四段贝塞尔，末端重合。分别用两对相对顶点中点。
        sq=sorted([(p,w) for w,p in st if len(p)==4])
        cir=sorted([(p,w) for w,p in st if len(p)==5 and p[0]==p[-1]])
        assert len(sq)==len(cir)==11,(len(sq),len(cir))
        ticks=[p[0][1] for w,p in st if len(p)==2 and p[1][0]==x0 and p[0][0]<x0 and p[0][1]==p[1][1]]
        assert len(ticks)==1+limit//1000
        ngrid=1615
        assert all(abs((v-y0)/(y1-y0)*ngrid-i*1000*ngrid/limit)<.502 for i,v in enumerate(ticks))
        step=limit/ngrid
        measured=[]
        for size,((s,w1),(c,w2)) in zip(sizes,zip(sq,cir)):
            x=(s[0][0]+s[2][0])/2
            z=(c[0][0]+c[2][0])/2
            assert abs(x-z)<.02
            a=(s[0][1]+s[2][1])/2
            b=(c[1][1]+c[3][1])/2
            assert abs(b-c[0][1])<.02
            A=(a-y0)*scale
            B=(b-y0)*scale
            for d,y,v,w in [('Xen',a,A,w1),('TCCVSS',b,B,w2)]:
                rows.append([op,size,d,y0,y1,limit,x,y,v,round(v/step),w*scale])
                assert abs(v/step-round(v/step))<.01
            measured.append((size,A,B,step,w1*scale,w2*scale))
        for (i,x,y,e,wx,wy),(j,u,v,f,wu,wv) in pairwise(measured):
            d0,d1=x-y,u-v
            t0,t1=1-y/x,1-v/u
            # 同一轴上的原始读数各允许上下浮动一个整格。最不利条件下两点绝对/相对差距变化界。
            rel_hi=100*((y+e)/(x-e)-(v-f)/(u+f))
            rel_lo=100*((y-e)/(x+e)-(v+f)/(u-f))
            whi=d1-d0+wx+wy+wu+wv
            wlo=d1-d0-wx-wy-wu-wv
            wrel_hi=100*((y+wy)/(x-wx)-(v-wv)/(u+wu))
            wrel_lo=100*((y-wy)/(x+wx)-(v+wv)/(u-wu))
            trends.append([op,i,j,d0,d1,d1-d0,d1-d0-2*(e+f),d1-d0+2*(e+f),100*t0,100*t1,100*(t1-t0),rel_lo,rel_hi,wlo,whi,wrel_lo,wrel_hi])
    save('fig8_44.csv','operation block_size label y_origin y_max axis_KB_s x_center y_center value_KB_s grid stroke_KB_s',rows)
    save('fig8_20trends.csv','operation start end gap_start_KB_s gap_end_KB_s gap_change_KB_s stress_lo_KB_s stress_hi_KB_s loss_start_pct loss_end_pct loss_change_pp stress_lo_pp stress_hi_pp stroke_lo_KB_s stroke_hi_KB_s stroke_lo_pp stroke_hi_pp',trends)
    for row in trends:
        if row[7]<0 and row[12]<0:print('图8差距缩小',row)
    return rows

if __name__=='__main__':
    figure7()
    figure8()
