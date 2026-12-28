"""比较两版原图。运行 python compare.py [深圳大学两篇所在目录] [2014年PDF路径] [输出目录]。
脚本依赖同目录 source.py。使用 PDF 直接嵌图，所有坐标以左上角为 (0,0)，按 0 起算。"""
from source import *
from math import log,log2

def runs(mask):
    idx=np.flatnonzero(mask)
    return [u for u in np.split(idx,1+np.flatnonzero(np.diff(idx)>1)) if len(u)]

# 顺序按版面横轴标签手工校录，时间的标注皆为 min。图 1 中的执行时间单位则不同。
N07=[1]+list(range(2,23,2))
N14=N07[:-1]
H07=[0,.03,.04,.14,.15,2,4,6,8,10,10.1,10.2,10.3,10.4,10.5,10.6,10.7]
H14=[0,.03,.04,.14,.15,2,4,6,8,9.6,9.8,10,10.1,10.2,10.3,10.4]
# 2007 年扫描页。各标记的横坐标和初定位纵坐标，单位为原嵌图像素。
X07={1:[982,1022,1061,1101,1141,1180,1220,1260,1299,1339,1378,1418],
     3:[226,282,336,391,445,500,555,609,664,718,773],
     4:[209,244,281,316,351,386,421,456,491,526,561,595,630,665,700,733,770]}
prior={(1,'both'):[1218,1210],
       (3,'new'):[1086,1021,979,974,978,964,972,997,1025,1050,1071],
       (3,'base'):[1086,1038,1007,1011,1008,1003,1017,1028,1049,1067,1088],
       (4,'H'):[1567,1568,1342,1277,1277,1278,1278,1278,1279,1281,1320,1346,1378,1454,1498,1573,1574]}
# y 底、预估从左到右的下倾、y 顶、底值、顶值。图 1 按物理等分刻线校准。
A07={1:(1417.5,.5,1169.,0,160),3:(1114.,5.,940.,.4,.9),4:(1567.5,6.,1266.,0,4)}
# 2014 年原生分块嵌图拼接后，底线和纵轴为 7 px 宽，取中线。 
A14={1:(236,2487,1794,72,0,160,N14),2:(235,3304,1379,88,.4,.9,N14[1:]),3:(261,2921,1379,88,0,2.5,H14)}
def axis07(k,cut=159):
    # 每列预估基线上下 3 px 搜索，仅保留 1 或 2 像素厚且中心在预估线 2 px 内的列。
    b,t,u,low,high=A07[k]
    x0,x1=X07[k][0],X07[k][-1]
    pairs=[]
    for x in range(x0+7,x1-7):
        y=b+t*(x-x0)/(x1-x0)
        start=int(y)-2
        p=np.flatnonzero(sun[k][start:start+6,x]<cut)+start
        if len(p) in (1,2) and abs(p.mean()-y)<=2:
            pairs.append([x,p.mean()])
    a=np.array(pairs)
    fit=np.polyfit(a[:,0],a[:,1],1)
    length=np.polyval(fit,x0)-u
    return fit,length,len(a),max(abs(np.polyval(fit,a[:,0])-a[:,1]))

def symbol07(k,x,y,cut=159,square=False):
    # 7 像素宽的标记中心窗口，读纵向连续投影的中点。图例不在窗口中。
    start=y-6
    rows=(sun[k][start:y+7,x-3:x+4]<cut).sum(1)
    rr=runs(rows>=(5 if square else 2))
    v=max(rr,key=len)+start
    assert len(v)>=4
    return v.mean()

def lines07(cut=159,pad=7,shift=0):
    # 图 1 在 n>=4 后两标记常遮挡，改用两相邻点之间可分开的上下连线分别拟合。
    # 同一内点由左右两段线性外推的均值给出。上下次序由正文明述及可辨认的菱形、方形确定。
    a=sun[1]
    x=X07[1]
    fits={i:[] for i in range(2,len(x))}
    detail=[]
    for i in range(2,len(x)-1):
        q=[]
        for j in range(x[i]+pad,x[i+1]-pad+1):
            parts=runs(a[1310:1413,j]<cut)
            if len(parts)==2 and all(len(p)<=3 for p in parts):
                r,z=[p.mean()+1310 for p in parts]
                if z-r<=9:q.append([j,z,r])
        q=np.array(q)
        assert len(q)>8
        c=np.polyfit(q[:,0],q[:,1:],1)
        pred=np.column_stack((np.array(x[i:i+2])+shift,np.ones(2))) @ c
        for t in (0,1):fits[i+t].append(pred[t])
        resid=np.column_stack((q[:,0],np.ones(len(q)))) @ c-q[:,1:]
        detail.append([N07[i],N07[i+1],len(q),*pred[0],*pred[1],*abs(resid).max(axis=0)])
    return {i:np.mean(v,axis=0) for i,v in fits.items()},detail

def read07(cut=159,pad=7,shift=0):
    lines,detail=lines07(cut,pad,shift)
    out={}
    for k,keys,groups in [(1,N07,['new','base']),(3,N07[1:],['new','base']),(4,H07,['H'])]:
        fit,length,_,_=axis07(k,cut)
        b,t,u,low,high=A07[k]
        for i,(n,x) in enumerate(zip(keys,X07[k],strict=True)):
            for j,g in enumerate(groups):
                if k==1 and i>=2:
                    y=lines[i][j]; method='相邻线段'
                else:
                    overlap=(k==1 or (k==3 and i==0))
                    y=symbol07(k,x+shift,prior[k,'both' if k==1 else g][i],cut,overlap)
                    method='共用可见标记' if overlap else '标记中心'
                v=low+(np.polyval(fit,x+shift)-y)*(high-low)/length
                out[(k,n,g)]=(x+shift,y,v,method)
    return out,detail

def read14(cut=100,ratio=.65):
    out={}
    for k,(x0,x1,b,t,low,high,labels) in A14.items():
        a=ent[k]
        red=(a[:,:,0]>200)&(a[:,:,1]<50)&(a[:,:,2]<50)
        black=(a.max(2)<cut)
        for n,x in zip(labels,np.rint(np.linspace(x0,x1,len(labels))).astype(int),strict=True):
            sl=slice(max(x-12,x0+5),min(x1,x+13))
            width=sl.stop-sl.start
            rr=runs(red[:,sl].sum(1)>ratio*width)
            bb=runs(black[:,sl].sum(1)>ratio*width)
            def record(g,y,how):
                out[k,n,g]=(x,y,low+(b-y)*(high-low)/(b-t),how)
            if k<3:
                y=max(rr,key=len).mean()
                record('base',y,'红圆')
                if n<=2:
                    # 黑色方形绝大部分被红圆盖住，右角仍露出上下边界。
                    u=int(y)-20
                    ys=np.flatnonzero(black[u:u+41,x+16])+u
                    assert ys[-1]-ys[0]==37
                    record('new',(ys[0]+ys[-1])/2,'露出上下角')
                elif k==1:
                    edge=max(r[-1] for r in bb if y<r[-1]<b-10)
                    record('new',edge-18.5,'黑方下缘回推')
                else:
                    r=max(bb,key=len)
                    assert len(r)==38
                    record('new',r.mean(),'黑方')
            else:
                r=max(bb,key=len)
                assert len(r) in (23,38)
                # 横坐标另取自黑方块上缘内第六行的实测边界，不以等距的初始窗口代替。
                h=max((u for u in runs(black[r[0]+6,:]) if u[0]<=x<=u[-1]),key=len)
                if n==labels[0]:x=h[-1]-18.5
                elif n==labels[-1]:x=h[0]+18.5
                else:
                    assert len(h)==38
                    x=h.mean()
                record('H',r[0]+18.5,'黑方上缘回推' if len(r)==23 else '黑方')
    return out

a,d=read07();b=read14()
save('拟合.csv','左节点 右节点 保留列数 PCE左y TLV左y PCE右y TLV右y PCE最大残差px TLV最大残差px',d)
save('坐标轴.csv','2007图号 基线斜率 基线截距 纵轴跨度px 拟合列数 最大残差px',
     [[k,*axis07(k)[0],*axis07(k)[1:]] for k in A07])
# 栅格读图敏感性，数值均非统计置信区间。
tests07=[read07(c,p,s)[0] for c in (110,159,205) for p in (6,7,9) for s in (-1,0,1)]
tests14=[read14(100,r) for r in (.60,.75)]
rows=[]
for year,vals,tests in [(2007,a,tests07),(2014,b,tests14)]:
    for (k,n,g),(x,y,v,how) in vals.items():
        m={2007:{'new':'PCEBLB','base':'TLVBLB','H':'熵'},2014:{'new':'MEMBLB','base':'TTVBLB','H':'熵'}}[year][g]
        delta=max(abs(v-r[k,n,g][2])for r in tests)
        unit=('min' if year==2007 else 'ms') if k==1 else ('lb' if year==2007 else 'ln') if g=='H' else '1'
        rows.append([year,k,n,m,x,y,v,unit,how,delta])
save('原始读图.csv','年 图 横轴标签 系列 x_px y_px 读数 纵轴单位或对数底 读法 敏感性最大变动',rows)
for year,k in ((2007,1),(2007,3),(2007,4),(2014,1),(2014,2),(2014,3)):
    print(year,k,'sensitivity',max(r[-1] for r in rows if r[:2]==[year,k]))
def value(src,k,n,g):return src.get((k,n,g),(None,None,''))[2]
def diff(v,w):return w-v if v!='' and w!='' else ''
comp=[]
for n in N07:
    for g in ['new','base']:
        s=value(a,1,n,g); t=value(b,1,n,g)
        e=value(a,3,n,g); f=value(b,2,n,g)
        comp.append([n,g,s,t,diff(s,t),e,f,diff(e,f),n*e*s if e!='' else '',n*f*t if f!='' else ''])
save('同节点.csv','节点 组别 2007分钟 2014毫秒 仅数码差14减07 2007效率 2014效率 效率差14减07 2007条件推算nET分钟 2014条件推算nET毫秒',comp)
h=[]
for n in sorted(set(H07+H14)):
    i=a.get((4,n,'H'),['','',''])
    j=b.get((3,n,'H'),['','',''])
    v=i[2]/log2(15) if i[2]!='' else ''
    w=j[2]/log(9) if j[2]!='' else ''
    margin=.05/log2(15)+.01/log(9)
    gap=diff(v,w)
    h.append([n,i[0],i[2],v,j[0],j[2],w,gap,max(0,abs(gap)-margin) if gap!='' else ''])
save('同时间.csv','时间min 2007横坐标px 2007读数lb 2007除以lb15 2014横坐标px 2014读数ln 2014除以ln9 各除以各自上限后差14减07 扰动后最小绝对差',h)
print('以 min 标记的横轴共有标签数',len(set(H07)&set(H14)))
# 额外的条件检验。合并读图偏差分别扩至约 3 和 5 px，远大于参数变动测试。
# 等价性要求同一组内 nET（或 (n-1)ET）与串行图读 T1 相容。
cfg=[(2007,a,3,N07,2,.01),(2014,b,2,N14,.5,.002)]
test=[]
for year,r,k,ns,dt,de in cfg:
    for g in ['new','base']:
        t1=value(r,1,1,g)
        for adjust in [0,1]:
            incompatible=[]
            for n in ns[1:]:
                p=n-adjust
                t=value(r,1,n,g);e=value(r,k,n,g)
                l=p*(t-dt)*(e-de);u=p*(t+dt)*(e+de)
                overlap=(l<=t1+dt and u>=t1-dt)
                test.append([year,g,n,p,t,e,p*t*e,l,u,t1-dt,t1+dt,int(overlap)])
                if not overlap:incompatible.append(n)
            print(year,g,'使用p=n-'+str(adjust),'下与单节点串行时长不相容',incompatible)
save('条件检验.csv','年 组别 n p 时间 效率 pET pET下限 pET上限 串行时间下限 串行时间上限 与串行单点区间相交',test)
# 横轴上共同标示的时刻，分别保留图中原顺序、图中测量位置与实际时间间隔。
series=[]
for year,r,k,labels in [(2007,a,4,H07),(2014,b,3,H14)]:
    xx=np.array([r[k,t,'H'][0] for t in labels])
    for i,t in enumerate(labels):
        series.append([year,i+1,t,xx[i],xx[i]-xx[i-1] if i else '',t-labels[i-1] if i else ''])
    print(year,'横坐标相邻横距范围 px',min(np.diff(xx)),max(np.diff(xx)))
save('标示时刻.csv','年 序号 时间min 取样列x_px 上一段横距px 上一段时长min',series)
# 数码比的反证只比较同一图内 10 节点耗时 / 单节点耗时，固定换算系数在比值中消去。
ratios=[]
for year,r,k,ns,dt,de in cfg:
    for g in ['new','base']:
        t1=value(r,1,1,g);tn=value(r,1,10,g)
        t16=value(r,1,16,g);t4=value(r,1,4,g)
        # 取 4 和 16 两个可分辨的锚点，统一比例与固定加数同时消去。保守放宽分子与分母。
        u=tn-t16;v=t4-t16
        ratios.append([year,g,tn/t1,(tn-dt)/(t1+dt),(tn+dt)/(t1-dt),u/v,(u-2*dt)/(v+2*dt),(u+2*dt)/(v-2*dt)])
save('时间相对值.csv','年 组别 T10除以T1 比值下限 比值上限 (T10-T16)除以(T4-T16) 扣后下限 扣后上限',ratios)
import re
body=' '.join(' '.join(p.get_text().split()) for p in z).split('References')[0]
print('2014 正文中检出的数字引文',re.findall(r'\[[\d\-,– ]+\]',body))
assert len(set(H07)&set(H14))==14 and H07[:9]==H14[:9] and H07[9]!=H14[9]
for j in (4,7):assert max(r[j] for r in ratios[:2])<min(r[j-1] for r in ratios[2:])
for src,k,ns in [(a,3,N07),(b,2,N14)]:
    for g in ['new','base']:
        assert max(ns[1:],key=lambda n:value(src,k,n,g))==12
