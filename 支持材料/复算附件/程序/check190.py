"""用原PDF嵌图核对[1]图6-3、6-4和[3]图4、5。输入目录为核心论文包。"""
import csv
import sys
from pathlib import Path
import numpy as np
import pypdf
import PIL

SOURCE = Path(sys.argv[1]) if len(sys.argv)>1 else Path("核心论文包")
OUT = Path(sys.argv[2]) if len(sys.argv)>2 else Path(".")
LABELS = ["QoSbased","FCFS","LCFS"]
# 半带宽、端点排除宽度（像素）、另一颜色扣除系数
VARIANTS = [(5,9,.45),(4,10,.20),(4,8,.1),(4,10,.75),(6,12,.3),(3,10,.25),(5,10,0)]

def read(i):
    files=list(SOURCE.glob(f"文献{i}_*.pdf"))
    if len(files)!=1: raise ValueError(f"应有唯一的文献{i} PDF")
    print("读取",files[0].name)
    return pypdf.PdfReader(files[0])

def write(name,heads,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(heads.split())
        for row in rows:
            assert len(heads.split())==len(row)
            writer.writerow([("%.4f"%x if np.isfinite(x) else "") if isinstance(x,(float,np.floating)) else x for x in row])

def prep(reader,n):
    # 人工圈选像素近邻，仅用于定位。最终横值通过蓝色三角反推，纵值由相邻线段外推。
    a=np.asarray(reader.pages[n-1].images[0].image.convert("RGB"),np.int16)
    if a.shape!=(2036,1440,3): raise ValueError("图像分辨率与原件不一致")
    r,g,b=a.transpose(2,0,1)
    d=255-a.mean(axis=2)
    h=(255-a.max(axis=2))
    if n==90:
        p0=477.3;py0=985.3;step=51.12;unit=50
        x0=[496,557,611,664,771,824,904,984]
        targets=[[971,910,868,828,745,716,674,648],[972,957,926,873,842,815,798,776],[973,953,919,885,846,809,783,761]]
        gy=np.median(d[:,665:1004],axis=1);gx=np.median(d[710:976],axis=0)
    else:
        p0=477.8;py0=1697.8;step=44.9;unit=500
        x0=[496,558,665,745,825,905,985]
        targets=[[1695,1687,1670,1649,1619,1576,1520],[1695,1689,1666,1630,1549,1477,1353],[1695,1688,1663,1639,1567,1495,1380]]
        gy=np.median(d[:,665:1004],axis=1);gx=np.median(d[1410:1692],axis=0)
    def centers(m,est):
        ans=[]
        for x in est:
            idx=np.where(np.abs(np.arange(len(m))-x)<=2)[0]
            w=(m[idx]-10).clip(0)
            ans.append(np.average(idx,weights=w))
        return np.array(ans)
    xv=np.arange(0,200,20)
    yv=np.arange(0,(7 if n==90 else 8)*unit,unit)
    xx=centers(gx,p0+2.668*xv)
    yy=centers(gy,py0-step*yv/unit)
    sx,bx=np.polyfit(xv,xx,1)
    sy,by=np.polyfit(yv,yy,1)
    print(n, "网格线性拟合", sx,bx,sy,by, "最大像素残差",np.max(abs(xv*sx+bx-xx)),np.max(abs(yv*sy+by-yy)))
    markers=np.full((3,len(x0),2),np.nan)
    grid=[]
    for axis,ticks,coords,slope,intercept in [("x",xv,xx,sx,bx),("y",yv,yy,sy,by)]:
        grid.extend([[n,axis,tick,coord,slope,intercept,coord-(slope*tick+intercept)] for tick,coord in zip(ticks,coords)])
    for u,yr in enumerate(targets):
        for j,(estx,esty) in enumerate(zip(x0,yr)):
            sub=np.s_[round(esty)-7:round(esty)+8,round(estx)-7:round(estx)+8]
            y,x=np.mgrid[sub]
            weights=[h[sub],r[sub]-g[sub],b[sub]-g[sub]][u]
            fo=[]
            for thr in ([120,150,180,200] if u==0 else [30,50,90,120]):
                w=(weights-thr).clip(0)
                if not np.any(w):continue
                xc=np.average(x,weights=w)
                yc=np.average(y,weights=w)
                fo.append((xc,yc))
            if fo:markers[u,j]=np.median(fo,axis=0)
    nraw=(markers[2,:,0]-bx)/sx
    anchors=np.rint(nraw).astype(int)
    if np.max(abs(nraw-anchors))>.3:raise ValueError("三角形标记横值不贴近整数，需复核")
    x0=bx+sx*anchors
    return (a,d,h,anchors,targets,x0,(sx,bx,sy,by)),markers,nraw,grid

# 按列计算每条曲线在手工邻域内的像素中心。排除网格与端点后拟合线段，迭代剔除离群列。
def fit(prepared,page,width,pad,c):
    a,d,h,anchors,targ,x0,(sx,bx,sy,by)=prepared
    r,g,b=a.transpose(2,0,1)
    targets=np.array(targ)
    out=np.empty((3,len(anchors)-1,2))
    for k,ys in enumerate(targets):
        if k==0: bias=(h-20).clip(0)
        elif k==1: bias=(r-g-c*(b-g).clip(0)-4).clip(0)
        else: bias=(b-g-c*(r-g).clip(0)-4).clip(0)
        for i in range(len(anchors)-1):
            u,v=x0[i:i+2]; p,q=ys[i:i+2]
            cols=np.arange(int(u)+pad,int(v)-pad+1)
            cols=cols[np.min(np.abs(cols[:,None]-(bx+sx*np.arange(0,200,20))),axis=1)>3]
            rows=np.round(p+(q-p)*(cols-u)/(v-u)).astype(int)
            yy=rows[None,:]+np.arange(-width,width+1)[:,None]
            w=bias[yy,cols[None,:]]
            sel=(w.sum(axis=0)>15)
            if k==0:
                valid=np.min(abs(yy[width,:,None]-(by+sy*np.arange(0,350 if page==90 else 4000,50 if page==90 else 500))),axis=1)>4
                if np.sum(sel&valid)>8:sel&=valid
            if np.sum(sel)<5:out[k,i]=np.nan;continue
            centers=(yy[:,sel]*w[:,sel]).sum(axis=0)/w[:,sel].sum(axis=0)
            xs=cols[sel]
            pred=np.polyfit(xs,centers,1)
            for _ in range(3):
                res=abs(centers-np.polyval(pred,xs))
                sel=res<max(2*np.median(res),0.5)
                if np.sum(sel)<5:break
                pred=np.polyfit(xs[sel],centers[sel],1)
            out[k,i]=np.polyval(pred,[u,v])
    return out,(out-by)/sy

def thesis(reader,page):
    prepared,mk,nraw,ticks=prep(reader,page)
    _,_,_,counts,_,xs,(sx,bx,sy,by)=prepared
    fits=np.asarray([fit(prepared,page,*variant)[0] for variant in VARIANTS])
    rows,estimates=[],np.full((3,len(counts)),np.nan)
    for j,n in enumerate(counts):
        for k,label in enumerate(LABELS):
            sources=[]
            if j>0: sources.extend(fits[:,k,j-1,1])
            if j+1<len(counts): sources.extend(fits[:,k,j,0])
            line_px=np.array([v for v in sources if np.isfinite(v)])
            xmark,ymark=mk[k,j]
            flag="正常"
            if j==0: flag="首组标记相互遮挡"
            if page==90 and n in [30,110,130] and k==1: flag="红色圆点部分遮挡"
            if page==89 and j<2:
                rows.append([page,label,n,nraw[j],xs[j]]+[""]*10+["重叠严重，省略各线纵值"])
                continue
            if page==89 and n==70: flag="曲线接近，仅供粗估"
            val=(line_px-by)/sy
            yc=np.median(line_px)
            yval=(yc-by)/sy
            estimates[k,j]=yval
            rows.append([page,label,n,nraw[j],xs[j],yc,yval,len(val),val.min(),val.max(),
                xmark,ymark,(ymark-by)/sy,yval/n if page==90 else "",
                yval-4-(n+1) if page==90 else "",flag])
    write("fig6-4.csv" if page==90 else "fig6-3.csv",
       "PDF页 组别 推定横值 蓝色标记反推横值 拟合横像素 线段估计纵像素 线段估计纵值 参与的端点估计数 端点估计最小值 端点估计最大值 标记质心横像素 标记质心纵像素 标记质心纵值 纵值除以请求数 单次压力余差 读图备注",rows)
    print("读图横值",counts,"各线估读",np.round(estimates,2))
    return counts,estimates,ticks

def check_bounds(n,v):
    """纵值独立上下浮动4，横值上下浮动1。余差为左侧最低值减上界最高值。"""
    q,f,l=v
    rows=[]
    for j,m in enumerate(n):
        rows.append([m,*(v[:,j]-4-(m+1)),q[j]-4-2*(m+1),
               q[j]-f[j]-8-(m+1),q[j]-l[j]-8-(m+1),
               q[j]-q[j-1]-8-(m+1) if j else "",
               q[j]-q[j-1]-8-(m-n[j-1]+2) if j else ""])
    write("bounds.csv","请求数 QoSbased单次余差 FCFS单次余差 LCFS单次余差 QoSbased双次余差 共基线对FCFS余差 共基线对LCFS余差 QoSbased逐批累加余差 QoSbased固定前缀累加余差",rows)
    print("按±4纵值、±1横值，n≥50时单次上界仍超出的点数",np.sum(v[:,n>=50]-4>n[n>=50]+1))
    print("所有点的中心估读下最大纵横比",np.max(v/n))
    print("n约30，共基线余差",rows[list(n).index(30)][5:7])
    print("n约190，逐请求平均值",v[:,list(n).index(190)]/190)

def journal(reader):
    """按图上类别标签录入横轴，逐根柱由底部向上寻找与白底交界的上沿。"""
    n=[20,40,60,80,100,200]
    labels=("TTVBLB","GABLB","MEMBLB")
    rows=[]
    for page,fig,tiles,x0,top,xs in [
     (16,4,range(17,23),323,1200,[414,516,619]),
     (17,5,range(23,29),275,100,[365,466,569])]:
        obj={im.name.split(".")[0]:im for im in reader.pages[page-1].images}
        a=np.vstack([np.asarray(obj[f"Im{i}"].image.convert("RGB")) for i in tiles])
        black=a.max(axis=2)<50
        base=np.flatnonzero(black.sum(axis=1)>0.80*a.shape[1])
        y0=np.median(base)
        ymax=np.flatnonzero(black[:,x0])[0]+(len(base)-1)/2
        top_scale=top/(y0-ymax)
        for j,num in enumerate(n):
            for label,x in zip(labels,xs):
                x=x+388*j
                empty=(a[:int(y0),x-8:x+9,:].min(axis=2)>=100).all(axis=1)
                edge=np.flatnonzero(empty)[-1]+1
                # 粗黑描边宽约5像素，取内移2像素，并保留上沿直接换算值
                val=(y0-edge-2)*top_scale
                rows.append([fig,label,num,x,y0,ymax,top,edge,(y0-edge)*top_scale,val])
            if num==100: print("[3] 图",fig,"n=100 读数",np.round([r[-1] for r in rows[-3:]],2))
    write("paper3_fig4_5.csv","图号 组别 任务数 测量横像素 原点纵像素 顶点纵像素 顶点读数 柱顶边沿纵像素 边沿读数 描边中心近似读数",rows)
    return set(n)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    print("Python",sys.version.split()[0],"pypdf",pypdf.__version__,"Pillow",PIL.__version__,"numpy",np.__version__)
    pdf1=read(1)
    n4,v4,t4=thesis(pdf1,90)
    n3,v3,t3=thesis(pdf1,89)
    write("grid.csv","PDF页 轴 刻度 网格中心像素 每单位像素 截距像素 残差像素",t4+t3)
    check_bounds(n4,v4)
    sets=journal(read(3))
    print("与[3]任务数共有的横值，图6-3",sorted(sets.intersection(map(int,n3))),"图6-4",sorted(sets.intersection(map(int,n4))))

if __name__=="__main__":
    main()
