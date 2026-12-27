"""把图 6-4 的 D≥50 与标记底边放在同一个约束里。
python3 -B dual64.py 论文目录或文献1原件 输出目录
与 markers64.py 同目录。七列是从全图约束中选出的消元证明，程序只用 NumPy 线性方程。
"""
import sys
from pathlib import Path
import numpy as np

from markers64 import INTEGER, EXACT, N, read, axes, read_edges, legend, offsets, write

# 各行依次为颜色、线段左端在八档中的序号、列号、约束方向。
# -1 表示乘 -1 后为上界。横纵坐标都从 JPEG 左上角零基计数。
PROOF = [(1,2,617,-1),(1,2,644,-1),(1,3,760,1),(1,5,893,-1),
         (2,2,618,1),(2,3,739,-1),(2,3,758,-1)]


# 另检验远离首档的四对。6 列只要求各自的指定颜色，不加整数读数的邻域限制。
# 索引分别相对红 70、110、130、160 或蓝 30、50、70、110。
CLEAN = {
    50: [(1,0,671,-1),(1,0,760,1),(1,2,893,-1),(2,1,618,1),(2,2,739,-1),(2,2,758,-1)],
    45: [(1,0,671,-1),(1,0,746,1),(1,1,813,1),(1,2,888,-1),(2,1,618,1),(2,2,758,-1)]}

def six_columns(cal,rgb,D,z,threshold):
    n = N[[3,4,5,6,1,2,3,4]]
    x = cal[0]+cal[1]*n
    I = np.eye(8)
    A,b,rows = [],[],[]
    for k,i,u,sign in CLEAN[threshold]:
        q = i+(k-1)*4
        t = (u-x[q])/(x[q+1]-x[q])
        assert 0<t<1
        rr = np.arange(627,986)
        hue = rgb[rr,u,0]-rgb[rr,u,2]
        valid = rr[(D[rr,u]>=threshold)&((hue>0) if k==1 else (hue<0))]
        r, = valid
        A.append(sign*((1-t)*I[q]+t*I[q+1]))
        b.append(sign*r+.5)
        rows.append([threshold,'红' if k==1 else '蓝',n[q],n[q+1],u,round(t,10),r,
                     D[r,u],rgb[r,u,0]-rgb[r,u,2],'≥' if sign==-1 else '≤',r+sign*.5])
    # 前六行是非负乘数的上界，末二行是精确等差必需的等式。
    A = np.vstack([A,np.diff(I[:4]+2*I[4:],2,axis=0)])
    b = np.r_[b,0,0]
    goal = I[4]-I[5]
    w = np.linalg.solve(A.T,goal)
    assert min(w[:6])>0 and max(abs(w@A-goal))<1e-12
    for line,a in zip(rows,w[:6]):
        line.append(round(a,10))
    val = w@b
    diff = z[4,1]-z[4,2]
    return np.array([val,diff,(diff-val)/2]),rows,w

def compare_six(cals,rgb,D,z,out):
    record = []
    for level in [45,50]:
        vals,rows,w = six_columns(cals[0],rgb,D,z,level)
        record.extend(rows)
        print('另查六列。门限',level,'权重，末两项乘在等式上',w.round(10))
        print('两蓝点行差上界、底边实际差、必需容差',vals.round(8))
        test = np.array([six_columns(c,rgb,D,z,level)[0][2] for c in cals[1:]])
        print('分别删一道网格后的下界范围',round(test.min(),7),round(test.max(),7))
    write(out,'图6-4六列消元.csv',['最低D','线','左请求数','右请求数','列','插值比例',
          '唯一通过行','D','R减B','行号约束','界','转写为上界后的乘数'],record)

def certificate(cal,D,z,threshold=50.,radius=2.):
    x = cal[0]+cal[1]*N
    scale = cal[3]
    I = np.eye(10)
    A,b,rows = [],[],[]
    for k,j,u,sign in PROOF:
        t = (u-x[j])/(x[j+1]-x[j])
        assert 0<t<1
        # 即便每个折点从整数读数上下各移动 radius 分，段内每列仍在这个区间。
        p = cal[2]-scale*((1-t)*INTEGER[k,j]+t*INTEGER[k,j+1])
        rr = np.arange(int(np.ceil(p-scale*radius-.5)),int(np.floor(p+scale*radius+.5))+1)
        valid = rr[D[rr,u]>=threshold]
        if not len(valid):
            return np.full(3,np.nan),[],np.empty(0)
        r = valid.min() if sign==-1 else valid.max()
        q = j-2 if k==1 else j+5
        a = sign*((1-t)*I[q]+t*I[q+1])
        A.append(a)
        b.append(float(sign*r+.5))
        rows.append(['红' if k==1 else '蓝',N[j],N[j+1],u,round(t,9),
                     ','.join(map(str,rr)),','.join(format(f,'.3f') for f in D[rr,u]),
                     ','.join(map(str,valid)), '≥' if sign==-1 else '≤',float(r+sign*.5)])
    # 未知数是红 50/70/110/130/160 和蓝 7/30/50/70/110 的十个真实行号。
    # 等差要求前五个加权和的三个二阶差分为零。
    A = np.vstack([A,np.diff(I[:5]+2*I[5:],n=2,axis=0)])
    b = np.r_[b,0,0,0]
    goal = I[5]-I[7]
    w = np.linalg.solve(A.T,goal)
    assert np.all(w[:7]>0) and np.max(abs(w@A-goal))<1e-12
    for r,a in zip(rows,w[:7]):
        r.append(round(a,10))
    limit = w@b
    delta = z[4,0]-z[4,2]
    return np.array([limit,delta,(delta-limit)/2]),rows,w

def cover(tab,cal,D):
    x = cal[0]+cal[1]*N
    xx = np.arange(int(np.ceil(x[0])),int(np.ceil(x[-1])))
    score = np.array([np.interp(xx,x,a) for a in tab[1:]])
    r = np.rint(cal[2]-cal[3]*score).astype(int)
    return D[r,xx].min(1)

def run(src,out):
    out.mkdir(parents=True,exist_ok=True)
    _,rgb,Y,D = read(src)
    cals = axes(rgb)
    z = read_edges(Y)[0]
    compare_six(cals,rgb,D,z,out)
    t,rows,w = certificate(cals[0],D,z)
    write(out,'图6-4七列消元.csv',['线','左请求数','右请求数','列','线性插值比例','候选行',
          '对应亮度差','通过行','行号约束','界','转写为上界后的乘数'],rows)
    print('消元权重，最后三个乘在二阶差分上',w.round(10))
    print('精确等差时两蓝点行差上界、底边实际差、必需容差',t.round(9))
    assert np.allclose(np.diff(EXACT[1,2:]+2*EXACT[2,:6]),93.96)
    assert np.max(abs(EXACT-INTEGER))<.5
    Dlo = cover(EXACT,cals[0],D)
    assert min(Dlo)>=50
    upper = offsets(z,legend(Y),EXACT,cals[0])[:,1].max()
    print('旧有小数例两条线各自 488 列的最低 D',Dlo,'容差',round(upper,9))
    print('阈值及折点半径变动后，固定七列证明的界可能减弱')
    for bright in [40,45,47,48,49,50]:
        print(bright,[round(float(certificate(cals[0],D,z,bright,r)[0][-1]),7)
                      for r in [.5,1,2,3,4,5]])
    other = np.array([certificate(c,D,z)[0][-1] for c in cals[1:]])
    print('分别删一道网格后的下界范围',round(other.min(),7),round(other.max(),7))
    print('按通用门限只检验形状是否相容。首档的蓝三角与红圆重叠，底边可能受影响。')

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
