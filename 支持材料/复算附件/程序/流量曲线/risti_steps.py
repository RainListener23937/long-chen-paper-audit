"""[6] 图 5。整段分割，求所有最优解共有的整数移量与断点范围。
python3 -B risti_steps.py 论文目录或文献6PDF 输出目录
与 risti_ink.py 放在一起。使用其逐像素判据、图像读取和写表函数。
"""
from itertools import product
from pathlib import Path
import sys
import numpy as np
from risti_ink import image,separate,direct,masks,save,LEFT,RIGHT,HEIGHT

# 原文第 303 页分出的 8 至 22 时。每段 5 分钟，采用主报告横轴校准。
FIRST=int(81.7+818.9*96/288)+1
LAST=int(81.7+818.9*264/288)
DAY=slice(FIRST-LEFT,LAST-LEFT+1)
RANGE=range(FIRST-LEFT,LAST-LEFT+1)
H=5
INVALID=-100000

def prefix(hit):
    return np.column_stack([np.zeros(len(hit),np.int32),np.cumsum(hit,axis=1,dtype=np.int32)])

def full_optima(hit,shifts,h=H):
    # 对每段 [i,j) 允许自行选一个整数 k，全段用它。每一列得分为 0 或 1。
    # 令 C[k,j] 为前 j 列中 k 能完全覆盖的列数。
    # 则区间最优值为 max_k C[k,j]-C[k,i]。枚举分点作正反两次动态规划。
    used=hit.any(1)
    C=prefix(hit[used])
    ks=shifts[used]
    n=hit.shape[1]
    best=np.full((n+1,n+1),INVALID,dtype=np.int32)
    for row in C:
        np.maximum(best,row[None,:]-row[:,None],out=best)
    best[np.tril_indices(n+1)]=INVALID
    forward=np.full((h+1,n+1),INVALID,dtype=np.int32)
    reverse=forward.copy()
    forward[0,0]=reverse[0,n]=0
    for u in range(1,h+1):
        forward[u]=(best+forward[u-1,:,None]).max(0)
        reverse[u]=(best+reverse[u-1,None,:]).max(1)
        assert forward[u,n]==reverse[u,0]
    records=[]
    for parts in range(1,h+1):
        score=int(forward[parts,n])
        choices=[]
        for i in range(parts):
            # 枚举所有能在最优解里出现的第 i+1 段。
            starts,ends=np.where(forward[i,:,None]+best+reverse[parts-1-i,None,:]==score)
            ok=C[:,ends]-C[:,starts]==best[starts,ends]
            values=ks[np.any(ok,axis=1)].tolist()
            choices.append((int(starts.min())+FIRST,int(starts.max())+FIRST,
                            int(ends.min())+FIRST-1,int(ends.max())+FIRST-1,values))
        records.append((score,choices))
    return records

def fast_optima(words,h=H):
    # 改写同一问题，在 j 之前维护每个 k 上 F(i)-C[k,i] 的最大值。
    n=len(words)
    rowbytes=(2*HEIGHT+1+7)//8
    packed=np.frombuffer(b''.join(x.to_bytes(rowbytes,'little') for x in words),dtype=np.uint8)
    hits=np.unpackbits(packed.reshape(n,-1),axis=1,bitorder='little')
    flags=hits[:,hits.any(0)].T
    if not len(flags):
        return [0]*h
    C=prefix(flags)
    row=np.full(n+1,INVALID,dtype=np.int32)
    row[0]=0
    result=[]
    for j in range(h):
        best=np.maximum.accumulate(row[:-1]-C[:,:-1],axis=1)
        row[1:]=(best+C[:,1:]).max(0)
        row[0]=INVALID
        result.append(int(row[-1]))
    return result

def monotone(hit):
    # 每列可任意换档，但移量须全程不减。反转行序即为全程不增。
    score=np.zeros(len(hit),int)
    for col in hit.T:
        score=np.maximum.accumulate(score)+col
    return int(score.max())

def split_table(records):
    for i,(score,options) in enumerate(records,1):
        for part,(x0,x1,y0,y1,ks) in enumerate(options,1):
            yield [i,score,part,x0,x1,y0,y1,'/'.join(map(str,ks))]

def text4(choices):
    return ' '.join('/'.join(map(str,row[-1])) for row in choices)

def verify_four(choices,k,loss,score):
    # 从断点范围枚举所有组合，再检查哪些组合真正能达到最优。
    assert all(len(c[-1])==1 for c in choices)
    shifts=[v[-1][0] for v in choices]
    ranges=[range(v[2],v[3]+1) for v in choices[:-1]]
    valid=[]
    for cuts in product(*ranges):
        edges=(FIRST-1,*cuts,LAST)
        seg=[loss[s-k[0],l-FIRST+1:r-FIRST+1] for s,l,r in zip(shifts,edges,edges[1:])]
        misses=np.hstack(seg)
        if (misses==0).sum()==score:
            valid.append((cuts,misses))
    assert valid
    same=np.all(np.stack([a==0 for _,a in valid]),axis=0)
    return valid,same

def run(source,destination):
    out=Path(destination)
    out.mkdir(exist_ok=True,parents=True)
    a,b=separate(image(source))
    k,red,blue=direct(a,b,80,30,1)
    loss=(red+blue)[:,DAY]
    hit=loss==0
    optimum=full_optima(hit,k)
    rows=list(split_table(optimum))
    print('研究区间',FIRST,LAST,'宽',len(RANGE))
    print('依次允许一至五段时的最优列数',*[v[0] for v in optimum])
    print('完全不限换档但要求不减或不增',monotone(hit),monotone(hit[::-1]))
    save(out/'图5白昼分段.csv','段数 最多互盖列数 段序 起列最小 起列最大 末列最小 末列最大 所有可行竖移',rows)
    score,choices=optimum[3]
    valid,same=verify_four(choices,k,loss,score)
    red_n=(a[:,DAY]>=80).sum(0)
    blue_n=(b[:,DAY]>=80).sum(0)
    print('四段最优移量、分法数与所有分法共同覆盖的列数',text4(choices),len(valid),same.sum())
    print('共同覆盖中的红、蓝深色像素',red_n[same].sum(),blue_n[same].sum())
    print('全段深色像素',red_n.sum()+blue_n.sum(),'各最优分法漏数最小和最大',
          min(z.sum() for _,z in valid),max(z.sum() for _,z in valid))
    details=[]
    for i,x in enumerate(range(FIRST,LAST+1)):
        detail=[x,red_n[i],blue_n[i],int(same[i])]
        detail.extend(loss[c[-1][0]-k[0],i] for c in choices)
        detail.append('/'.join(map(str,k[hit[:,i]])))
        details.append(detail)
    save(out/'图5逐列漏数.csv','列号 红深色数 蓝深色数 四段最优均覆盖 第一段位移漏数 第二段位移漏数 第三段位移漏数 第四段位移漏数 完全覆盖的全部竖移',details)
    M,origin=masks(a,b,80,30,1)
    check=[]
    for fixed in ('红','蓝'):
        for dx in range(LEFT-FIRST,RIGHT-LAST+1):
            words=[M[i][i+dx] if fixed=='红' else M[i+dx][i] for i in RANGE]
            best=fast_optima(words)
            if dx==0:
                assert best==[x[0] for x in optimum]
                for i,w in enumerate(words):
                    assert w==sum(1<<(int(s)-origin) for s in k[hit[:,i]])
            check.append([fixed,dx,*best,sum(bool(w) for w in words)])
    save(out/'图5分段错位.csv','固定曲线 另一曲线水平移动 一段 二段 三段 四段 五段 逐列自由竖移',check)
    for delta in (1,2,3):
        print('错开至少',delta,'列时的最优列数',*[max(x[i] for x in check if abs(x[1])>=delta) for i in range(2,8)])
    checks=[]
    for q in (60,70,80,90):
        for l in (20,30,40,50):
            for r in (0,1):
                off,up,dn=direct(a,b,q,l,r)
                allow=(up+dn)[:,DAY]==0
                opt=full_optima(allow,off,4)
                checks.append([q,l,r,*[v[0] for v in opt],text4(opt[3][1]),allow.any(0).sum()])
    save(out/'图5分段门限.csv','深色下限 浅色下限 上下容差 一段 二段 三段 四段 四段逐段最优移量 逐列自由竖移',checks)

if __name__=='__main__':
    if len(sys.argv) not in (2,3):
        raise SystemExit('用法 python3 -B risti_steps.py 论文目录或文献6PDF 输出目录')
    run(sys.argv[1],sys.argv[2] if len(sys.argv)==3 else Path.cwd())
