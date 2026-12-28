"""图 5 白天蓝线。用法 python3 -B daymatch.py 项目目录 [normal5.py所在目录]。
需要 numpy、Pillow、pypdf。所有序号打印时从 1 起计。"""
from pathlib import Path
from hashlib import sha256
from math import ceil, floor
import io, sys
import numpy as np
from PIL import Image
from pypdf import PdfReader
root = Path(sys.argv[1])
if len(sys.argv)>2:
    sys.path.insert(0,sys.argv[2])
from normal5 import normal5
paper,=(root/'论文与专利').glob('文献6_*.pdf')
assert sha256(paper.read_bytes()).hexdigest()=='a9cabc3bb41f9d414fefb5f9772ce8f3196238718598642aeb2c744dcd8094c7'
page=PdfReader(paper).pages[10]
obj=page['/Resources']['/XObject']['/Im0'].get_object()
jpg=Image.open(io.BytesIO(obj.get_data()))
assert jpg.size==(921,717) and jpg.mode=='CMYK'
_,m,_,k=np.asarray(jpg,dtype=np.int32).transpose(2,0,1)
a=255-(m*k+127)//255
b=255-np.asarray(page.images[0].image.convert('RGB'),dtype=np.int32)[:,:,1]
d=np.minimum(a,b)
ink=np.maximum(a,b)
z=normal5(800000)
H=.75+.15*z
N=2792+np.flatnonzero(abs(z[2792:])<.2)[:72]
nH=.84+.05*z[N]
src=np.flatnonzero(1.215+.16*z>=1.10)[:12000]
T=np.array([float(f'{w:.5g}') for w in 1.215+.16*z[src]])
G=.75+(.15/.16)*(T-1.215)
# 以下是从图面选出的条件。每三元组依次给出下限、上限、保留项数，依次往后取。
A=((.74,.75,13),)
E=((.74,.75,17),(.73,.74,3))
B=((.72,.73,4),(.71,.73,8),(.72,.73,8),(.73,.74,6))
def select(values,first,plan):
    ix=[]
    for lo,hi,n in plan:
        p=first-1
        jj=p+np.flatnonzero((values[p:]>lo)&(values[p:]<hi))[:n]
        assert len(jj)==n
        first=jj[-1]+2
        ix.extend(jj)
    return np.array(ix)
def audit(t0,values,gap=0.):
    x=81+91*np.arange(t0,t0+len(values))/32
    y=14.2+1844*(1-values-gap)
    centers=[];arms=[];lines=[]
    def hit(u,v,l,r,h,k):
        return int(d[ceil(v+h):floor(v+k)+1,ceil(u+l):floor(u+r)+1].max())
    for i,(u,v) in enumerate(zip(x,y)):
        centers.append(hit(u,v,-1,1,-1,1))
        arms.extend(hit(u,v,l,r,h,k) for l,r in [(-7,-1),(1,7)] for h,k in [(-6,-2),(2,6)])
        if i+1==len(x):
            break
        score=255
        for j in range(floor(u),ceil(x[i+1])):
            s=(np.array([max(j,u),min(j+1,x[i+1])])-u)/(x[i+1]-u)
            lo,hi=sorted(v+s*(y[i+1]-v))
            for r in range(floor(lo),ceil(hi)):
                score=min(score,int(d[r:r+2,j:j+2].max()))
        lines.append(score)
    y0,y1=(410,578) if gap==0 else (218,380)
    I,J=np.mgrid[y0:y1,ceil(x[0])+6:floor(x[-1])-5]
    covered=np.zeros_like(I,dtype=bool)
    for i,(u,v) in enumerate(zip(x,y)):
        covered|=(abs(I-v)<=5.5)&(abs(J-u)<=5.5)
        if i+1==len(x):
            break
        p,q=np.maximum(u,J-2),np.minimum(x[i+1],J+2)
        r=v+(p-u)*(y[i+1]-v)/(x[i+1]-u)
        s=v+(q-u)*(y[i+1]-v)/(x[i+1]-u)
        covered|=(p<=q)&(np.minimum(r,s)-2<=I)&(np.maximum(r,s)+2>=I)
    hits=ink[I,J]>=50
    return (min(centers),min(arms),min(lines),int(hits.sum()),int((hits&~covered).sum()),
            int(ink[I,J][~covered].max()),int(np.sum(np.array(centers)<100)),int(np.sum(np.array(arms)<50)))
def center(t,h):
    x=81+91*t/32
    y=14.2+1844*(1-h)
    m=d[:,ceil(x-1):floor(x+1)+1].max(1)
    return (m[np.floor(y).astype(int)]>=100)|(m[np.ceil(y-1).astype(int)]>=100)|(m[np.floor(y+1).astype(int)]>=100)
def control(t0,plan,swaps):
    # 每个起点都必须是首带内的一项。未收足全部窗口的尾端剔除。
    total=0;regular=[];changed=[];prefix={q:0 for q in (4,8,12)}
    for s in [.05,.1,.15,.2,.25]:
        for sig in [s,-s]:
            h=.75+sig*z
            mat=None
            for lo,hi,n in plan:
                jj=np.flatnonzero((h>lo)&(h<hi))
                if mat is None:
                    mat=np.lib.stride_tricks.sliding_window_view(jj,n)
                else:
                    j=np.searchsorted(jj,mat[:,-1],side='right')
                    ok=(j+n<=len(jj))
                    mat=np.column_stack((mat[ok], jj[j[ok,None]+np.arange(n)]))
            total+=len(mat)
            direct=np.array([center(t0+i,h[ii]) for i,ii in enumerate(mat.T)]).T
            for q in prefix:
                prefix[q]+=int(direct[:,:q].all(1).sum())
            for j in mat[direct.all(1),0]:
                regular.append((sig,int(j+1)))
            if not swaps:
                continue
            # 一次相邻交换至多改动两项，其他行无需再尝试。
            near=(~direct).sum(1)<=2
            mat=mat[near];direct=direct[near]
            for k in range(mat.shape[1]-1):
                keep=direct[:,:k].all(1)&direct[:,k+2:].all(1)
                keep&=center(t0+k,h[mat[:,k+1]]) & center(t0+k+1,h[mat[:,k]])
                for j in mat[keep,0]:
                    changed.append((sig,int(j+1),t0+k))
    print(t0,'完整起点数',total,'原序中心前缀',prefix,'全过中心',regular,
          '相邻交换数',total*(sum(n for _,_,n in plan)-1) if swaps else 0,'交换后全过中心',changed)
    return regular,changed
def skipcontrol():
    """第 204 至 221 期。前 17 项去掉中间任意两项，共 105 种，保留首尾。"""
    from itertools import combinations
    starts=counter=0
    wins=[];checks=[]
    for sig in (.05,-.05,.10,-.10,.15,-.15,.20,-.20,.25,-.25):
        h=.75+sig*z
        first=np.flatnonzero((h>.74)&(h<.75))
        tail=np.flatnonzero((h>.73)&(h<.74))
        mat=np.lib.stride_tricks.sliding_window_view(first,17)
        j=np.searchsorted(tail,mat[:,-1],side='right')
        valid=j+3<=len(tail)
        mat=np.column_stack((mat[valid],tail[j[valid,None]+np.arange(3)]))
        starts+=len(mat)
        keep=np.ones(len(mat),bool)
        # 第 204、218 至 221 期在这些方案中不变。
        for i in [0,16,17,18,19]:
            keep&=center(204+i-2*(i>0),h[mat[:,i]])
        mat=mat[keep]
        scores=np.array([[center(204+i,h[mat[:,i+k]]) for i in range(15)]for k in range(3)])
        for p,q in combinations(range(1,16),2):
            counter+=1
            ok=scores[0,:p].all(0)&scores[1,p:q-1].all(0)&scores[2,q-1:].all(0)
            for ids in mat[ok]:
                idx=np.delete(ids,[p,q])
                k=(sig,int(ids[0]+1),int(ids[p]+1),int(ids[q]+1))
                wins.append(k)
                check=audit(204,h[idx])
                if check[1]>=50 and check[2]>=60 and check[4]==0:
                    checks.append(k)
    print('删两项对照',starts,'完整起点，候选',starts*105,'中心通过',len(wins), '全部通过',checks)
    assert counter==1050
    return wins,checks
if __name__=='__main__':
    print('各行读数依次为中心、四臂、连线最低色深，深色格数、漏格、漏盖最深、未过中心数、未过臂数')
    for t0,p,r,plan in [(204,2497,1932,A),(204,2497,1932,E),(234,3427,2645,B)]:
        ids=select(H,p,plan)
        j=select(G,r,plan)
        assert np.array_equal(src[j],ids)
        if plan==E:
            print('跳过的源序号与时延号',ids[[13,15]]+1,j[[13,15]]+1)
            ids=np.delete(ids,[13,15])
            j=np.delete(j,[13,15])
        if t0==234:
            print('原顺序蓝',audit(t0,H[ids]),'红',audit(t0,H[ids],.13))
            ids[[10,11]]=ids[[11,10]]
            j[[10,11]]=j[[11,10]]
        print('时段',t0,t0+len(ids)-1,'正态号',ids+1,'时延序号',j+1)
        for name,arr in [('未舍入',H[ids]),('从五位时延',G[j])]:
            result=audit(t0,arr)
            print(name,'蓝',result,'红',audit(t0,arr,.13))
            assert result[0]>=100 and result[1]>=50 and result[2]>=60 and result[4]==0
        print('换用五位数最大纵差',1844*np.max(abs(G[j]-H[ids])))
        for i,q in enumerate(ids):
            k=np.flatnonzero(N==q)
            if len(k):
                assert abs(3*nH[k[0]]-1.77-H[q])<1e-14
                print('夜间第',k[0]+1,'期，白天第',t0+i,'期，源号',q+1,'[4] 时延号',j[i]+1,T[j[i]])
    print('夜第50期乘.95',.95*nH[49])
    reg,_=control(204,A,False)
    for sig,start in reg:
        h=.75+sig*z
        print('13个中心全过的起点',sig,start,audit(204,h[select(h,start,A)]))
    skipcontrol()
    control(234,B,True)
