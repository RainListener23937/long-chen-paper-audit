"""独立核验每次四档的搜索。对 30,720 种重排逐表复核 C++ 位标志，
使用全体四点在正规方程中的充分统计量。也支持输入其他任意子集。
"""
import numpy as np
from learn import GROUPS

def check(H,d,first,last):
    M=len(H); flags=np.zeros((M,2),np.int64)
    # 归一均方分母同时整除这个公分母。
    den=43200*60**2
    best=np.full((M,2),den,np.int64)
    count=np.zeros_like(best)
    passed=np.zeros_like(best)
    def examine(k,ix,cost,success):
        flags[ix,k] |= success.astype('int64')
        better=cost<best[ix,k];changed=ix[better]
        count[changed,k]=0;passed[changed,k]=0
        best[changed,k]=cost[better]
        tie=cost==best[ix,k]
        same=ix[tie];count[same,k]+=1
        passed[same,k]+=success[tie]
    for a,b in [(1,0),(2,0),(2,1)]:
        for t in [0,d,-d]:
            n=4-int(bool(t))
            i=first+np.arange(n)*d
            j=last+np.arange(n)*d
            for f,g in [(w,r*sg)for w in range(1,5)for r in range(1,5) if w*r==max(w,r)for sg in [-1,1]]:
                w=f+abs(g)
                # 低编号曲线取系数 f。
                z=g*H[:,a,i+max(0,-t)]+f*H[:,b,i+max(0,t)]
                s=i.sum();q=i@i;h=n*q-s*s
                a0=z.sum(1)*q-s*(z@i);b0=n*(z@i)-s*z.sum(1)
                r=(h*z-a0[:,None]-b0[:,None]*i)
                e=(r*r).sum(1)
                good=np.flatnonzero(27*e<=h*h*n*w*w)
                if not len(good): continue
                target=g*H[good,a][:,j+max(0,-t)]+f*H[good,b][:,j+max(0,t)]
                num=n*w*w
                sel=162*e[good]<=h*h*num
                if sel.any():
                    ids=good[sel];cost=den*e[ids]//(h*h*num)
                    assert (cost*(h*h*num)==den*e[ids]).all()
                    dr=h*target[sel]-a0[ids,None]-b0[ids,None]*j
                    examine(1,ids,cost,36*abs(dr).max(1)<=19*h*w)
                for bd in [0,1]:
                    b1=b0[good]//h+bd
                    base=(z[good].sum(1)-b1*s)//n
                    for ad in [0,1]:
                        aa=base+ad
                        err=z[good]-aa[:,None]-b1[:,None]*i
                        e1=(err*err).sum(1)
                        sel=27*e1<=num
                        if sel.any():
                            idx=good[sel]
                            cost=den*e1[sel]//num
                            assert (cost*num==den*e1[sel]).all()
                            dr=target[sel]-aa[sel,None]-b1[sel,None]*j
                            examine(0,idx,cost,3*abs(dr).max(1)<=w)
    flags+=2*(passed>0)+4*((passed>0)&(count==1))
    return flags

def compare(H,reference):
    found=np.zeros_like(reference)
    for num,(u,v,d) in enumerate(GROUPS):
        found+=check(H,d,u,v)<<(num*3)
    if not np.array_equal(found,reference):
        fail=np.flatnonzero(np.any(found!=reference,1))
        i=fail[0];print('不一致',len(fail),H[i],found[i],reference[i])
        raise ValueError('四组检验不一致')
    print('四组的整数和实值检验均一致，表数',len(H))

