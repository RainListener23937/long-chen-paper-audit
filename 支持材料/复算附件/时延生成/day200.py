"""只用图5筛选第199至203期，最后核对表1。与 daymatch.py 同目录，入口参数相同。"""
from bisect import bisect_left
from itertools import permutations, product
from collections import Counter
import re
from daymatch import H,d,paper,audit,ceil,floor,np,PdfReader,select,A,src,G,T

def suffixes(end=2496):
    # 以五项中最早的一个为 j。在 j..2496 的数值排序中，被保留的五项恰为含 j 的连续五项。
    # 五项之间若还有别的数，那个数也会被同一对上下限保留。反过来可取紧包五项的区间。
    active=[]
    for j in range(end-1,-1,-1):
        if not (.69<H[j]<.79):
            continue
        p=bisect_left(active,(H[j],j))
        active.insert(p,(H[j],j))
        for first in range(max(0,p-4),min(p+1,len(active)-4)):
            yield tuple(sorted(q for _,q in active[first:first+5]))

def center(t,h,limit):
    x=81+91*t/32
    y=14.2+1844*(1-h)
    m=d[:,ceil(x-1):floor(x+1)+1].max(1)
    return ((m[np.floor(y).astype(int)]>=limit) | (m[np.ceil(y-1).astype(int)]>=limit) |
            (m[np.floor(y+1).astype(int)]>=limit))

def arms(t,h,limit):
    u=81+91*t/32
    w=14.2+1844*(1-h)
    return all(d[ceil(w+l):floor(w+r)+1,ceil(u+a):floor(u+b)+1].max()>=limit
               for a,b in ((-7,-1),(1,7)) for l,r in ((-6,-2),(2,6)))

def ok(s,core=100,limb=50):
    return s[0]>=core and s[1]>=limb and s[2]>=60 and s[4]==0

def solve(core=100,limb=50,flexible=False):
    print("检查中心、叉臂门限",core,limb)
    assert len(np.unique(H[:2496]))==2496
    known=select(H,2497,A)[:3]
    if flexible:
        # 第 2497 项以前最后一个会被下一时段的开区间 (.74,.75) 收下的项。
        prev=int(np.flatnonzero((H[:2496]>.74)&(H[:2496]<.75))[-1]+1)
        assert prev==2435
        print('放开上一段末端，允许从第',prev,'项到第 2496 项')
        ix=np.array(sorted({seq for end in range(prev,2497) for seq in suffixes(end)}),np.int32)
        assert len(ix)==5118
    else:
        ix=np.array(list(suffixes()),np.int32)
    P=np.array(list(permutations(range(5))),np.int32)
    m=ix[:,P].reshape(-1,5)
    print('不同五元组',len(ix),'全部排列',len(m))
    use=np.ones(len(m),bool)
    for j in range(5):
        use &= center(199+j,H[m[:,j]],core)
    print('五个蓝中心通过',use.sum())
    blues=[]; joint=[]
    for ids in m[use]:
        vals=H[np.r_[ids,known]]
        sb=audit(199,vals)
        if not ok(sb,core,limb):
            continue
        blues.append(ids)
        # 五期分别枚举 0.01 至 0.30 的所有百分位间距，不从表格读取该选哪一档。
        choices=[]
        for i,h in enumerate(vals[:5]):
            choices.append([q for q in range(1,31) if h+.01*q<=1 and
                            center(199+i,h+.01*q,core) and arms(199+i,h+.01*q,limb)])
        for steps in product(*choices):
            # audit 参数 .13 用于指定红线的反查区域，前五期在传入数值上先补差。
            offset=np.array([*steps,13,13,13])*.01
            sr=audit(199,vals+(offset-.13),.13)
            if ok(sr,core,limb):
                print('两色均过',ids+1,steps,'蓝',sb[:6],'红',sr[:6])
                joint.append((ids,steps))
    print('仅蓝线筛后剩下',len(blues),'种，第200期源项次数',Counter(int(t[1]+1)for t in blues))
    print('蓝红合计通过',len(joint))
    return joint

if __name__=='__main__':
    joint=solve()
    assert len(joint)==1
    ids,steps=joint[0]
    b=H[ids[1]]
    r=b+.01*steps[1]
    print('第200期蓝与红',b,r,'0.95倍',.95*b,.95*r)
    # 固定同一组位置，改读 [4] 五位时延再算一遍。
    ix=np.r_[ids,select(H,2497,A)[:3]]
    j=np.searchsorted(src,ix)
    assert np.array_equal(src[j],ix)
    off=np.array([*steps,13,13,13])*.01
    sb=audit(199,G[j])
    sr=audit(199,G[j]+(off-.13),.13)
    assert ok(sb) and ok(sr)
    print('[4] 时延序号',j+1,'时延',T[j],'蓝',sb,'红',sr)
    gb=G[j[1]]
    gr=gb+off[1]
    print('通过五位时延计算第200期两色的0.95倍',.95*gb,.95*gr)
    for core,limb in ((80,40),(110,55)):
        extra=solve(core,limb)
        assert {(int(seq[1]+1),off[1]) for seq,off in extra}=={(2272,11)}
    extra=solve(flexible=True)
    assert len(extra)==1 and np.array_equal(extra[0][0],ids) and extra[0][1]==steps
    found=re.findall(r'\b200\s+0\.\d{4}\s+0\.(65|78)\s+(?:un)?detected\s+0\.(\d{4})\s+detected\b',PdfReader(paper).pages[11].extract_text())
    print('最后才读第305页第200期两类门限',found)
    assert len(found)==6
    assert all(int(q)==round(9500*(b if c=='65' else r))for c,q in found)
    assert all(int(q)==round(9500*(gb if c=='65' else gr))for c,q in found)
