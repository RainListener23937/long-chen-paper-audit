"""只用原图的列号，不预设横轴上的毫秒。复算图 7(c) 与表 1 四个整列是否可能用同一横轴解释。"""
import sys,csv,re
from pathlib import Path
from decimal import Decimal as D
import numpy as np
from check_p4 import panels,table,labels,pdf
# 从 [4] 表 1 文字层再读出 20 个三位小数，按配置逐行核查。
fig=panels[2]
assert fig.shape==(596,757,3)
matches=re.findall(r'(?<![\d.])(\d+\.\d{3})\s*ms\b',pdf.pages[8].extract_text())[:20]
assert np.array_equal(np.array(matches,float).reshape(5,4).T,table)
R,G,B=fig.transpose(2,0,1)
v,u=np.indices(R.shape)
mask=~((u>560)&(v<130))
# 多色交叉处，用曲线所在的横向范围去除远处的混色。严格取色版本另要求对应通道大于245。
def strokes(th,strict):
    for i,(h,b) in enumerate(((R,np.maximum(G,B)),(B,np.maximum(R,G)),(G,np.maximum(R,B)),(np.minimum(G,B),R),(np.minimum(R,B),G))):
        in_region = (u<300) if i<=2 else (u>=300)
        yield mask & in_region & (h-b>th) & ((h>245) if strict else True)
def extreme(x,lo,hi,side):
    a,b=float(x.min()),float(x.max())
    for _ in range(60):
        mid=(a+b)/2
        heights=np.where((x-mid)*side>=0,hi,lo)
        if heights@(x-mid)>0:a=mid
        else:b=mid
    return (a+b)/2
def limits(m,pad):
    cols=np.flatnonzero(m.any(0));x=np.arange(cols.min(),cols.max()+1)
    top=np.argmax(m,axis=0)[x];bot=m.shape[0]-1-np.argmax(m[::-1],axis=0)[x]
    lo=np.maximum(0,550.2-bot-pad)
    hi=np.maximum(0,550.2-top+pad)
    missing=~m.any(0)[x]
    lo[missing]=0
    hi[missing]=537.4+pad
    return [x[0],x[-1],missing.sum(),extreme(x,lo,hi,-1),extreme(x,lo,hi,1)]
def relative(bds,idx):
    (x,X),(y,Y),(z,Z)=[bds[i][-2:] for i in idx]
    return (y-X)/(Z-X),(Y-x)/(z-x)
def dump(fn,head,rows):
    with open(fn+'.csv','w',encoding='utf-8-sig',newline='') as fh:
        w=csv.writer(fh);w.writerow(head.split())
        w.writerows([[round(float(x),10) if isinstance(x,(float,np.floating)) else x for x in r] for r in rows])
measured=[]
for n,y in zip((1024,4096,8192,16384),table):
    mid=list(map(lambda x:D(str(x)),y))
    a,b,c=mid[0],mid[1],mid[-1]
    measured.append([n,(b-a-D('.001'))/(c-a),(b-a+D('.001'))/(c-a)])
    print('rounded table',n,float(measured[-1][1]),float(measured[-1][2]))
dump('各列相对位置','bytes low high',measured)
bounds=[]; summary=[]
for strict in [False,True]:
    for th in (5,15,30,45,60):
        for eps in (0,5,10,20):
            q=[limits(m,eps) for m in strokes(th,strict)]
            for label,L in zip(labels,q):bounds.append([int(strict),th,eps,label,*L])
            ordered=all(x[-1]<y[-2] for x,y in zip(q,q[1:]))
            low,high=relative(q,(0,1,4))
            lowrev,highrev=relative(q,(0,3,4))
            lowrev,highrev=1-highrev,1-lowrev
            possible=[n for n,l,h in measured if not (h<low or l>high)]
            possible_rev=[n for n,l,h in measured if not (h<lowrev or l>highrev)]
            smallest_err=(low*(8.627-1.684)-(2.485-1.684))/2
            summary.append([int(strict),th,eps,int(ordered),low,high,lowrev,highrev,smallest_err,' '.join(map(str,possible)),' '.join(map(str,possible_rev))])
            if th==5:print('strict, cut, pad, ordered, range, reversed, gap, columns',summary[-1])
            if eps==5 and th==5:
                assert ordered and not possible and not possible_rev
                print('pixel limits',np.round(q,7))
            if ordered and eps<=5:assert not possible and not possible_rev
dump('图7c列重心界','strict colour_cut extra_px profile first_col last_col missing_cols lower_px upper_px',bounds)
dump('图7c相对位置','strict colour_cut extra_px order_preserved lower upper reverse_lower reverse_upper min_error_8192 possible_by_ratio reversed_possible_by_ratio',summary)


# 最宽松的一项证书。对每条线分别合并十种取色的极端区间，向外取整到0.01原图像素。
from decimal import ROUND_FLOOR, ROUND_CEILING
def outward(x,upper):
    return D(str(float(x))).quantize(D('.01'),rounding=ROUND_CEILING if upper else ROUND_FLOOR)
ranges=[]
for name in labels:
    group=[x for x in bounds if x[2]==20 and x[3]==name]
    assert len(group)==10
    ranges.append((outward(min(x[-2] for x in group),False),outward(max(x[-1] for x in group),True)))
assert all(a[1]<b[0] for a,b in zip(ranges,ranges[1:]))
def R(q,i):
    (x,X),(y,Y),(z,Z)=q[0],q[i],q[-1]
    return (y-X)/(Z-X),(Y-x)/(z-x)
def flip(q):
    return [(1-y,1-x) for x,y in q[::-1]]
pic=[R(ranges,i) for i in (1,2,3)]
rev=flip(pic)
def misses(q,p):
    return [k+2 for k,((x,y),(a,b)) in enumerate(zip(q,p)) if a>y or b<x]
print('Merged pixel intervals, outward to 0.01',ranges)
print('Relative positions, 2 3 4',pic)
print('Reversed',rev)
rows=[['7(c)',*sum(pic,()),'',''],['7(c)_reversed',*sum(rev,()),'','']]
for size,raw in zip((1024,4096,8192,16384),table):
    q=[(D(str(v))-D('.0005'),D(str(v))+D('.0005')) for v in raw]
    assert all(a[1]<b[0] for a,b in zip(q,q[1:]))
    positions=[R(q,i) for i in (1,2,3)]
    yes,no=misses(positions,pic),misses(positions,rev)
    assert (2 in yes or 4 in yes) and 2 in no
    if size==8192:assert 3 in yes
    print(size,*[tuple(map(float,v)) for v in positions],yes,no)
    rows.append([size,*sum(positions,()),' '.join(map(str,yes)),' '.join(map(str,no))])
dump('图7c换轴换列检验','panel_or_bytes R2_low R2_high R3_low R3_high R4_low R4_high disjoint_positive_axis disjoint_reversed_axis',rows)
dump('图7c放宽20像素','curve lower_column upper_column',[[lab,*row] for lab,row in zip(labels,ranges)])
