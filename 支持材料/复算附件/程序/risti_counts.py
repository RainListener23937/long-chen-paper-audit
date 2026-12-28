"""Read-only checks of published Table 1 and Figure 5 in local document 6.
Run: python risti_counts.py [document PDF or directory]. Writes here only.
No external data. Decimal arithmetic for the printed table and its rounding bounds.
"""
import csv
from decimal import Decimal as D
from collections import namedtuple
from itertools import permutations
from pathlib import Path
import re
import sys

import numpy as np
from pypdf import PdfReader

here = Path.cwd()
root = Path(sys.argv[1]) if len(sys.argv)>1 else Path('核心论文包')
doc = PdfReader(root if root.is_file() else next(root.glob('文献6*.pdf')))
text = doc.pages[11].extract_text()
columns = re.compile(r'(?m)^\s*(50|100|200)\s+(0\.\d{4})\s+(0\.\d{2})\s+(undetected|detected)\s+(0\.\d{4})\s+(undetected|detected)[ \t]*$')
Record = namedtuple('Record','idx channel group slot h old old_print new new_print')
data = [Record(k+1,('DISCOVER','DECLINE')[k//9],k%9//3+1,int(slot),D(h),D(q0),int(d0=='detected'),D(q1),int(d1=='detected'))
        for k,(slot,h,q0,d0,q1,d1) in enumerate(columns.findall(text))]
assert len(data)==18 and [r.slot for r in data]==[50,100,200]*6
channels=['DISCOVER','DECLINE']
slots=[50,100,200]
h_err = D('.00005')
old_err = D('.005')
new_err = D('.00005')
def csvout(name,header,rows):
    with (here/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)
def are_consistent(h,r,roundmode):
    # For each reported decision, derive the half-line of possible observations.
    # Unknown H in [lo,hi]. For detections need h<upper(q), else h>=lower(q).
    if roundmode=='exact':
        lo=hi=h
        odl=odh=r.old
        ndl=ndh=r.new
    elif roundmode=='nearest':
        lo,hi=h-h_err,h+h_err
        odl,odh=r.old-old_err,r.old+old_err
        ndl,ndh=r.new-new_err,r.new+new_err
    elif roundmode=='trunc':
        lo,hi=h,h+2*h_err
        odl,odh=r.old,r.old+2*old_err
        ndl,ndh=r.new,r.new+2*new_err
    else:
        raise ValueError(roundmode)
    if not r.old_print:
        lo=max(lo,odl)
    if not r.new_print:
        lo=max(lo,ndl)
    return lo<=hi and (not r.old_print or lo<odh) and (not r.new_print or lo<ndh)

def best_pairing(mode,keep_channel):
    # Maximum number of positions consistent with both decision columns under any H-column permutation.
    adj=[[j for j,dest in enumerate(data) if (not keep_channel or src.channel==dest.channel)
          and are_consistent(src.h,dest,mode)] for src in data]
    owner={}
    def augment(i,seen):
        for j in adj[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or augment(owner[j],seen):
                owner[j]=i
                return True
        return False
    count=sum(augment(i,set()) for i in range(len(data)))
    assert len(owner)==len(set(owner.values()))==count
    return count,[i+1 for i,a in enumerate(adj) if not a]

def table_checks():
    rows=[]
    for r in data:
        o,n=int(r.h<r.old),int(r.h<r.new)
        rows.append([*r,o,n,r.new-r.old,r.new-r.old-old_err-new_err,
                      abs(r.h-r.old)-old_err-h_err,r.new-r.h-new_err-h_err,
                      *[int(are_consistent(r.h,r,m)) for m in ('exact','nearest','trunc')],
                      r.new if not r.old_print else r.old])
    csvout('printed','row channel group slot H threshold_old decision_old threshold_new decision_new recalculated_old recalculated_new widening widening_min_rounded old_margin_min_rounded new_margin_min_rounded matches_exact matches_nearest matches_truncated upper_H_if_both_decisions_true',rows)
    assert min(row[12] for row in rows)>0 and min(row[13] for row in rows)>0 and min(row[14] for row in rows)>0
    mismatched=[r.idx for r in data if r.old_print!=(r.h<r.old)]
    assert mismatched==[10,12,13,15]
    print('Rows with traditional disagreement:',mismatched)
    for m in ('exact','nearest','trunc'):
        print(m,'mismatched in place',[r.idx for r in data if not are_consistent(r.h,r,m)])
        for keep in (True,False):
            count,noplace=best_pairing(m,keep)
            print(f'  H permutations preserve_channel={keep}: at most {count} fully consistent rows, H values with no possible row:',noplace)
            assert count==(14 if keep else 15)
    print('Recalculated number of traditional detections with fixed inputs:',sum(r.h<r.old for r in data))
    print('Smallest new minus old threshold, accounting for both rounding errors:',min(r.new-r.old-old_err-new_err for r in data))
    print('Largest H-upper-edge from any row labelled positive under the old method:',max(r.old+old_err for r in data if r.old_print))
    print('Largest H-upper-edge from any row labelled negative under the old method:',max(r.new+new_err for r in data if not r.old_print))
    summary=[]
    q={}
    for c in channels:
        group=[r for r in data if r.channel==c]
        assert len({r.old for r in group})==1
        for t in slots:
            block=[r for r in group if r.slot==t]
            assert len(block)==3 and len({r.new for r in block})==1
            q[c,t]=block[0].new
            o=block[0].old
            n=block[0].new
            summary.append([c,t,o,n,n-o,n-o-old_err-new_err,
                            sum(r.old_print for r in block),sum(r.h<o for r in block),
                            sum(r.h<n for r in block),sum(o<=r.h<n for r in block),
                            min(r.h for r in block),max(r.h for r in block)])
    csvout('slots','channel slot old new widening widening_min_rounded printed_old recalculated_old recalculated_new additional_positive_rows min_H max_H',summary)
    print('Slot groups:', *[tuple(map(str,row)) for row in summary],sep='\n')
    orders=[]
    for schedule in list(permutations(slots))+[(50,)*3,(100,)*3,(200,)*3]:
        decoded=dict(zip(slots,schedule))
        counts=[]
        for c in channels:
            g=[r for r in data if r.channel==c]
            gaps=[q[c,decoded[r.slot]]-r.h for r in g]
            assert min(map(abs,gaps))>h_err+new_err
            counts.append(sum(v>0 for v in gaps))
        orders.append([*schedule,*counts,sum(counts)])
    csvout('schedules','slot_given_to_50 slot_given_to_100 slot_given_to_200 DISCOVER DECLINE numerator_positive_only',orders)
    print('Threshold schedules:', orders)
    assert [r[:3] for r in orders if r[-1]==18]==[[50,100,200],[50,50,50]]
    # Net change in number correct, as a function of newly false-positive rows.
    print('Net change in number correct, given k additional false positives: 8-k. No negative cases are tabulated.')
    print('All six threshold pairs satisfy new>old under nearest rounding or decimal truncation.')
    assert all(r.new>r.old+2*old_err for r in data)
    swap={1:12,12:1}
    assert [r.idx for r in data if not are_consistent(data[swap.get(r.idx,r.idx)-1].h,r,'exact')]==[10,13,15]

def fig_checks():
    im=doc.pages[10].images[0].image.convert('RGB')
    assert im.size==(921,717)
    R,G,B=np.asarray(im,dtype=float).transpose((2,0,1))
    Y,X=np.indices(G.shape)
    x=81.7+818.9*np.arange(1,289)/288
    def value(y):
        return 1-(y-14.5)*.35/645
    rows=[]
    main=[]
    for g,d,e in [(230,25,8),(215,25,8),(230,30,10),(205,30,10),(180,30,10),(180,35,12)]:
        for c,band,other,baseline in [(channels[0],B,R,.65),(channels[1],R,B,.78)]:
            mask=(X>=80)&(X<=904)&(Y>=90)&(Y<=659)&(G<=g)&(band-G>=d)&(band-other>=e)
            yy,xx=np.where(mask)
            cols=np.unique(xx)
            max_dist=max(np.min(np.abs(cols-xi)) for xi in x)
            assert max_dist<1
            bottom=int(yy.max())
            hmin=value(bottom+8)
            q0=.95*hmin
            q9=q0*(1-.35**8)
            rows.append([c,g,d,e,round(float(max_dist),5),bottom,round(value(bottom),8),round(hmin,8),
                         round(q0,8),round(q9,8),baseline+.005,round(q9-baseline-.005,8)])
            assert q9>baseline+.005
            if (g,d,e)==(230,25,8):
                for i,xi in enumerate(x,1):
                    highest_y=max(yy[np.abs(xx-xi)<=1])
                    main.append([c,i,round(xi,5),highest_y,round(value(highest_y+8),8)])
    csvout('figure_floor','channel max_G min_over_G min_over_other max_distance_to_colored_column_px bottom_y H_at_bottom H_floor_extra_8px min_q_if_forecast_or_in_range_init min_q_from_slot9_if_P1_nonnegative old_threshold_upper_nearest remaining_gap_from_slot9',rows)
    csvout('slot_floor','channel slot center_x bottom_y_within_one_px lower_H_with_8px_margin',main)
    print('Figure 5 lower limits under explicit color and coordinate assumptions:',rows[:2])
    assert len(main)==576
if __name__=='__main__':
    table_checks()
    fig_checks()
