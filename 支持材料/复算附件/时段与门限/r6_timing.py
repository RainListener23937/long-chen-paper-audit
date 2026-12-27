"""[6] 图5和表1。第200期的时序判别及假定图上已是预测值时的逆推。
需 r6_threshold.py、r6_segments.py。运行 python3 -B r6_timing.py 论文目录或PDF 输出目录。
"""
import numpy as np
import r6_threshold as t
import r6_segments as s

def limits(images):
    # 只取叉号左上、右下各一点，横向 1..7 列，竖向至少 2 行。
    bounds=[]
    for first,last,side in [(191,198,-1),(199,199,-1),(200,200,-1),
                             (191,197,1),(198,198,1),(199,199,1),(200,200,1)]:
        lo=int(np.ceil(t.xat(first)+(-7 if side<0 else 1)))
        hi=int(np.floor(t.xat(last)+(-1 if side<0 else 7)))
        extremes=[]
        for d in images.values():
            rows=[u for u in t.rows(d,lo,hi,50) if u<=370]
            extremes.append(min(rows) if side<0 else max(rows))
        y=(min(extremes) if side<0 else max(extremes))-2*side
        bounds.append([first,last,'左上' if side<0 else '右下',lo,hi,*extremes,y])
    return bounds

def f(y,top):
    return .95*(1-(y-top)*.35/645)

def center(images,table):
    rows=[]
    for dx,dy,cut in [(1,4,100),(2,5,160)]:
        for first,last in [(191,199),(200,200)]:
            a,b=int(np.ceil(t.xat(first)-dx)),int(np.floor(t.xat(last)+dx))
            y=min(min(t.rows(d,a,b,cut)) for d in images.values())
            peaks=[int(d[93:y,a:b+1].max()) for d in images.values()]
            for d in images.values():
                for i in range(first,last+1):
                    x=t.xat(i)
                    yy=t.rows(d,x-dx,x+dx,cut)
                    assert t.intersect(t.bands(d,i)[0],t.merge((h-dy,h+dy)for h in yy))
            rows.append([dx,dy,cut,first,last,a,b,y-1,*peaks,y-dy])
        prior=(1-.35**9)*f(rows[-2][-1],15)+.35**9*.95
        inclusive=.35*prior+.65*f(rows[-1][-1],15)
        _,h,q=table[0,200][1]
        assert prior<h-t.ROUND and inclusive<q-t.ROUND
        print('中央色深检验，上界分别为',prior,inclusive)
    return rows

def inclusive(images,table):
    vals=limits(images)
    a,b,c,x,y,z,v=[a[-1] for a in vals]
    print('左上、右下给出的保守界',vals)
    r=.35
    low=(1-r)*(f(z,14)+r*f(y,14))+(r*r-r**9)*f(x,14)
    high=(1-r)*f(b,15)+(r-r**9)*f(a,15)+.95*r**9
    incl_low=(1-r)*f(v,14)+r*low
    incl_high=(1-r)*f(c,15)+r*high
    _,h,q=table[0,200][1]
    assert high<h-t.ROUND and incl_low>h+t.ROUND and incl_high<q-t.ROUND
    err=.95*t.ROUND/(1-r)
    assert high+err<h-t.ROUND and incl_low-err>h+t.ROUND and incl_high+err<q-t.ROUND
    print('式（5）截至199、截至200、直接用200',low,high,incl_low,incl_high,f(v,14),f(c,15))
    # 已用100期更新时，101..199的任意后缀均值上界。只借用旧检验最后一列。
    U=max(a[-1] for d in images.values() for a in t.suffix(d) if a[1]<=99)
    assert U>table[0,100][0][2]+t.ROUND
    need=(q-t.ROUND-U)/(f(c,15)-U)
    print('第101至199期后缀界及将第200期纳入后的所需系数下界',U,need)
    print('若另接受0.95乘当期也舍入至表值，则所需系数下界',(q-t.ROUND-U)/(q+t.ROUND-U))
    return vals

def p_boxes(ink,table,cfg):
    # 统一换算成纵轴像素。表列门限按末位舍入放宽，两端刻度差 644 至 646。
    z=t.windows(ink,**cfg)
    pred={i:s.diffs(*z[i]) for i in s.DAY}
    d=table[0,200][0][2]-table[1,200][0][2]
    pred[200]=t.intersect(pred[200],[((d-.0001)*644/.35/.95,(d+.0001)*646/.35/.95)])
    raw={i:((20*pred[i+1][0][0]-7*pred[i][-1][1])/13,
            (20*pred[i+1][-1][1]-7*pred[i][0][0])/13)
         for i in range(97,264)}
    return pred,raw

def five(ink,table,cfg):
    pred,raw=p_boxes(ink,table,cfg)
    # 假设196..198的原始间距全不大于B，则第199期预测至多 B+r^3*(S196-B)。
    r=.35
    B=raw[262][1]
    cond=(B+r**3*(pred[196][-1][1]-B)<pred[199][0][0] and
          max(raw[i][1] for i in (196,197,198))<raw[199][0] and
          raw[199][1]<raw[202][0] and raw[202][1]<raw[117][0])
    return bool(cond),pred,raw

def inverse(images,table):
    data=[]
    for mode,d in images.items():
        ok,pred,raw=five(d,table,{})
        assert ok
        for i in (262,196,197,198,199,202,117):
            data.append([mode,i,t.encoded(pred[i]),t.encoded(pred[i+1]),*raw[i]])
        print(mode,'5档界',[(i,tuple(np.round(raw[i],4)))for i in (262,196,197,198,199,202,117)])
        a,b=pred[199][0]
        c,e=pred[262][0][0],pred[263][-1][1]
        x0,x1=a*.35/646,b*.35/644
        u,v=(table[0,200][0][2]-table[1,200][0][2]+np.array([-.0001,.0001]))/.95
        print(mode,'H199、H262', (u-.35*x1)/.65,(v-.35*x0)/.65,
              '上界',raw[262][1]*.35/644)
        print(mode,'若原始差在四个整百分位，199要求alpha至多或至少、262要求至少',
              (v-x0)/(.12-x0),(u-x1)/(.11-x1),(c-e)/(c-.10*644/.35))
        cfg=[('去中央',dict(core=0)),('叉臂40',dict(cut=40)),('竖向1',dict(arms=(1,6))),
             ('旧坐标平移同宽',dict(axis=(81.7,818.9)))]
        cfg+=[('刻度'+str(i),dict(axis=ax)) for i,ax in enumerate(t.ticks(d)[0])]
        print(mode,'同一组五档证明是否仍通过',[(m,five(d,table,c)[0])for m,c in cfg])
        _,parts=s.shortest(s.day_gaps(t.windows(d)))
        for route in parts:
            levels=s.common_levels(route)
            for q,expected in zip(levels,[(182,186),(202,206),(220,224),(238,242)]):
                assert expected[0]<=q[0][0]<=q[-1][1]<=expected[1]
            # 若图中预测恰取四档，前一段最后一期出现特殊原始差，普通一期在同档两点之间。
            order=[3,1,0,1,2,3,1,0]
            symbols=[j for (a,b,_),j in zip(route,order) for _ in range(b-a+1)]
            seq=[(a,b) for a,b in zip(symbols,symbols[1:])]
            def rng(pair):
                a,b=pair
                if a==b: return levels[a][0]
                return ((20*levels[b][0][0]-7*levels[a][0][1])/13,
                        (20*levels[b][0][1]-7*levels[a][0][0])/13)
            intervals=[rng(pair)for pair in seq]
            assert s.minparts([[u]for u in intervals])>=14
            eight=[(1,0),(0,0),(1,1),(0,1),(2,2),(1,2),(3,3),(2,3)]
            assert all(rng(i)[1]<rng(k)[0]for i,k in zip(eight,eight[1:]))
            cents={20*b-7*a for a,b in seq}
            assert len(cents)==9
            print(mode,'预测四档时，原始至少8档，恰为整百分位时9档，段数',
                  s.minparts([[u] for u in intervals]))
    return data

def report(pdf,out):
    images,table=t.raw(pdf)
    t.save(out,'中央色深界.csv','横距 纵距 色深 期初 期末 左列 右列 从93行查到 DCT最大色深 二次解码最大色深 中心行下界',center(images,table))
    rows=inclusive(images,table)
    t.save(out,'当期更新界.csv','起期 止期 方位 左列 右列 DCT边缘行 二次解码边缘行 中心行单侧界',rows)
    t.save(out,'预测逆推.csv','解码 时段 预测差像素 当期后一时段预测差像素 当期观测差下界像素 当期观测差上界像素',inverse(images,table))

if __name__=='__main__':
    report(*t.args())
