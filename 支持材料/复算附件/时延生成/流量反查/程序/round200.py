"""只用 [6] 图 5 和表 1。逐次舍入后红线第 200 期能否检出第十五行。"""
from fractions import Fraction as F
from math import ceil, floor, lcm
from six import dark, doc, np, tab
import re

def upper_rows(center,arm):
    # 用两种解码中较深的格。图例在上，允许第 93 到 370 行的全部笔画。
    out=[]
    for t in range(100,200):
        x=81+F(91*t,32)
        rows=np.arange(93,371)
        for a,b,c,d,cut in [(-1,1,-1,1,center)]+[
                (a,b,c,d,arm) for a,b in [(-7,-1),(1,7)] for c,d in [(-6,-2),(2,6)]]:
            column=dark[:,ceil(x+a):floor(x+b)+1].max(1)
            rows=rows[np.any([column[rows+k]>=cut for k in range(c,d+1)],axis=0)]
        assert rows.size
        out.append(int(rows[0]))
    return out

def up(rows,err,n):
    # q=.95 P。每一步先允许观测向上偏 err，再允许预测向上偏 err。
    # q100 来源于表 1，入口一律比印刷值多放万分之一。
    e=F(95,100)*err
    initial=F(tab[100,1]+1,10000)
    v=[F(95,100)*(1-F((r-15)*35,64500))+e for r in rows]
    # 公分母每次更新乘 n。两个端点取大，一百步全用整数。
    denominator=lcm(initial.denominator,e.denominator,*(a.denominator for a in v))
    steps=[(int(a*denominator),int(e*denominator)) for a in v]
    final=[]
    for j in range(n):
        p=int(initial*denominator)
        scale=1
        for h,k in steps:
            delta=p-h*scale
            scale*=n
            p=(h+k)*scale+max(j*delta,(j+1)*delta)
        final.append(p)
    u=F(max(final),scale*denominator)
    k=final.index(max(final))
    print('误差、等分数、最大段左端、q200 上界、另许门限上调万分之一后的向上取整值',
          err,n,F(k,n),float(u),ceil((u+F(1,10000))*10**9)/10**9)
    assert u+F(1,10000)<F(8151,10000)
    return u

if __name__=='__main__':
    assert (tab[100,1],tab[200,1])==(8031,8212)
    assert re.search(r'200\s+0\.8152\s+0\.78\s+detected\s+0\.8212\s+detected',doc.pages[11].extract_text())
    for center,arm in [(50,30),(80,40)]:
        rows=upper_rows(center,arm)
        print('中心与叉臂',center,arm)
        for t in range(0,100,10):print(t+100,*rows[t:t+10])
        assert up(rows,F(1,20000),2000)<F('.812456')
        assert up(rows,F(1,10000),2000)<F('.814805')
