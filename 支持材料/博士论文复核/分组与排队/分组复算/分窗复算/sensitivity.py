"""蓝三角底边直接读小数。利用左区网格及图例，仅读左区、选出的公式、右上角给出的请求数。"""
from pathlib import Path
from itertools import product
from fractions import Fraction as F
import json
import sys
import numpy as np
from readsplit import load,save

# 左区能辨认蓝三角底边的行窗。30、50、130 的底边压在红圆上。
WINDOWS=[(968,983,0),(952,959,179),(920,923,179),(880,895,0),(848,855,0),(808,815,179)]

def bottom(y,x,w,dx,frac,lo,hi,base):
    q=y[lo-608:hi+1-608,x-464+dx-w:x-464+dx+w+1].mean(1)
    level=base+frac*(226-base)
    i,=np.flatnonzero((q[:-1]>=level)&(q[1:]<level))
    return float(lo+i+(level-q[i])/(q[i+1]-q[i]))
def read_blue(y,s):
    r=np.arange(660,667)-608
    cols=np.r_[500:513,529:543]-464
    center=np.average(r+608,weights=(y[np.ix_(r,cols)].mean(1)-4).clip(0))
    xx=np.rint(s['sx']*np.array(s['n'])+s['bx']).astype(int)
    for w,dx,f in product(range(3),(-1,0,1),(.4,.5,.6)):
        h=bottom(y,521,w,dx,f,656,671,0)-center
        v=np.array([bottom(y,x,w,dx,f,*args)for args,x in zip(WINDOWS,xx)])-h
        for j,(sy,by)in enumerate(s['cal'],-1):
            yield (1+2*w,dx,f,j),(v-by)/sy

def run(left,selected,axis,out):
    y=load(left,(384,368))
    s=json.loads(selected.read_text())
    n=s['n']+json.loads(axis.read_text())['n']
    rows=[];details=[]
    assert s['rule']==['F','L',2,1,2]
    for label,coef in s['abc'].items():
        a,b,c=map(F,coef)
        ideal=[a+b*i+c*(n[i+2]-n[i])for i in range(6)]
        sums=np.array(list(map(float,ideal)))
        original=sums-2*np.array(s['V']['L'])
        print('式子',label,'以整数蓝值代入',original)
        use=[]
        for pars,B in read_blue(y,s):
            pred=sums-2*B
            assert list(map(round,B))==s['V']['L']
            if pars==(3,0,.5,-1):print('蓝三角基准小数',B,'预测红分',pred)
            use.append(pred)
            details.append([label,*pars,*B,*pred,*np.rint(pred).astype(int)])
        got=np.asarray(use)
        ok=np.rint(got)==np.rint(original)
        print('216 组逐处整数不变',ok.sum(0),'最后两处同时不变',ok[:,-2:].all(1).sum(),'六处不变',ok.all(1).sum())
        for i in range(6):
            low=float((ideal[i]-round(original[i])-F(1,2))/2)
            high=float((ideal[i]-round(original[i])+F(1,2))/2)
            v=got[:,i];blue=(sums[i]-v)/2
            print('蓝到红',n[i],n[i+2],low,high,blue.min(),blue.max(),v.min(),v.max(),sorted(set(map(round,v))))
            rows.append([label,n[i],n[i+2],low,high,blue.min(),blue.max(),v.min(),v.max(),int(ok[:,i].sum())])
    save(out/'蓝值精度.csv','公式 蓝点请求数 红点请求数 命中下端开 命中上端闭 蓝分最低 蓝分最高 预测最低 预测最高 保持原取整数的组数',rows)
    save(out/'蓝标记逐项.csv','公式 宽度 横移 门限比例 删网格 蓝7 蓝30 蓝50 蓝70 蓝110 蓝130 预报50 预报70 预报110 预报130 预报160 预报190 整数50 整数70 整数110 整数130 整数160 整数190',details)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
