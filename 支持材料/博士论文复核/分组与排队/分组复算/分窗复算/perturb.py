"""对照两张小数表。检验各列最近行号、可见标记及前六档重新拟合结果。此项独立读完整图。"""
from pathlib import Path
from fractions import Fraction as F
import json,sys
import numpy as np
from minimax import winner
from readsplit import tick,save
from masks import image,source

# 将偏移以千分之一为单位写出。黑线以及所有末两档分数保持不动。
delta={'F':(0,0,30,-25,26,-32),'L':(26,-40,16,-24,0,0),'Q':(0,0,0,0,0,0)}
# 各标记中心列及上沿、下沿半高位置的首行。各行末尾为图例，-1 为有遮挡。
columns=[496,557,611,664,771,824,904,984,521]
edges=[('Q',-1,[966,905,863,823,741,711,669,644,611]),
       ('Q', 1,[-1,913,871,832,748,719,677,652,619]),
       ('F',-1,[-1,-1,-1,868,837,-1,792,771,634]),
       ('F', 1,[-1,960,930,877,-1,818,801,780,643]),
       ('L', 1,[977,955,921,888,849,811,786,763,665])]
def full_axes(rgb):
    g=255-rgb.mean(axis=2)
    x=np.arange(10)*20;y=np.arange(7)*50
    sx,bx=tick(np.median(g[710:976],0),x,477.3+2.668*x,0)
    sy,by=tick(np.median(g[:,665:1004],1),y,985.3-1.0224*y,0)
    return sx,bx,sy,by

def edge_offsets(Y,cal,tab):
    _,_,sy,by=cal
    leg={}
    for k,y in zip('QFL',[616,639,663]):
        rr=y+np.arange(-3,4)
        u=Y[np.ix_(rr,np.r_[500:513,529:543])].mean(1)
        leg[k]=np.average(rr,weights=(u-4).clip(0))
    result={k:[]for k in 'QFL'}
    for (k,sgn,rows),bgrow in zip(edges,[667,681,790,804,790]):
        for j,(x,a)in enumerate(zip(columns,rows)):
            if a<0:continue
            v=Y[:,x-1:x+2].mean(1)
            bg=179 if k=='L'and j in (1,2,5) else 0
            if j==6:bg=v[bgrow]
            level=(bg+{'Q':255,'F':179,'L':226}[k])/2
            assert sgn*(v[a]-level)>=0 and sgn*(v[a+1]-level)<0
            z=a+(level-v[a])/(v[a+1]-v[a])
            center=by+sy*float(tab[k][j]) if j<8 else leg[k]
            result[k].append(sgn*(z-center))
    return result

def run(pdf,selected,axis,out):
    s=json.loads(selected.read_text())
    N=s['n']+json.loads(axis.read_text())['n']
    # 这里只比较两表的图面，末两档整数不参与左区的筛选和拟合。
    tail={'Q':[305,330],'F':[184,205],'L':[198,220]}
    orig={k:list(map(F,s['V'][k]+tail[k])) for k in 'QFL'}
    alt={k:[a+F(b,1000)for a,b in zip(orig[k],delta[k]+(0,0))]for k in 'QFL'}
    assert all([round(t)for t in alt[k]]==orig[k]for k in 'QFL')
    rgb=np.asarray(image(pdf),dtype=int)
    Y=source(pdf).astype(int)
    r,g,b=rgb.transpose(2,0,1);D=(255000-299*r-587*g-114*b)/1000
    tables=[]
    for label,vals in [('整数',orig),('改动',alt)]:
        inputs={k:v[:6]for k,v in vals.items()}
        f,rows=winner(N[:6],inputs)
        err,rule,A,B,C,_=f
        assert list(rule)==s['rule']
        print(label,'最小最大误差',err,'系数',A,B,C)
        for i in [4,5]:
            t=A+B*i+C*(N[i+2]-N[i])-2*inputs['L'][i]
            print('预测',N[i+2],t,float(t),int(t+F(1,2)))
            tables.append([label,err,A,B,C,N[i+2],t,float(t),int(t+F(1,2))])
    save(out/'小数反例预测.csv','输入表 训练最大残差 a b c 目标请求数 预测分数 预测小数 最近整数',tables)
    aggregate=[]
    for label,cal in [('全图',full_axes(rgb)),('左窗',(s['sx'],s['bx'],*s['cal'][0]))]:
        sx,bx,sy,by=cal
        X=bx+sx*np.asarray(N)
        x=np.arange(int(np.ceil(X[0])),int(np.ceil(X[-1])))
        def lines(tab):return np.array([by+sy*np.interp(x,X,list(map(float,tab[k])))for k in 'FL'])
        old,new=lines(orig),lines(alt)
        h=np.rint(old).astype(int)
        assert h.size==976 and np.array_equal(h,np.rint(new))
        margin=min(np.min(.5-abs(vec-h))for vec in (old,new))
        assert margin>1e-6
        lows=D[h,x].min(1)
        print(label,'相同行数',h.size,'半行余量',margin,'红蓝最低 D',lows)
        # 校准方式固定后，图例、可量的所有标记合用同一半高或底边偏移。
        d0=edge_offsets(Y,cal,orig);d1=edge_offsets(Y,cal,alt)
        for k in 'QFL':
            err0,err1,both=[np.ptp(d)/2 for d in (d0[k],d1[k],d0[k]+d1[k])]
            print(label,k,'整数、小数、两表共用的边缘误差',err0,err1,both)
            aggregate.append([label,h.size,margin,*lows,k,err0,err1,both])
    save(out/'小数反例笔画.csv','定标 近行相同数 最小舍入余量 红线最低D 蓝线最低D 曲线 整数表标记误差 反例标记误差 共用偏移的标记误差',aggregate)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
