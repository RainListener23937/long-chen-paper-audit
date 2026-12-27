"""从论文第 76 页的训练标记开始，先把规则及三个预测写出，再打开待核对的红线标记。
运行 python3 -B predict.py 论文目录或原始PDF 输出目录。三批的规则均为看图后设定。
"""
from pathlib import Path
import sys
from split64 import readstage,load,fmt
from compare64 import run as compare
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'分组复算'))
from learn import N,train,save

def run(source,out):
    out.mkdir(parents=True,exist_ok=True)
    Y=load(source)
    trained,m1=readstage(Y,'train',out)
    vis={2*i+1:v for i,v in enumerate(zip(*(trained[j]for j in '红蓝黑')))}
    choices=train(vis,integer=True)
    assert choices[0][0]<choices[1][0]
    score,(x,y,lag,p,q),a,b,e=choices[0]
    # 只允许从较早的蓝点推较晚的红点，若胜者不属于这个方向就停止。
    if (x,y,lag)!=(0,1,2): raise ValueError('首名不能用于原先指定的三个红点')
    print('选出',choices[0],flush=True)
    beta='整数截距 斜率 红系数 蓝系数 错位档数 归一均方'
    save(out,'训练所得',beta,[[a,b,p,q,lag,score]])
    blue,m2=readstage(Y,'blue',out)
    jobs=range(0,6,2)
    nums=[a+b*j-q*z for j,z in zip(jobs,blue['蓝'])]
    forecast=[v//p if v%p==0 else v/p for v in nums]
    save(out,'先行计算','蓝点所在档 蓝线读数 红点所在档 预报值',
         [[N[j],z,N[j+lag],v] for j,z,v in zip(jobs,blue['蓝'],forecast)])
    print('预报',fmt(forecast),flush=True)
    red,m3=readstage(Y,'red',out)
    for h in (m1,m2,m3):
        for g in (m1,m2,m3):
            assert not (h.data&g.common)
            if h is not g: assert not (h.data&g.data)
    print('红点读数',fmt(red['红']),'三批亮度块数',len(m1.data),len(m2.data),len(m3.data))
    compare(source,out,forecast)

if __name__=='__main__':run(*map(Path,sys.argv[1:]))

