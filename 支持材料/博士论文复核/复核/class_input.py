"""博士论文第 29、33、42–43、49–51、74–75 页。检验待分类请求的缺失输入。
只生成反例，不读取个人请求。python3 class_input.py 输出目录。
"""
from fractions import Fraction as F
from math import exp
from pathlib import Path
import csv, sys

def check(out):
    out.mkdir(parents=True, exist_ok=True)
    train=((1,1,1,1,F(9,10)),(5,5,5,100,F(99,100)))
    def squared(x,z):
        # 第 42 页逐特征极差归一化，第 43 页使用等权。
        return sum(((a-b)/(hi-lo))**2 for a,b,lo,hi in
                   zip(x,z,train[0],train[1]))/len(x)
    rows=[]
    for observed in (F(3),F(13,5)):
        for dims in (5,4):
            for i,label in enumerate('AB'):
                x=(observed,)*3+tuple(map(F,train[i][3:dims]))
                da,db=(squared(x,z) for z in train)
                assert (da<db if i==0 else db<da)
                if observed==3 and dims==5: assert sorted([da,db])==[F(3,20),F(11,20)]
                score=exp(-5/x[3])
                rows.append([str(observed),dims,label,str(x[3]),str(da),str(db),
                             'A' if da<db else 'B',f'{score:.9f}'])
    with (out/'分类缺项反例.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['三个资源需求各为','输入维数','试填类别','响应期限','到A的平方距离',
                    '到B的平方距离','最近邻输出','等待5后的分数'])
        w.writerows(rows)
if __name__=='__main__':
    check(Path(sys.argv[1]))

