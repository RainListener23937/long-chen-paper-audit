"""[6] 六个门限分别与 [4] 四项重建时延、前十期递推比较。
从项目根目录运行 python3 -B 支持材料/复算附件/时延生成/流量反查/程序/six.py .
"""
import re
from collections import Counter
from fractions import Fraction as F
from math import ceil, floor
from red72 import doc, dark, pale, np, z
from replay import samples

times = (50,100,200)
table = Counter(re.findall(r'\b(50|100|200)\s+0\.\d{4}\s+0\.(65|78)\s+(?:un)?detected\s+0\.(\d{4})\s+detected\b',
                           doc.pages[11].extract_text()))
assert len(table)==6 and set(table.values())=={3}
tab = {(int(t),int(c=='78')):int(v) for t,c,v in table}
T, source = samples(z,1)
assert np.array_equal(source[[2346,2386,3034,1748]]+1,[3050,3101,3933,2272])

def contemporaneous():
    # 位置证据依次见 night72.py、red72.py、day100.py、day200.py。
    for t,c,j,delta in [(50,0,2347,0),(50,1,2387,10),(100,0,3035,0),
                        (100,1,3035,13),(200,0,1749,0),(200,1,1749,11)]:
        i = int(source[j-1])
        A,S = (F('.84'),F('.05')) if t==50 else (F('.75'),F('.15'))
        from_z = A + S*F(float(z[i])) + F(delta,100)
        from_T = A + (F(str(T[j-1]))-F('1.215'))*S/F('.16') + F(delta,100)
        q,qT = from_z*F('.95'),from_T*F('.95')
        print(t,'红' if c else '蓝',i+1,j,T[j-1],f'{float(q):.10f}',f'{float(qT):.10f}',tab[t,c])
        for v in (q,qT):
            assert abs(10000*v-tab[t,c]) < F(1,2)

def extrema(t,red,img,core,arm):
    # 中心不在整数行时，向上或向下取整都会保留原可用的全部像素。
    x = F(81)+F(91*t,32)
    split = 210 if t<80 else 370
    rows = np.arange(14,split+1) if red else np.arange(split,661)
    windows = [(-1,1,-1,1,core)]+[(a,b,c,d,arm) for a,b in ((-7,-1),(1,7))
                                   for c,d in ((-6,-2),(2,6))]
    for a,b,c,d,cut in windows:
        values = img[:,ceil(x+a):floor(x+b)+1].max(axis=1)
        rows = rows[np.any([values[rows+k]>=cut for k in range(c,d+1)],axis=0)]
    assert len(rows)
    return int(rows.min()),int(rows.max())

def smooth(img,core,arm):
    print('中心与叉臂',core,arm)
    excluded = []
    for t in times:
        for red in (0,1):
            limits = [extrema(j,red,img,core,arm) for j in range(t-10,t)]
            a,b = F(0),F(1)
            for y0,y1 in limits:
                l,u = [1-(y-F('14.2'))/1844 for y in (y1,y0)]
                a = F('.65')*l+F('.35')*a
                b = F('.65')*u+F('.35')*b
            a*=F('.95')
            b*=F('.95')
            if 10000*b<tab[t,red]-F(1,2) or 10000*a>tab[t,red]+F(1,2):
                excluded.append((t,red))
            print(t,'红' if red else '蓝',limits,'门限外界',float(a),float(b),
                  '向外取六位',floor(a*10**6)/10**6,ceil(b*10**6)/10**6)
    print('排除的表值（0 蓝、1 红）',excluded)
    return excluded

def blue50():
    j = 2792+np.flatnonzero(abs(z[2792:])<.2)[:49]
    for v in [.84+.05*z[j],.84+(T[np.searchsorted(source,j)]-1.215)/3.2]:
        p = np.array([0.,1.])
        for h in v:
            p = .65*h+.35*p
        print('按重建前 49 期递推，蓝色门限外界',.95*p)
        assert np.all(np.round(.95*p,4)==.7943)

if __name__=='__main__':
    print('期号 颜色 正态源号 时延序号 毫秒 原数结果 五位时延结果 表值乘一万')
    contemporaneous()
    print('两种解码取较深值')
    assert smooth(dark,100,40)==[(50,1),(100,0),(100,1),(200,0),(200,1)]
    smooth(dark,80,40)
    print('两种解码取较浅值')
    smooth(pale,80,40)
    blue50()
