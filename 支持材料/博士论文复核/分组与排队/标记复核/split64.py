"""图 6-4 分批读标记。各批均可以单独运行，不输入其他批结果。
python3 -B split64.py 论文目录或文献1原件 输出目录 [train|blue|red|all]
仅依赖 numpy、Pillow、pypdf，不读外部数据表。
"""
from collections import Counter
import csv
from io import BytesIO
from itertools import product
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from pypdf import PdfReader

# 人工圈出标记所在的整片行区间。每个区间在内部单独找指定方向的半高交点。
# 每项为 请求数、上沿(-1)或下沿(+1)、首行、末行、背景。
# 负的背景编号表示取该行的实际明暗差，以扣除竖网格。白色为 0，红色为 179。
MASKS = {
    'train': {
        '黑': [(30,s,896,919,0) for s in (-1,1)] +
              [(70,s,816,839,0) for s in (-1,1)] +
              [(130,s,704,727,0) for s in (-1,1)] +
              [(190,s,640,655,0) for s in (-1,1)],
        '红': [(30,1,960,967,0),(70,-1,864,871,0),(70,1,872,879,0),
               (130,1,816,823,0),(190,-1,768,775,0),(190,1,776,783,0)],
        '蓝': [(30,1,952,959,179),(70,1,880,895,0),
               (130,1,808,815,179),(190,1,760,767,0)]},
    'blue': {'蓝': [(7,1,968,983,0),(50,1,920,923,179),(110,1,848,855,0)]},
    'red': {'红': [(50,1,928,935,0),(110,-1,832,839,0),
                   (160,-1,790,799,-790),(160,1,800,807,-804)]}
}
KEYS = {'黑':(616,608,623,255),'红':(639,632,647,179),'蓝':(663,656,671,226)}

def load(path):
    if path.is_dir():
        path, = path.glob('文献1_*.pdf')
    page = PdfReader(path).pages[89]
    obj, = page['/Resources']['/XObject'].get_object().values()
    im = Image.open(BytesIO(obj.get_object().get_data()))
    assert im.size==(1440,2036) and im.format=='JPEG'
    im.draft('YCbCr',im.size)
    assert im.mode=='YCbCr'
    return 255-np.asarray(im,dtype=np.int32)[:,:,0]

class Mask:
    def __init__(self,Y):
        self.Y = Y
        self.common, self.data = set(),set()

    def get(self,rows,cols,common=False):
        y,x = np.asarray(rows),np.asarray(cols)
        cells = product(np.unique(y//8),np.unique(x//8))
        (self.common if common else self.data).update(cells)
        return self.Y[np.ix_(y,x)]

def calibration(m):
    # 图内的空白带。测竖网格只读第 688 至 695 行，测横网格只读第 512 至 519 列。
    xx,yy = np.arange(10)*20,np.arange(7)*50
    def locate(center,horizontal):
        ids = np.arange(int(np.ceil(center-2)),int(np.floor(center+2))+1)
        if horizontal:
            v = np.median(m.get(ids,np.arange(512,520),True),axis=1)
        else:
            v = np.median(m.get(np.arange(688,696),ids,True),axis=0)
        return np.average(ids,weights=(v-10).clip(0))
    gx = np.array([locate(477.3+2.668*n,False) for n in xx])
    gy = np.array([locate(985.3-1.0224*s,True) for s in yy])
    sx,bx = np.polyfit(xx,gx,1)
    cals = []
    for drop in range(-1,7):
        use = np.arange(7)!=drop
        sy,by = np.polyfit(yy[use],gy[use],1)
        cals.append((by,-sy))
    return sx,bx,cals

def cross(m,col,s,lo,hi,bg,ink,settings,common=False):
    h,dx,frac = settings
    cols = np.arange(col+dx-h,col+dx+h+1)
    p = m.get(np.arange(lo,hi+1),cols,common).mean(1)
    b = float(bg) if bg>=0 else p[-bg-lo]
    level = b+frac*(ink-b)
    idx = np.flatnonzero((s*(p[:-1]-level)>=0)&(s*(p[1:]-level)<0))
    if len(idx)!=1:
        raise ValueError(f'第 {col} 列区间第 {lo} 至 {hi} 行找到 {len(idx)} 个交点，设置 {settings}')
    i = idx[0]
    return float(lo+i+(level-p[i])/(p[i+1]-p[i]))

def measure(m,stage,color,sx,bx,settings):
    y,lo,hi,ink = KEYS[color]
    # 图例上的水平线给出图例标记参照高度，与数据折线无关。
    rows = y+np.arange(-3,4)
    w = (m.get(rows,np.r_[500:513,529:543],True).mean(1)-4).clip(0)
    target = np.average(rows,weights=w)
    refs = []
    seen = []
    for s in ([1] if color=='蓝' else [-1,1]):
        z = cross(m,521,s,lo,hi,0,ink,settings,True)
        refs.append(s*(z-target))
        seen.append([stage,color,'图例',521,s,lo,hi,round(z,8),round(target,8)])
    data = {}
    for n,s,lo,hi,bg in MASKS[stage][color]:
        x = round(bx+sx*n)
        z = cross(m,x,s,lo,hi,bg,ink,settings)
        data.setdefault(n,[]).append((s,z))
        seen.append([stage,color,n,x,s,lo,hi,round(z,8),''])
    return refs,data,seen

def rank(refs,data,cal):
    # 对任一候选分 s，由上、下沿各自反推出标记的半高或底边偏移。
    # 同一批同一颜色只配一个常数。最大绝对误差的最小值等于这些量极差的一半。
    by,pitch = cal
    scores = np.arange(351)
    pools = []
    for edges in data.values():
        values = np.array([side*(z-by+pitch*scores) for side,z in edges])
        union = np.vstack([values,np.tile(np.array(refs)[:,None],(1,351))])
        # 加入更多候选只会扩大极差。先排除单点就需要大于 1 像素误差的组合。
        pool = [(int(a),values[:,a].tolist()) for a in np.flatnonzero(np.ptp(union,axis=0)<=2)]
        pools.append(pool)
    results = []
    for choice in product(*pools):
        v = refs+sum([r for _,r in choice],[])
        results.append(((max(v)-min(v))/2,tuple(a for a,_ in choice),(max(v)+min(v))/2))
    results.sort()
    assert len(results)>=2 and results[1][0]<1
    return results[:2]

def write(out,name,fields,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)

def fmt(t):
    return ' '.join(map(str,t))

def readstage(Y,stage,out):
    m = Mask(Y)
    sx,bx,cals = calibration(m)
    print(stage,'纵轴零点、每分像素数',np.round(cals[0],9))
    record,detail = [],[]
    answer = {}
    for color in MASKS[stage]:
        refs,data,rows = measure(m,stage,color,sx,bx,(1,0,.5))
        record.extend(rows)
        baseline = [rank(refs,data,c) for c in cals]
        first,second = baseline[0]
        worst,best = max(pair[0][0] for pair in baseline),min(pair[1][0] for pair in baseline)
        answer[color] = first[1]
        assert all(pair[0][1]==first[1] for pair in baseline)
        assert worst<.35<best
        print('  ',color,'请求数',list(data),'最优',first[1],round(first[0],7),
              '次优',second[1],round(second[0],7),'含删网格分界',round(worst,7),round(best,7))
        freq = Counter()
        for h,dx,frac in product([0,1,2],[-1,0,1],[.4,.5,.6]):
            keys,items,_ = measure(m,stage,color,sx,bx,(h,dx,frac))
            for drop,c in enumerate(cals,-1):
                a,b = rank(keys,items,c)
                freq[a[1]] += 1
                detail.append([stage,color,fmt(items),2*h+1,dx,frac,drop,round(c[0],9),round(c[1],9),
                               fmt(a[1]),round(a[0],9),fmt(b[1]),round(b[0],9)])
        print('   最优读数组合出现次数',dict(freq))
    write(out,stage+'-标记.csv',['阶段','颜色','请求数','中心列','边缘方向','搜索首行','搜索末行',
          '半高交点行','图例参照行'],record)
    write(out,stage+'-候选.csv',['阶段','颜色','请求数','宽度','横移','分界比例','删刻度号(-1为不删)',
          '零点','像素每分','最优','最优最大误差','次优','次优最大误差'],detail)
    write(out,stage+'-亮度块.csv',['用途','块行','块列'],
          [[label,r,c] for label,blocks in [('图例与定标',m.common),('数据标记',m.data)] for r,c in sorted(blocks)])
    assert not m.data & m.common
    return answer,m

def run(src,out,which='all'):
    out.mkdir(parents=True,exist_ok=True)
    Y = load(src)
    used,common = set(),set()
    for stage in (list(MASKS) if which=='all' else [which]):
        answer,m = readstage(Y,stage,out)
        print(stage,'数据亮度块数',len(m.data))
        assert not (used & m.data or used & m.common or common & m.data)
        used |= m.data
        common |= m.common
    if which=='all':
        print('三批数据使用的 8×8 亮度块两两不交，共用的图例与定标也与这些块分开。')

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else 'all')

