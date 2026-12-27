"""图 6-3 的同批调度反向构造。不是论文原始数据，按刊图事后选择四种耗时与清单。
运行 python3 counterexample.py 论文目录 输出目录
依赖 pypdf、Pillow、numpy。队列、调度和累计量均用整数时钟。每格 1/25 图值。
"""
import csv
import io
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from pypdf import PdfReader

WORK = {'A':9, 'B':21, 'C':29, 'D':116}
NAMES = ['FCFS','LCFS','QoSbased']


def blocks(s):
    return ''.join(c*5 for c in s)


TASKS = {
    7: 'DDDDCCC',
    30: 'C'*30,
    70: blocks('BBBBAAAABBBBBB'),
    100: 'BDABBAABBBABABBBBBBBBBBBABABAAABAACBBBBBBABBABABAAAAAACABAABBABAAABABABABBABABBBACBAAABAABAABBBAABBB',
    130: blocks('CDBAAAABAAAAAAAADAABBBBBBB'),
    160: blocks('CCCCCCCBBBAAADAAAAAAAAABAAAADABB'),
    190: blocks('BBDBBBBBBBBAAADAAAAABAAAADAAAAAAADBBBB'),
}


def schedule(n, tasks, kind, output):
    # 所有请求按清单次序在零时刻入队。五机同时开始，不抢占，无空等。
    assert n == len(tasks)
    order = list(range(n))
    if kind == 1:
        order.reverse()
    elif kind == 2:
        # D 相同，式 (4-27) 三系数均取 1，决策时所有待选者得分相同。
        # 预估时长等于实际时长，S/T 最大等价于耗时最短，平手按清单顺序。
        order.sort(key=lambda i: WORK[tasks[i]])
    free = [0]*5
    total = 0
    for rank, i in enumerate(order):
        machine = min(range(5), key=free.__getitem__)
        start = free[machine]
        work = WORK[tasks[i]]
        stop = start + work
        free[machine] = stop
        total += stop
        output.append([n,NAMES[kind],rank+1,i+1,tasks[i],machine+1,0,start,work,stop])
    return total


def read(path):
    pdf, = path.glob('文献1_*.pdf')
    page = PdfReader(pdf).pages[88]
    obj, = page['/Resources']['/XObject'].get_object().values()
    src = obj.get_object()
    assert str(src['/Filter']) == '/DCTDecode'
    im = Image.open(io.BytesIO(src.get_data())).convert('RGB')
    assert im.size == (1440,2036)
    rgb = np.asarray(im, dtype=np.int32)
    r,g,b = rgb.transpose(2,0,1)
    dark = 255000-299*r-587*g-114*b
    gray = 255-rgb.mean(axis=2)
    return gray, dark, r-b


def axes(gray, omit=-1):
    # 与既有 check_fig63.py 相同的网格定标，横轴 0..180，纵轴 0..3500。
    def fit(signal, ticks, approx, offset):
        coord = []
        for loc in approx:
            idx = np.flatnonzero(np.abs(np.arange(len(signal))-loc) <= 2)
            coord.append(np.average(idx,weights=(signal[idx]-10).clip(0)))
        keep = offset+np.arange(len(ticks)) != omit
        return np.polyfit(ticks[keep], np.array(coord)[keep], 1)
    u,v = np.arange(10)*20, np.arange(8)*500
    sx,bx = fit(np.median(gray[1410:1692],axis=0),u,477.8+2.668*u,0)
    sy,by = fit(np.median(gray[:,665:1004],axis=1),v,1697.8-.0898*v,10)
    return bx+sx*np.array(list(TASKS)), sy, by


def write(path,header,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def run(source,out):
    out.mkdir(exist_ok=True,parents=True)
    log = []
    raw = np.array([[schedule(n,s,i,log) for n,s in TASKS.items()] for i in range(3)])
    assert list(raw[0,3:]-raw[1,3:]) == [2500,5000,5000,7500]
    values = raw/25
    write(out/'构造_任务清单.csv',['请求数','策略','派发次序','清单序号','类型','机器','到达刻','开工刻','耗时刻数','完成刻'],log)
    write(out/'构造_计时.csv',['策略',*TASKS],[[n,*row] for n,row in zip(NAMES,values)])
    gray,dark,red = read(source)
    ink,summary = [],[]
    for omitted in range(-1,18):
        xx,sy,by = axes(gray,omitted)
        x = np.arange(int(np.ceil(xx[0])),int(np.ceil(xx[-1])))
        for kind,(name,points) in enumerate(zip(NAMES,values)):
            y = np.rint(by+sy*np.interp(x,xx,points)).astype(int)
            d = dark[y,x]
            hue = red[y,x]
            hue_ok = [hue>0,hue<0,(np.abs(hue)<=5)&(y>=1500)&(y<=1664)][kind]
            ok = (d>=45000)&((x<705)|hue_ok)
            summary.append([omitted,name,len(x),int(ok.sum()),int(d.min())/1000])
            if omitted == -1:
                assert len(x)==488 and ok.all()
                print(name,*points, '命中',int(ok.sum()), '最低亮度差', d.min()/1000)
                for a,b,v,h,c in zip(x,y,d,hue,ok):
                    ink.append([name,a,b,int(v)/1000,h,int(c)])
    write(out/'构造_逐列.csv',['策略','列','行','亮度差','红减蓝','通过'],ink)
    write(out/'构造_删网格复核.csv',['删除网格编号_负一保留全部','策略','核对列数','命中列数','最低亮度差'],summary)
    print('黑行末四项三阶差分', (raw[2,6]-3*raw[2,5]+3*raw[2,4]-raw[2,3])/25)
    print('删去一条网格仍全通过的次数',sum(all(row[3]==row[2] for row in summary[i:i+3]) for i in range(3,len(summary),3)), '/18')


if __name__ == '__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
