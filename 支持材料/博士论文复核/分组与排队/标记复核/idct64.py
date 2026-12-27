"""仅复核文献 1 第 90 页这个基线 JPEG 的最后一层亮度量化。
不假设更早的缩放、制图与压缩无损。无网络，依赖 NumPy。
"""
import numpy as np

def huffman(payload):
    sizes = payload[:16]
    values = iter(payload[16:])
    table, word = {}, 0
    for length, number in enumerate(sizes, 1):
        for _ in range(number):
            table[(length, word)] = next(values)
            word += 1
        word *= 2
    return table

def luma_chunks(jpg, cells):
    """读取原文件内的 DCT 系数，仅逆变换 cells 指定的 8×8 亮度块。"""
    assert jpg[:2] == b'\xff\xd8' and jpg[-2:] == b'\xff\xd9'
    tables = {}
    offset = 2
    while True:
        assert jpg[offset] == 255
        marker = jpg[offset+1]
        n = int.from_bytes(jpg[offset+2:offset+4], 'big')
        q = jpg[offset+4:offset+2+n]
        offset += 2+n
        if marker == 0xdb:
            assert len(q)==65 and q[1:]==bytes([1])*64
        elif marker == 0xc0:
            assert q.hex() == '0807f405a003012200021101031101'
        elif marker == 0xc4:
            tables[q[0]] = huffman(q[1:])
        elif marker == 0xda:
            assert q.hex() == '03010002110311003f00'
            break
        else:
            assert marker == 0xe0
    body = jpg[offset:-2].replace(b'\xff\x00', b'\xff')
    data = ''.join(format(v,'08b') for v in body)
    bit = 0
    def code(table):
        nonlocal bit
        key = 0
        for n in range(1,17):
            key = 2*key + (data[bit]=='1')
            bit += 1
            v = table.get((n, key))
            if v is not None:
                return v
        raise ValueError('Huffman 码长超限')
    def value(n):
        nonlocal bit
        if n==0:
            return 0
        v = int(data[bit:bit+n],2)
        bit += n
        return v if v >= 2**(n-1) else v + 1 - 2**n

    # 余弦矩阵按列正交归一。分量 0、1、2 分别为 Y、Cb、Cr。
    z = np.arange(8)
    C = np.cos((2*z[:,None]+1)*z*np.pi/16)/2
    C[:,0] /= np.sqrt(2)
    zigzag = sorted(((r,c) for r in range(8) for c in range(8)),
                    key=lambda rc:(sum(rc), rc[0] if sum(rc)%2 else -rc[0]))
    dc = [0,0,0]
    out = {}
    for my in range((2036+15)//16):
        for mx in range(1440//16):
            for step, component in enumerate((0,0,0,0,1,2)):
                key = (2*my+step//2,2*mx+step%2)
                save = component==0 and key in cells
                c = int(component>0)
                dc[component] += value(code(tables[c]))
                if save:
                    coeff = np.zeros((8,8))
                    coeff[0,0] = dc[component]
                i = 1
                while i<64:
                    pair = code(tables[16+c])
                    if pair==0:
                        break
                    if pair==240:
                        i += 16
                        continue
                    i += pair//16
                    v = value(pair%16)
                    if save:
                        coeff[zigzag[i]] = v
                    i += 1
                if save:
                    out[key] = 127 - C @ coeff @ C.T
                    if len(out)==len(cells):
                        return out
    raise ValueError('缺失亮度块')

def verify(jpg, luma, strips):
    """strips 中为每条边的首行 r、中心列 x、半高值 h。"""
    cells = {(r//8,x//8) for r0,x0,_ in strips
             for r in (r0,r0+1) for x in range(x0-1,x0+2)}
    source = luma_chunks(jpg, cells)
    delta = 0.
    margins = []
    for r0,x0,h in strips:
        for r in (r0,r0+1):
            xs = range(x0-1,x0+2)
            z = np.array([source[r//8,x//8][r%8,x%8] for x in xs])
            delta = max(delta, float(abs(z-luma[r,list(xs)]).max()))
            # 1 个亮度块内 64 个理想系数的量化偏差各不超过 1/2。
            # 三列均值的最坏改动上限为 4*sum(sqrt(各块列数))/3。
            counts = np.unique([x//8 for x in xs], return_counts=True)[1]
            bound = 4*np.sqrt(counts).sum()/3
            margins.append(float(abs(z.mean()-h)-bound))
            assert (z.mean()-h)*(luma[r,list(xs)].mean()-h)>0
    assert min(margins)>0
    print('复原 DCT 后 36 个亮度样本与解码整数的最大差',round(delta,6),
          '理想量化逆推后最小阈值余量',round(min(margins),6))
    return delta, min(margins)


def check_target(path,out):
    """独立复核第三批的四条红边。此入口另需同目录的 split64.py。"""
    from itertools import product
    from pypdf import PdfReader
    from split64 import load,Mask,calibration,write
    if path.is_dir():
        path, = path.glob('文献1_*.pdf')
    out.mkdir(parents=True,exist_ok=True)
    _,_,cals = calibration(Mask(load(path)))
    obj, = PdfReader(path).pages[89]['/Resources']['/XObject'].get_object().values()
    jpg = obj.get_object().get_data()
    # 中心列、首行、估算竖网格背景的行。0 表示白底。
    coords = [(611,930,0),(771,837,0),(904,792,790),(904,801,804)]
    cells = {(r//8,k//8) for x,y,b in coords for r in [y,y+1,b] if r for k in range(x-1,x+2)}
    blocks = luma_chunks(jpg,cells)
    ranges,record = [],[]
    for x,y,b in coords:
        cols = np.arange(x-1,x+2)
        def mean(r):
            return np.mean([blocks[r//8,k//8][r%8,k%8] for k in cols])
        a,c = mean(y),mean(y+1)
        m = (179+(mean(b) if b else 0))/2
        # 同一行样本分属哪些块。各行分别给最坏界，连估背景的行也一起变动。
        err = 4*np.sqrt(np.unique(cols//8,return_counts=True)[1]).sum()/3
        dm = err/2 if b else 0.
        vals = []
        for sa,sc,sm in product([-1,1],repeat=3):
            aa,cc,mm = a+sa*err,c+sc*err,m+sm*dm
            assert (aa-mm)*(cc-mm)<0
            vals.append(y+(mm-aa)/(cc-aa))
        ranges.append((min(vals),max(vals)))
        record.append([x,y,a,c,m,err,dm,min(vals),max(vals)])
    scores = []
    for l50,u110,u160,l160,(zero,pitch) in product(*ranges,cals):
        radius = (l160-u160)/2
        scores.append([(zero-l50+radius)/pitch,(zero-u110-radius)/pitch,
                       (zero-(u160+l160)/2)/pitch])
    write(out,'图6-4四条红边量化界.csv',['中心列','首行','首行均值','次行均值','阈值',
          '行均值误差界','阈值误差界','边行号下界','边行号上界'],record)
    print('固定分批程序的八组定标，允许四条红边及背景的末次理想量化误差')
    print('三处直接读数范围',np.min(scores,0).round(7),np.max(scores,0).round(7))

if __name__=='__main__':
    from pathlib import Path
    import sys
    check_target(Path(sys.argv[1]),Path(sys.argv[2]))
