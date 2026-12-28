"""图 6 换序、换精度等对照及跨组源序号。仅使用同目录的重建参数。

先运行 check6.py --cells 核对原件。这里将已通过核对的画面当作参照，
不反复读取论文。若给出 --images 新目录，另输出海报和报告用的绘图区。
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from replay import (normal5, samples, panel6, BLOCK, MU, SIG, CUT,
                    N, POS, CODES, PROFILES, heights)
from check6 import project, SLOTS, VISIBLE
from density7 import knots


def draw(runs, exact=True):
    return [panel6(p, [t for t,ix in runs[5*p:5*p+5]], exact) for p in range(4)]


def experiments(z, base):
    yield '原规则', base, True
    z_old = normal5(27*N,published=True)
    alternate = [samples(z_old,i) for i in range(20)]
    for i,((a,ka),(b,kb)) in enumerate(zip(base,alternate)):
        assert np.array_equal(ka,kb)
        for j in np.where(a!=b)[0]:
            print('替换分层表', 'abcd'[i//5], PROFILES[i%5],
                  '源序号',ka[j]+1,'保留后',j+1,'时延',a[j],b[j])
        assert np.array_equal(knots(a,i//5)[0],knots(b,i//5)[0])
    yield '替换分层表（图7节点也不变）', alternate, True
    for places in [4, 6, 7, None]:
        yield f'{places}位' if places else '不舍入', [
            samples(z,i,places) for i in range(20)], places == 4
    yield '先舍入再筛选', [samples(z,i,first_round=True) for i in range(20)], True
    for lag in (1, 13, 1000):
        yield f'保留后循环左移{lag}项', [
            (np.roll(t,-lag),np.roll(ix,-lag)) for t,ix in base], True
    yield '保留后全部倒序', [(t[::-1],ix[::-1]) for t,ix in base], True
    yield '各多跳一整块', [samples(z,i,shift=N) for i in range(20)], True
    changed = {6:1.736, 10:1.684}
    yield '中心换成表值', [samples(z,i,center=changed.get(i)) for i in range(20)], True


def explain(z, base, ref):
    all_ids = np.concatenate([ix for t,ix in base])
    _, counts = np.unique(all_ids,return_counts=True)
    print('不同源序号数',len(counts),'分别出现一、二、三次',np.bincount(counts)[1:].tolist())
    same, diff = [], []
    for i in range(20):
        for j in range(i+1,20):
            overlap = np.intersect1d(base[i][1],base[j][1],assume_unique=True)
            if not overlap.size:
                continue
            (same if BLOCK[i] == BLOCK[j] else diff).append((i,j,len(overlap)))
    print('相同块号共用的源项（组号从 0 起）',same)
    print('不同块号仍共用的源项',diff)
    print('源序号 z 面板 配置 组内序号 未取整时延 取整后时延 列号 高度 中心是否可见')
    for k in [74658,85500,97938,108558,108610,109129,131636,213558]:
        for i,(t,ix) in enumerate(base):
            j = np.searchsorted(ix,k-1)
            if j==len(t) or ix[j]!=k-1:
                continue
            p,a = divmod(i,5)
            x,h = POS[j],heights(t[j],p)
            print(k,f'{z[k-1]:.12f}','abcd'[p],PROFILES[a],j+1,
                  f'{MU[i]+SIG[i]*z[k-1]:.10f}',t[j],x,h,
                  '是' if SLOTS[h,x+5] and ref[p][h,x+5]==CODES[a] else '否')
    for p in range(4):
        blue, green = (base[5*p+i][0].mean() for i in (1,2))
        print('abcd'[p],'蓝较绿减少的比例（以绿为分母）',f'{100*(green-blue)/green:.5f}%')


def savepic(out, p, name, pic):
    # 只画散点区，不绘图例文字。图例所盖之处置白，保留原像素方向。
    rgb = np.rint(project(pic)).clip(0,255).astype(np.uint8)
    rgb[~VISIBLE] = 255
    Image.fromarray(rgb[::-1]).save(out/f'图6{"abcd"[p]}{name}.png')


def main(out):
    if out is not None:
        out.mkdir(parents=True,exist_ok=False)
    z = normal5(28*N)
    print('开头 15 项取小数点后四位',np.round(z[:15],4))
    base = [samples(z,i) for i in range(20)]
    ref = draw(base)
    explain(z,base,ref)
    print('试验 改变源序号的组数 a、b、c、d 面板不同色格数 合计')
    for name,runs,exact in experiments(z,base):
        panels = draw(runs,exact)
        mismatches = []
        for p,pic in enumerate(panels):
            mismatches.append(int(np.count_nonzero((pic[:734]!=ref[p][:734])&SLOTS)))
            if out is not None and name in ('原规则','保留后全部倒序'):
                savepic(out,p,'正序' if name=='原规则' else '倒序',pic)
        change = sum(not np.array_equal(i1,i2) for (_,i1),(_,i2) in zip(runs,base))
        print(name,change,*mismatches,sum(mismatches))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images',type=Path)
    main(parser.parse_args().images)
