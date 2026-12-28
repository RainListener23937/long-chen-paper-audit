"""python3 -B 支持材料/复算附件/时延生成/流量反查/程序/segments.py .  需要 C++17 编译器。
分别搜索四段原图，仅在搜索结束后才比较结果。首项从 1 计。
"""
from pathlib import Path
from math import ceil, floor
from tempfile import TemporaryDirectory
from subprocess import run
import numpy as np
from red72 import pale, dark, z, x, ycoord, verify

# 每期蓝色中心各取最高、最低可落行。两者之间的空白也算可用。
limits = []
for u in x:
    rows, = np.nonzero(pale[260:351,ceil(u-1):floor(u+1)+1].max(axis=1)>=100)
    limits.append((rows.min()+259, rows.max()+261))
data = (z.astype(np.float64).tobytes() + np.array(limits,dtype=np.float64).tobytes()
        + pale[93:157].astype(np.uint8).tobytes() + dark[93:157].astype(np.uint8).tobytes())
with TemporaryDirectory() as tmp:
    exe = Path(tmp)/'segments'
    run(['c++','-O3','-std=c++17',Path(__file__).with_suffix('.cpp'),'-o',exe],check=True)
    out = run([exe],input=data,capture_output=True,check=True).stdout.decode('ascii')
print(out,end='')

lines = [s.split() for s in out.splitlines()]
blue = {}
red = []
for fields in lines:
    if fields[0]=='blue':
        group,rev,sign = map(int,fields[1:4])
        assert group not in blue and rev==0 and sign==1
        blue[group] = list(map(int,fields[6:]))
    if fields[0]=='red':
        assert int(fields[1])==1
        left,right = map(float,fields[2:4])
        red.append(list(map(int,fields[4:])))
    if fields[0]=='bounds':
        al,ar,bl,br = map(float,fields[1:])
        assert .935<al<=.94<=ar<.945 and .045<bl<=.05<=br<.055

assert len(blue)==3 and len(red)==1
ids = np.array(blue[1]+blue[2]+blue[3])
assert len(ids)==72 and np.array_equal(ids[:48],red[0])
start=red[0][0]-1
# 对前 48 个源项反算 h 的最大区间，并检查区间两侧给出相同的连续 72 项。
interval = np.arange(start,red[0][-1])
assert left==max(abs(z[ids[:48]-1]))
assert right==min(abs(z[np.setdiff1d(interval,ids[:48]-1)]))
small = np.flatnonzero(abs(z[start:])<=left)+start+1
large = np.flatnonzero(abs(z[start:])<right)+start+1
n = int(np.flatnonzero(small!=large[:len(small)])[0])
assert n>=72 and np.array_equal(small[:72],ids)
print('给定红线前 48 项后，所有可用截点下相同的源项数',n)
print('第 49 至 72 项与单查末两小时蓝线一致', np.array_equal(small[48:72],blue[3]))
print('红线前四小时反查像素数',int((dark[93:157,86:215]>=50).sum()))
print('三参数各限两位小数时，按原图重查实解')
assert .19<left<.20<=right<.21
verify(.20,1,start+1)
