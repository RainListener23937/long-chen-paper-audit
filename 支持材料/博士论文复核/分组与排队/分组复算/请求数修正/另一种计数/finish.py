from build import *
from hashlib import sha256
import csv, numpy as np
base=Path(__file__).resolve().parents[1]
rd=base/'读数'
def read(p):return list(csv.reader(Path(p).open(encoding='utf-8-sig')))
report=read(rd/'全体对照.csv')[1:]
direct=read('direct.csv')
counts=read('counts.csv')
assert len(report)==len(counts)==29
assert counts==[r[1:] for r in report]
assert direct==[counts[i] for i in [25,21,27,28,26]]
tails=read('tails.csv')
assert len(tails)==240
assert [r[:3] for r in tails]==read(rd/'两档穷举.csv')[1:]
for p in [A/'proper.csv',Path('own.csv'),base/'logic.py',base/'sweep.cpp',rd/'全体对照.csv',rd/'两档穷举.csv']:
    print(sha256(p.read_bytes()).hexdigest(),p.name)
assert (A/'proper.csv').read_bytes()==Path('own.csv').read_bytes()
with open('对照核验.csv','w',encoding='utf-8-sig',newline='') as out:
    w=csv.writer(out)
    w.writerow(['限制','表数','210','1290','固定'])
    for r,line in zip(report,counts):w.writerow([r[0],line[0],*line[4::4]])
# Compare optional coefficient-normalized pass counts against direct enumeration.
scale=np.loadtxt('scale.csv',delimiter=',',dtype=np.int64)
assert np.all(scale[:,-1]&16)
raw={tuple(v[:-1]):int(v[-1]) for v in scale}
assert len(raw)==926562
assert sum(bool(v&1) for v in raw.values())==139290
assert sum(bool(v&256) for v in raw.values())==26496
sub=np.zeros((5,4),np.int64)
for line in Path('audit.in').read_text().splitlines():
    i,*v=map(int,line.split())
    flags=raw.get(tuple(v),0)
    sub[i]+=np.array([1,flags&1,(flags>>4)&1,(flags>>8)&1])
assert np.array_equal(sub,np.loadtxt('scale_direct.csv',delimiter=',',dtype=np.int64)[:,[0,1,5,9]])
print('29 x 13 count cells and 240 tails identical. Optional scale-normalized conditions independently verified.')


with open('按权重归一.csv','w',encoding='utf-8-sig',newline='') as out:
    cw=csv.writer(out)
    cw.writerow(['范围','表数','210','1290','固定'])
    cw.writerow(['全部',777600000,sum(bool(v&1) for v in raw.values()),len(raw),sum(bool(v&256) for v in raw.values())])
    for name,row in zip(['重排绝对差','两色转折不变','前六档不变','固定奇数档','各档绝对差不变'],sub):
        cw.writerow([name,*row])
assert tuple(sub[2])==(240,1,1,1)
