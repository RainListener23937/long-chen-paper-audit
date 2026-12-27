"""图 6-4 红线和蓝线错两档的事后检验。
运行 python3 -B lag64.py 论文目录或文献1的PDF [输出目录]。
通过 PYTHONPATH 导入复核目录内的 first64.py、check_fig64.py、centers.py，依赖 NumPy、Pillow、pypdf。
"""
import itertools
from math import gcd
from pathlib import Path
import sys
import numpy as np
from check_fig64 import get_columns, paths, coverage, table
from centers import prepare, collect, fit, NAMES
from first64 import axes

# 名称按原图颜色，即黑、红、蓝。位移 t 为第一条曲线的序号减第二条的序号。
PAIR = (1, 2, 2, 1, 2)
I = np.arange(6)


def decode(n, cal, d, c):
    """各段独立按明暗检索递增整数折线，端点颜色只用于认出曲线。"""
    X, cols, _ = get_columns(n, cal)
    raw = paths(d, cal, X, cols, 50)
    ret = {}
    for values in raw:
        if values[0] == 0:   # 末段沿横轴的 0 到 1，不能连接前三条正值递增曲线
            continue
        x = round(X[-1])
        y = round(cal[3] + cal[2]*values[-1])
        hue = c[y, x]
        k = 0 if abs(hue) <= 10 else 1 if hue > 0 else 2
        assert k not in ret
        ret[k] = values
    print('折线列', cols[0], cols[-1], '末端分色列', round(X[-1]), '候选', raw)
    return np.array([ret[k] for k in range(3)])


def rules(limit, expand=False):
    for j, k in itertools.combinations(range(3), 2):
        for t in range(-2, 3):
            for a in range(1, limit+1):
                for b in range(-limit, limit+1):
                    if b and gcd(a, b) == 1 and (expand or min(a, abs(b)) == 1):
                        yield j, k, t, a, b


def combine(Y, rule):
    j, k, t, a, b = rule
    i = np.arange(max(t, 0), Y.shape[1]+min(t, 0))
    return a*Y[j, i]+b*Y[k, i-t]


def line(z, denom=1):
    x = np.arange(len(z))
    xc = x-x.mean()
    B = (xc @ z)/(xc @ xc)
    A = z.mean()-B*x.mean()
    rms = np.sqrt(np.mean((z-A-B*x)**2))/denom
    return rms, A, B


def screen(Y, limit=4, expand=False):
    rows = []
    for rule in rules(limit, expand):
        rms, A, B = line(combine(Y, rule), rule[3]+abs(rule[4]))
        rows.append((rms, rule, A, B))
    return sorted(rows)


def summary(label, rows, full):
    pos = next(i for i, r in enumerate(rows) if r[1] == PAIR)
    alt = next(i for i, r in enumerate(rows) if r[1][:3] != PAIR[:3])
    print(label, '种数', len(rows), '红蓝错两档系数1、2名次', pos+1)
    for index in sorted(set([0, 1, pos, alt, *range(pos)])):
        rms, rule, A, B = rows[index]
        Z = combine(full, rule)
        residual = Z[-2:]-A-B*np.arange(len(Z)-2, len(Z))
        j, k, t, a, b = rule
        print(index+1, rule, '标准化均方根', round(rms, 6), '截距斜率', round(A, 6), round(B, 6),
              '最后两对的组合残差', residual.round(4))
        yield [label, len(rows), index+1, NAMES[j], NAMES[k], t, a, b,
               f'{A:.6f}', f'{B:.6f}', f'{rms:.6f}', *[f'{r:.6f}' for r in residual]]


def split_sensitivity(n, gray, d, V):
    # 再查完整和逐一删刻度共 18 种定标。先取最低门限的全部解，再依次提高门限。
    sizes=[]
    for omit in range(-1,17):
        grid=axes(gray,omit,90)
        for start,end in [(0,6),(6,8)]:
            X,x,_=get_columns(n[start:end],grid)
            candidates={p:min(coverage(d,grid,X,x,p)) for p in paths(d,grid,X,x,40) if p[0]>0}
            for level in (40,45,50,51,52):
                got={p for p,contrast in candidates.items() if contrast>=level}
                base={tuple(r) for r in V[:,start:end]}
                if start==0:
                    sizes.append([level, len(got)])
                    missing=set() if level<=51 else {tuple(V[1,:6])}
                    assert base-got==missing
                    assert all(p[2:]==tuple(V[0,2:6]) for p in got-base)
                else:
                    assert got==base
    print('切分后前六档在不同定标下的解数，依次为门限、解数、出现次数')
    for row in sorted(set(map(tuple,sizes))):
        print(*row,sizes.count(list(row)))
    print('40 至 51 的所检门限下，前六档变化仅涉及黑线的最前两项。52 时红线没有完整路径。')


def split_lobes(d, c, level, hue):
    # 对 110 到 130 的末段，红蓝交叠严重。只保留两束已经分开且色差反向的列。
    out = []
    for x in range(800, 818):
        y = np.flatnonzero(d[797:829, x] >= level)+797
        blobs = []
        for r in np.split(y, np.flatnonzero(np.diff(y) > 1)+1):
            if not len(r):
                continue
            w = d[r, x]-5
            if sum(w) >= 65 and max(w) >= 35:
                blobs.append((w @ r/sum(w), w @ c[r, x]/sum(w)))
        if len(blobs) == 2 and blobs[0][1] < -hue and blobs[1][1] > hue:
            out.append([x, blobs[1][0], blobs[0][0]])
    assert len(out) >= 2
    return np.array(out)


def real_pairs(pool, cal, lobes, n):
    # 前五档和最后两档只用各自线身。第六档只从左侧外推，不读 130 到 160 的过渡段。
    train = fit(pool[pool[:, 1] < 4], n, cal)
    test = fit(pool[pool[:, 1] == 6], n, cal)
    sx, bx, sy, by = cal[:4]
    fraction = (lobes[:, 0]-bx-110*sx)/(20*sx)
    start = train[1:, 4]
    train[1:, 5] = np.median(start+((lobes[:, 1:]-by)/sy-start)/fraction[:, None], axis=0)
    return np.r_[train[1, 2:6], test[1, 6:]], train[2, :6]


def sensitivity(n, gray, d, c, cal, F, L, out):
    rows = []
    rows2 = []
    for level, margin, hue in itertools.product((12, 15, 20), (7, 8, 9), (3, 5)):
        pool = collect(90, n, d, c, cal, level, margin, hue)
        lobes = split_lobes(d, c, level, hue)
        for omit in range(-1, 17):
            f, l = real_pairs(pool, axes(gray, omit, 90), lobes, n)
            assert np.array_equal(np.rint(f), F) and np.array_equal(np.rint(l), L)
            s = f+2*l
            _, intercept, slope = line(s[:4])
            errors = intercept+slope*I[-2:]-s[-2:]
            rows.append([line(s, 3)[0], 2*s[1]-3*s[2]+s[4], *errors, np.max(abs(s-81-94*I))])
            rows2.append([level,margin,hue,omit,*[f'{w:.7f}'for w in (*rows[-1],l[0])]])
            if (level, margin, hue, omit) == (15, 8, 3, -1):
                print('实数中心第六档用列', lobes[:, 0], '红蓝值', f.round(4), l.round(4))
    table(out, '图6-4线身核对.csv',['亮度差','标记距离','通道差','所删网格','组合均方根','三点组合','预测160误差','预测190误差','最大偏差','首档蓝线'],
          rows2)
    print('实数中心共', len(rows), '组。依次为标准化均方根，三点组合，预测160、190的误差，距固定线最远值')
    print('最小', np.min(rows, axis=0), '最大', np.max(rows, axis=0))



def forecast_controls(V, train_rules):
    # 能用前六档一次外推两档的只有位移绝对值为 2 的候选。
    rows = []
    for rms, rule, A, B in train_rules:
        j, k, t, a, b = rule
        if abs(t) != 2:
            continue
        coeff = a if t == 2 else b
        e = (combine(V, rule)[-2:]-A-B*I[-2:])/coeff
        rows.append((rms*(a+abs(b))/abs(coeff), np.sqrt(np.mean(e**2)), rule))
    by_train = sorted(rows)
    by_test = sorted(rows, key=lambda row:row[1])
    ranks = [next(i for i, row in enumerate(ranking, 1) if row[2] == PAIR)
             for ranking in (by_train, by_test)]
    print('可外推两档的候选数',len(rows),'按被预测分数的均方根，训练和末两档的排名',ranks,
          '末两档前两名', by_test[:2])


def continuous_controls(V):
    # 不指定倍数，比较全部六个有方向的两档位移。遍历任意四对拟合、另外两对检验。
    for target, origin in itertools.permutations(range(3), 2):
        red = V[target, 2:]
        blue = V[origin, :6]
        A = np.column_stack([np.ones(6), I, blue])
        errors, fixed = [], []
        for take in itertools.combinations(range(6), 4):
            train = np.isin(I, take)
            assert np.linalg.matrix_rank(A[train]) == 3
            coeff = np.linalg.lstsq(A[train], red[train], rcond=None)[0]
            residual = A @ coeff-red
            errors.extend(abs(residual[~train]))
            affine = np.polyfit(I[train], (red+2*blue)[train], 1)
            fixed.extend(abs((np.polyval(affine,I)-red-2*blue)[~train]))
            if take == (0,1,2,3):
                print('不指定倍数', NAMES[origin], '推', NAMES[target], '前四对拟合参数',
                      coeff.round(6), '末两对误差', residual[-2:].round(6))
        print('遍历 15 次留两对，绝对误差均值和最大值，自由系数',
              round(np.mean(errors),5),round(max(errors),5),'固定系数负二',
              round(np.mean(fixed),5),round(max(fixed),5))


def derivation(F, L):
    # 误差按左式减右式。两个整数向量同时消掉常数、序号和蓝线，给出直接预测红线的误差下界。
    for w in (np.array([0,-3,7,0,-9,5]), np.array([5,-34,41,0,-12,0])):
        assert sum(w) == w @ I == w @ L == 0
        print('任意实系数由蓝推红，权重',w,'误差下界',w @ F,'/',sum(abs(w)))
        assert 2*(w @ F) > sum(abs(w))
    e = 46*F+98*L-3705-4532*I
    assert max(abs(e)) == 41
    w = np.array([8,-38,41,0,-11,0])
    assert sum(w) == w @ I == w @ F == 0 and w @ L == 41 and sum(abs(w)) == 98
    print('两种方向均达到极小最大误差，46F+98L-3705-4532i',e)
    # 一个更小分母的反向舍入例。所有六对一起解得，不能当作留出预报。
    rev = 564+692*I-7*F
    assert np.array_equal((2*rev+15)//30, L)
    print('15L-(564+692i-7F)',15*L-rev)
    # 寻找由红推蓝、四舍五入得到前 k 点的首个正整数公分母。
    # 2D*L-D ≤ 2(A+B*i-C*F) < 2D*L+D，候选 |C|≤D。
    for k in (4,5,6):
        solutions = []
        for D in range(1,16):
            for C in range(-D,D+1):
                w = D*L+C*F
                lo = (w[k-1]-w[0]-D)//(k-1)
                hi = (w[k-1]-w[0]+D)//(k-1)
                for B in range(lo,hi+1):
                    delta = w[:k]-B*I[:k]
                    for A in range(max(delta)-D//2,min(delta)+(D-1)//2+1):
                        pred = (2*(A+B*I-C*F)+D)//(2*D)
                        assert np.array_equal(pred[:k],L[:k])
                        solutions.append((int(A),int(B),int(C),int(D), (pred-L).tolist()))
            if solutions:
                break
        print('前',k,'对的最小分母解，依次为 A B C D 和舍入后误差',solutions)


def run(path, out):
    out.mkdir(parents=True, exist_ok=True)
    n, gray, d, c, cal = prepare(path, 90)
    assert np.array_equal(n, [7, 30, 50, 70, 110, 130, 160, 190])
    # 先只读至 130 档的曲线。各候选的可用点数为 6-|t|。
    train = decode(n[:6], cal, d, c)
    small, wide = screen(train), screen(train, 8, True)
    score, choice, A, B = small[0]
    assert choice == PAIR
    pred = A+B*I[-2:]-2*train[2, -2:]
    print('前六档选出的线性式', choice, A, B, '红线末两档外推', pred)
    test = decode(n[6:], cal, d, c)
    V = np.c_[train, test]
    coarse = screen(V)
    scans = [('前六档',small), ('全八档',coarse), ('去首档',screen(V[:, 1:])),
             ('前六档扩展',wide), ('全八档扩展',screen(V, 8, True))]
    rows = [r for label, ranking in scans for r in summary(label, ranking, V[:, 1:] if label == '去首档' else V)]
    table(out, '图6-4错档筛选.csv',
          ['取值范围','候选数','排名','第一条','第二条','第一条序号减第二条序号','第一系数','第二系数',
           '截距','斜率','按系数绝对值之和归一的均方根','倒数第二对组合残差','末对组合残差'], rows)
    forecast_controls(V, small)
    forecast_controls(V, wide)
    continuous_controls(V)
    F, L = V[1, 2:], V[2, :6]
    derivation(F,L)
    S = F+2*L
    for q in (I, n[2:], n[:6]):
        err = S-np.polyval(np.polyfit(q,S,1),q)
        print('采用横坐标',q,'标准化均方根',round(np.sqrt(np.mean(err**2))/3,6))
    error = S-81-94*I
    # 三处的对照给出最大误差下界。固定线 81+94i 达到下界。
    assert 2*S[1]-3*S[2]+S[4] == -6 and max(abs(error)) == 1
    print('组合', S, '相邻增量', np.diff(S), '距 81+94i 的偏差', error)
    print('不用首档，三处对照为', 2*S[1]-3*S[2]+S[4])
    print('首档各自上下改 1，前六档首位仍是该式的组合数',
          sum(screen(train+np.outer(shift, [1,0,0,0,0,0]))[0][1]==PAIR
              for shift in itertools.product((-1,0,1),repeat=3)), '/27')
    table(out, '图6-4错两档.csv', ['序号i','红线请求数','红线','蓝线请求数','蓝线','红加两倍蓝',
          '相对81加94i的偏差','前六档直线反推红值','红线反推值减读数'],
          zip(I, n[2:], F, n[:6], L, S, error, A+B*I-2*L, A+B*I-S))
    # 两列均改小数，再取整会得到完全相同的整数表。改法使平方改变量之和最小。
    f, l = V[1].astype(float), V[2].astype(float)
    f[2:] -= error/5
    l[:6] -= 2*error/5
    assert np.allclose(f[2:]+2*l[:6], 81+94*I)
    assert np.array_equal(np.rint(f), V[1]) and np.array_equal(np.rint(l), V[2])
    X, x, _ = get_columns(n, cal)
    for name, z in [('红', f), ('蓝', l)]:
        contrast = coverage(d, cal, X, x, z)
        print('先满足等差再取整的实数例', name, z, '最小亮度差', min(contrast),
              '低于50的列数', int(sum(contrast < 50)), '/', len(x))
    # 另给一组存在性反例。约束 F+2L 取定的直线，沿折线逐段选取落在墨迹内的小数。
    # 直接验证有理数等式和整图覆盖，无须重跑寻找反例时的尝试。
    R = np.array([12000,28000,58120,110270,139700,167000,184110,204600])
    B = np.array([11490,32395,64660,97990,136415,173150,198000,220000])
    assert np.array_equal(R[2:]+2*B[:6], 81100+93960*I)
    assert np.array_equal((R+500)//1000, V[1]) and np.array_equal((B+500)//1000, V[2])
    valid = []
    for omit in range(-1,17):
        grid = axes(gray,omit,90)
        X0, x0, _ = get_columns(n,grid)
        low = [min(coverage(d,grid,X0,x0,y/1000)) for y in (R,B)]
        valid.append(min(low)>=50)
        if omit == -1:
            print('实数反例 81.1+93.96i，逐列最低亮度差',low)
            assert valid[0]
    print('删一条定标线后反例仍通过的组数',sum(valid[1:]),'/17')
    split_sensitivity(n,gray,d,V)
    sensitivity(n, gray, d, c, cal, F, L, out)


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv)>2 else Path('.'))
