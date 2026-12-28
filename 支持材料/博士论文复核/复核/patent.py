"""学位论文扫描页人工转写与申请公布稿逐段比对，以及独立计算两步调度。"""
from pathlib import Path
import re, sys, math, csv, hashlib
from itertools import product
import pypdfium2 as pdf
originals = Path(__file__).resolve().parents[3] / '论文与专利'
thesis, = originals.glob('文献1_*.pdf')
assert hashlib.sha256(thesis.read_bytes()).hexdigest() == '047427af3179b48af66e1686d1562173a94dbd3fd1efb8bb0295299d268beeb9'
src, = originals.glob('*CN109783235A_*.pdf')
assert hashlib.sha256(src.read_bytes()).hexdigest() == '2534088166a2a05989e7d97d414e67aced9aa3e877a95553e8a05d293bdf70e7'
doc = pdf.PdfDocument(src)
# 从论文印刷第69页第5.5.3.1节逐行按图转录。
a="""目前已经有很多成熟的调度算法，如：轮转调度算法，最小连接调度算法、
加权轮转调度算法、目的地址散列调度算法等，本文提出的是基于最大熵理论的
资源均衡分配策略，即以熵值的变化为服务请求调度的依据，最终达到系统熵值
最大化的目标。在负载均衡器从监控节点获得各服务器节点的相对负载率以及系
统熵值之后，在下次调度前，先根据需要调度的服务请求去计算调度到各服务器
节点后熵值的变化，然后选择一个系统熵值增加且增量最大化的服务器作为服务
请求调度的目标机器完成本次的调度，这样在每次调度的时候都保证系统熵值是
增加且最大，在完成服务请求调度后，系统熵值就增加到最大值，根据前述的性
质5.2可知，此时系统达到负载最均衡的状态，此调度算法可以保证系统在较快
的时间内达到负载均衡，避免服务器资源的浪费。""".replace('\n','')
def extract(page,num):
    page_obj=doc[page-1]
    txt=page_obj.get_textpage().get_text_bounded()
    return ''.join(txt.split(f'[{num:04d}]')[1].split(f'[{num+1:04d}]')[0].split())
def han(s):
    return ''.join(re.findall('[一-鿿]',s))
b=extract(9,91)
# 论文第 62 页第 5.3.3 节首段，含句末标点。
a2='信息熵方法能够客观地确定权重，权重的确定依据指标的变异性。指标值的变异程度越大，说明这个指标起到的作用越大，则这个指标的信息熵越小，其权重越大；反之，指标值的变异程度越小，说明这个指标的作用越小，则这个指标信息熵越大，其权重越小。权重大小与信息熵大小成反比关系，与指标的变异程度成正比关系。'
b2=extract(5,28)
# 论文第 67 至 68 页，从性质 5.1 开始，至性质 5.4 末尾，含中间三段解释。
a3=[
'性质5.1负载均衡总是朝着熵增大的变化趋势去发展，即熵增加的变化途径决定了负载均衡的途径。',
'因为熵表示物质混乱程度，熵值的增加代表物质趋于稳定，而负载均衡的目标就是负载的平均分配，所以熵值的增加可以达到负载均衡的目标，所以熵增加的变化途径也就是负载均衡趋于分布均匀的途径。',
'性质5.2当且仅当负载完全均衡时，熵值达到最大，即熵最大值的状态就是系统负载最均衡的状态。',
'由性质5.1可以得出负载均衡总是朝着熵增大的变化趋势去发展，所以当负载均衡达到完全均衡的时候，熵值增加到最大值。',
'性质5.3熵值的变化规律呈现出先递增，达到一个最大值稳定一段时间后，再递减。',
'在系统的开始阶段，负载开始被调度的时候，集群的负载分布是不均衡的，所以此时的熵值较小，随着时间的推移，负载被平均的分配到各个服务器上，系统达到平衡，熵值达到最大值，但由于服务请求的差异性，有些服务器的任务执行完毕，而有些还仍在执行，就使得平衡状态被破坏，系统负载分布不平均，熵值由最大值逐渐减少。',
'性质5.4最大相对负载率随着熵值得递增而递减，当且仅当负载完全均衡时，熵值达到最大值。']
b3=[extract(8,i) for i in range(71,78)]
assert a[:279]+a[281:]==b and a[279:281]=='5.'
assert a2==b2
assert [re.sub(r'^性质([1-4])',r'性质\1：',z.replace('性质5.', '性质')) for z in a3]==b3
for label,left,right in [('第 62 页 [0028]',a2,b2), ('第 67 至 68 页 [0071] 至 [0077]', ''.join(a3), ''.join(b3)), ('第 69 页 [0091]',a,b)]:
    assert han(left)==han(right)
    print(label, '论文字符数',len(left), '申请字符数', len(right), '相同汉字数', len(han(left)))

# 先去掉固定的版面文字，让跨页的 [0005]、[0087] 连起来。
def body_text(page):
    p = doc[page - 1]
    raw = ''.join(p.get_textpage().get_text_bounded().split())
    footer = f'说明书{page - 2}/7页{page}CN109783235A{page}'
    assert raw.endswith(footer), (page, raw[-35:])
    return raw.removesuffix(footer)


body = ''.join(body_text(i) for i in range(3, 10))
parts = re.split(r'\[(\d{4})\]', body)
assert list(map(int, parts[1::2])) == list(range(1, 94))
paras = dict(zip(map(int, parts[1::2]), parts[2::2]))
paras[5] = paras[5].removesuffix("发明内容")
paras[20] = paras[20].removesuffix("具体实施方式")
assert paras[28] == b2 and paras[91] == b
assert [paras[k] for k in range(71, 78)] == b3

# 第 56 页末段首句。weights 和 phases 的第一行分别止于第 62 页和第 68 页末。
background = (
    '通过以上分析发现在现有的研究工作中，静态分配策略无法满足资源负载的动态变化需求；'
    '动态分配策略大多数仅考虑了资源的某一个属性，并不能很好的反应资源的实时负载情况和资源的差异性；'
    '将人工智能技术和控制理论引入到负载均衡的求解过程中，使得计算过程过于复杂，加重了系统负担。'
)
weights = (
    '由上述定义可知，当某属性的值一致性越高，信息熵确定的权重值会越小，'
    '即此属性对总值的影响程度越低；反之，某个属性值差别越大，信息熵确定的权重值越大，'
    '此属性对总值的影响度越高。因此，基于信息熵的权值优化算法使得权值的确定更加客观、准确，其计算结果与实际认知基本一致。'
)
phases = (
    '为了达到负载均衡的目标，可以分为两个阶段进行：第一阶段是在服务请求调度的时候，根据调度策略将服务请求分配到相应的服务器上面，使系统达到平'
    '衡；第二阶段是在请求全部分配完成之后，进行局部的调整，将负载过重的服务器节点上的服务请求迁移到负载较轻的服务器节点上，使系统达到平衡。'
)
assert weights[32:34] == '，即' and phases[67:69] == '平衡'
for pages, n, text, count, nhan in [
    ('56', 5, background, 132, 125),
    ('62–63', 39, weights, 131, 119),
    ('68–69', 89, phases, 135, 126),
]:
    assert text == paras[n] and (len(text), len(han(text))) == (count, nhan)
    print(f'第 {pages} 页 [{n:04d}]，共 {count} 字符逐位相同，含 {nhan} 个汉字')
assert '而有些还仍在执行' in a3[5] and '而有些还仍在执行' in paras[76]
selected = [background, a2, weights, ''.join(a3), phases, a]
assert sum(len(han(t)) for t in selected) == 1232
print('六处选段汉字数', [len(han(t)) for t in selected], '合计 1232。下列对照另列，不累加。')

# 第 55 页第 1 段后半和第 2 段开头。检查 [0020] 中两种“为目标”如何落在同一句。
left = '因此，在充分考虑服务器的差异性和负载的动态变化情况下，以资源分配的均衡性为目标，'
middle = '开展针对资源分配的理论模型和分配策略的研究不仅具有重要的学术意义，而且具有更高的应用价值。本章'
right = '通过引入熵的概念，研究熵与负载均衡的内在联系，以资源的均衡性分配为目标，提出了'
assert (len(left), len(middle), len(right)) == (40, 47, 39)
assert paras[20].count(left + right) == 1 and (left + right).count('为目标') == 2
print('第 55 页 40 + 47 + 39 个字符，[0020] 中前 40 与后 39 直接相连，起点从 1 算为', paras[20].index(left + right) + 1)

# 第 71 页上部的性质回指与第 5.6 节的两段小结。逐段对照先前页，避免把复述另计。
repeated = [
    (67, a3[4], '熵值的变化规律呈现出先递增，达到一个最大值稳定一段时间后，再递减', 32),
    (55, right, '熵的概念，研究熵与负载均衡的内在联系，以资源的均衡性分配为目标，提出了', 35),
    (56, background,
     '静态分配策略无法满足资源负载的动态变化需求；动态分配策略大多数仅考虑了资源的某一个属性，'
     '并不能很好的反应资源的实时负载情况和资源的差异性；将人工智能技术和控制理论引入到负载均衡的求解过程中，'
     '使得计算过程过于复杂，加重了系统负担。', 114),
]
for page, original, excerpt, size in repeated:
    assert len(excerpt) == size and original.count(excerpt) == 1
    print(f'第 71 页有 {size} 个字符与第 {page} 页相同，起于“{excerpt[:6]}”。')

# 下标按申请文字层展成普通字符。逐项核对局部改动，要求改后整段与申请相同。
def check_edits(page, n, text, edits):
    out = text
    for old, new in edits:
        assert out.count(old) == 1, (n, old)
        out = out.replace(old, new)
    assert out == paras[n], (page, n, out, paras[n])
    print(f'第 {page} 页 [{n:04d}]，两边字符数 {len(text)}、{len(out)}，改动', edits)


check_edits(55, 3,
    '资源分配通常是以最大化资源利用率为目标，达到均衡分配负载的目的。最早的负载均衡技术是基于DNS的负载均衡，'
    '它是一种简单有效的方法，但是由于其并没有考虑服务器的性能和实时的负载情况，在服务器存在差异性和负载变动较快时，其负载均衡效果并不理想。',
    [('资源分配', '任务调度')])
check_edits(61, 24,
    '为了信息获取的方便和突出研究的重点，本文选取服务器节点的CPU使用率、内存使用率以及磁盘空间使用率作为评价节点负载的指标，'
    '这3项指标均与负载水平成正比，节点的负载评价就是这些指标综合作用的结果，同时，为了体现各项指标对负载状态的影响程度，'
    '为每一项指标赋予一个权重系数，表示各个负载信息在综合负载中的权重和灵敏度。不妨用si表示系统中服务器中的某一台服务器节点，'
    '用C(si)、M(si)和H(si)分别表示服务器节点的CPU利用率、内存利用率以及磁盘空间利用率，用L(si)表示该节点的实时负载情况，则L(si)可以用下式来表示：',
    [('本文', '本发明'), ('不妨', '')])
check_edits(61, 26,
    '其中，k1k2k3分别表示节点CPU利用率、内存利用率以及磁盘空间利用率在节点负载计算过程中所占的权重值。'
    '从上式不难看出，权值大小的选择在一定程度上将直接影响节点负载的计算值，进而影响负载均衡策略的分配结果。'
    '传统的做法是根据管理者的经验进行设定，这种做法具有很大的主观性，为负载均衡的分配带来了不确定性，同时，'
    '权值一旦设定好，就很难进行修改，无法满足服务器动态变化的需求，因此，本文提出一种基于信息熵的权值优化算法，使得权值的确定更加客观、准确。',
    [('k1k2k3', 'k1、k2、k3'), ('本文提出一种', '本发明研究的')])
check_edits(65, 42,
    '负载均衡的目的就是使得负载分布均匀，于是本文将热力学中熵的概念引入到负载均衡的研究中，利用最大熵原理研究资源分配问题。对负载均衡中的相关概念重新定义如下：',
    [('本文', '本发明'), ('资源分配', '负载均衡调度')])
check_edits(66, 58,
    '定义5.5（负载均衡目标）负载均衡的目标就是朝着熵递增的方向发展，负载均衡总是朝着熵值变大的趋势去进行，'
    '熵值越大，负载分布越均匀，当集群中的负载完全均匀分布的时候，熵值达到最大。即寻找一组pi的概率分布，使得其分布尽可能均匀，以获得熵值H(t)在约束条件下的最大化求解。',
    [('定义5.5（负载均衡目标）', '定义4(负载均衡目标)')])
assert len(paras[58].split(')', 1)[1]) == 122
check_edits(68, 87,
    '通过以上定义、性质以及定理可以看出，熵可以作为衡量负载均衡程度的一个很好的量度，而最大熵原理又可以准确表明负载均衡的目标，'
    '所以本文提出基于最大熵原理的负载均衡策略，即朝着熵增大的变化趋势，可以使得系统的负载在较短的时间内达到平衡，'
    '当系统熵值达到最大时，各个服务器的负载分布均匀，从而充分利用服务器资源，避免负载分配不均造成的系统资源的浪费。',
    [('本文提出', '本发明提出一种'), ('负载均衡策略', '负载均衡调度方法')])
migration = (
    '由于服务请求具有的差异性，完成请求所需的时间不一样，有些服务请求完成了，而有些扔还在进行，就导致各服务器节点的相对负载率发生变化，造成熵值的变化。'
    '根据性质5.3可知此时熵值将减少，意味着系统的负载变得不均衡，需要对负载进行重新分配，也就是对负载进行迁移，以使其重新趋于平衡。'
    '而负载迁移需要占用一定的系统资源和消耗系统时间，若任意无规则的迁移则会得不偿失，不仅不会改善系统的负载情况，反而会加重系统的负担。'
    '因此，何时进行负载迁移是问题的关键。本文研究的是基于熵最大原理的负载均衡策略，所以将熵值作为负载是否迁移的判断条件。'
)
check_edits(69, 93, migration, [('扔', ''), ('性质5.3', '性质3'), ('本文研究', '本发明提出'),
                                ('的是基于', '的是一种基于'), ('负载均衡策略', '负载均衡调度方法')])
assert len(phases + a + migration) == len(paras[89] + paras[91] + paras[93]) == 731
print('第 5.5.3 节前三段正文与 [0089]、[0091]、[0093]，分别为 135+336+260 和 135+334+262。')


# 步骤标签不计。论文第 69 页下部 2）起，跨页接第 70 页第一行，至 5.5.4 标题前。
step2 = '''用此时系统的熵值H(t)同阈值H°进行比较：
①若H(t)＜H°，则说明此时系统负载平衡状态不好，需要进行负载迁移。
将相对负载率pi≥p̄的服务器节点按pi的值降序组成队列Qs，即需要进行负载迁
移的服务器队列；将pi＜p̄的服务器节点按pi的值升序组成队列Qt，即可以接收
负载的服务器队列，转向3）执行迁移操作；
②若H(t)≥H°，则说明此时系统负载较均衡，不需要进行迁移，查看是否
有新的服务请求需要调度，若没有则返回1）重新计算下一时刻；否则，转向4）
执行服务请求调度操作；'''
step3 = '''依次遍历Qs和Qt队列，取出节点S和T，在保证迁移之后系统熵值增加
的前提下，将S上的负载迁移到T上，对于节点S，若迁移之后pi＜p̄则结束，
从Qs队列中删除该节点S；对于节点T，若迁移之后pi≥p̄则结束，则从Qt队列
中删除该节点T，直到其中某个队列为空时，该次迁移结束，返回1）；'''
step4 = '''此时需要对新的服务请求进行调度，按相对负载率pi升序排列组成队列
Q，扫描队列Q上的服务器节点，找出该任务放置后熵值增加且最大的节点S，
若节点S存在，则将服务请求调度到节点S上，完成服务请求调度，返回1）。'''

# 第 2 页权利要求 1 和第 4 页说明书的相同步骤只比较一次。
page2 = doc[1]
claim = ''.join(page2.get_textpage().get_text_bounded().split())
steps = re.split('步骤[234]：', claim.split('权利要求书1/1页')[0])[1:]
assert len(steps) == 3
assert ''.join(f'步骤{i}：{t}' for i, t in enumerate(steps, 2)) == ''.join(paras[i] for i in range(14, 19))
for i, (paper, app) in enumerate(zip((step2, step3, step4), steps), 2):
    shortened = paper.removeprefix('此时需要') if i == 4 else paper
    stripped, n = re.subn(r'步骤(?=[134])', '', app)
    assert han(shortened) == han(stripped)
    row = (len(han(paper)), len(han(app)), n, len(han(shortened)))
    assert row == [(175, 181, 3, 175), (100, 102, 1, 100), (85, 83, 1, 81)][i - 2]
    print(f'第 {i} 步，论文和申请汉字数、跳转多写步骤的次数、剩余相同汉字数', row)
assert step3.count('则结束，则从') == steps[1].count('则结束，则从') == 1


def H(x):
    return sum(t/sum(x)*math.log(sum(x)/t) for t in x if t)
def place(x,i,v):
    return tuple(t + v*(i==j) for j,t in enumerate(x))
def choose(x,v):
    hs=[H(place(x,i,v)) for i in range(3)]
    return [i for i,h in enumerate(hs) if h>H(x) and h==max(hs)]
start=(1,2,5)
assert choose(start,2)==[0] and choose((3,2,5),3)==[1]
assert H((4,4,5))>H((3,5,5))>H((3,2,5))>H((1,4,5))>H(start)>.89
assert choose((1,1,1),2)==[]
with (Path(sys.argv[1])/'调度两步.csv').open('w',newline='',encoding='utf-8') as f:
    out=csv.writer(f)
    out.writerow(['第一次节点','第二次节点','第一次负载','第一次熵','最终负载','最终熵','两次均增熵','逐次最优'])
    for i,j in product(range(3),repeat=2):
        u=place(start,i,2)
        v=place(u,j,3)
        out.writerow([i+1,j+1,u,H(u),v,H(v),H(v)>H(u)>H(start),i in choose(start,2) and j in choose(u,3)])

# 第 68 页性质 5.4，按第 70 页第 4 步列完所有候选。
initial=(5,4,1)
assert H(initial)>.9 and choose(initial,10)==[2]
assert max(initial)/sum(initial)==.5 and max(place(initial,2,10))/20==.55
with (Path(sys.argv[1])/'最大负载占比.csv').open('w',encoding='utf-8',newline='') as f:
    out=csv.writer(f)
    out.writerow(['情形','A','B','C','系统熵','最大占比','严格增熵'])
    for i,label in enumerate(['A','B','C','调度前']):
        x=place(initial,i,10) if i<3 else initial
        out.writerow([label,*x,H(x),max(x)/sum(x),H(x)>H(initial)])
