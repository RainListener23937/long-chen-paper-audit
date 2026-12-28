"""学位论文扫描页人工转写与三个选段比对，以及独立计算两步调度。"""
from pathlib import Path
import re, sys, math, csv, hashlib
from itertools import product
import pypdfium2 as pdf
src, = (Path(__file__).resolve().parents[3] / '论文与专利').glob('专利_*_CN109783235A_*.pdf')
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
print('三个不相连选段的相同汉字合计',sum(len(han(s)) for s in [a2,''.join(a3),a]))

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
