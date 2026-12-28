"""比较两份刊版 PDF 实验段。用法 python check_wording.py 核心论文包目录。依赖 PyMuPDF。
只合并空白，不改大小写、不替换术语、不删除标点或数值。输出定位、长度和替换项，不输出整段。
"""
from pathlib import Path
import sys
import re
import hashlib
from difflib import SequenceMatcher
import pymupdf

def read(root,n,start):
    path,=root.glob(f"文献{n}*.pdf")
    with pymupdf.open(path) as doc:
        print(f'文献{n} 页数 {len(doc)} SHA-256 {hashlib.sha256(path.read_bytes()).hexdigest()}')
        return {i:' '.join(p.get_text().split()) for i,p in enumerate(doc,start)}

def segment(x,start,end,include_end=False):
    i=x.index(start)
    j=x.index(end,i+len(start))
    return x[i:j+len(end) if include_end else j].strip()

def match(x,y,detail=False):
    a,b=x.split(),y.split()
    matcher=SequenceMatcher(None,a,b,autojunk=False)
    shared=0
    longest=0
    for op,i,j,u,v in matcher.get_opcodes():
        if op=='equal':
            assert a[i:j]==b[u:v]
            shared+=j-i
            longest=max(longest,j-i)
            if detail and j-i>=7:
                print(f'  相同 [2] 第{i+1}–{j}，[3] 第{u+1}–{v}，连续{j-i}项')
        elif detail:
            left=f'{i+1}–{j}' if i<j else f'{i}之后'
            right=f'{u+1}–{v}' if u<v else f'{u}之后'
            print(f'  不同 [2] {left} {" ".join(a[i:j]) or "∅"} → [3] {right} {" ".join(b[u:v]) or "∅"}')
    print(f'  空白分隔项 [2] {len(a)}，[3] {len(b)}，对齐相同 {shared}，最长连续 {longest}')
    return len(a),len(b),shared,longest

def verify(root):
    p=read(root,2,11);q=read(root,3,5677)
    assert len(p)==10 and len(q)==21
    a,b,c,d=p[17],p[18],q[5689],q[5690]
    x=segment(p[11],"A Load Balancing","Kehe Wu")
    y=segment(q[5677],"A Load Balancing","Long Chen")
    print('文章题名 [2]',x); print('文章题名 [3]',y)
    for j,verb in [(1,'Scheduling'),(2,'Migration')]:
        c2=f'Table {j}. The Load of each Server after {verb} with the Two Algorithms'
        c3=f'Table {j}. The load of each node after {verb.lower()} with the two algorithms.'
        page=p[16+j]
        assert c2+' Nodes' in page and c3+' Nodes' in d
        w2,w3=c2.split()[2:],c3.split()[2:]
        assert len(w2)==len(w3)==11
        diff=[(k,u,v) for k,(u,v) in enumerate(zip(w2,w3),1) if u!=v]
        print(f'表 {j}，标题除去编号，11 个英文词，逐词差别',diff)
        assert [(u.lower(),v.lower().rstrip('.')) for k,u,v in diff if u.lower()!=v.lower().rstrip('.')]==[('server','node')]
    assert all('Use the traditional algorithm Use the new algorithm' in page for page in (a,b))
    assert d.count('TTVBLB MEMBLB Node A')==2
    cfg='servers with the same configuration of 2.4GHz CPU, 8G RAM and Ubuntu 12.04.'
    assert 'five '+cfg in a and 'three '+cfg in c
    assert 'five virtual machines, created by OpenStack' in c
    assert all(z in c for z in ['Haproxy','KVM','Task Threshold Value-based','Maximum Entropy Methods-based'])
    assert 'fifty tasks selected randomly from system' in a and 'fifty tasks selected randomly from the system' in c
    print('平台 [2] 五台服务器，[3] 三台服务器、五台虚拟机。服务器配置共同部分含数字共',len(cfg.split()),'项')
    rep='Among a large number of experiments, this paper selects the most representative one to explain.'
    assert a.count(rep)==c.count(rep)==1
    assert a.index(rep)<a.index('In this experiment, the experiment objects')
    assert c.index(rep)>c.index('In this experiment, the experiment object')
    print('选择代表性实验的整句，区分大小写及标点后完全一致，共',len(rep.split()),'个英文词，位置前后有变化。')
    start='This experiment is divided'
    u=segment(a,start,'it.Table1',False)+' it.'
    v=segment(c,start,'analyze them.',True)
    assert u in a and v in c
    print('两步实验的说明 [2] p.17，[3] p.5689')
    match(u,v)
    assert 'the traditional algorithm to schedule' in u and 'the traditional algorithm TTVBLB to schedule' in v
    assert 'using the algorithm mentioned' in u and 'using the MEMBLB algorithm mentioned' in v
    before='shows the load of each server after scheduling with the two algorithms, the'
    assert before+' new algorithm and the traditional one.' in a
    assert before+' MEMBLB algorithm and the traditional TTVBLB algorithm.' in c
    print('表1引出语紧接 shows 起，共同部分',len(before.split()),'项，之后明确写入不同的名称。')
    start='the current entropy of system';end='Table 2 shows'
    x=segment(b,start,end);y=segment(d,start,end)
    print('表1公式后至表2引出句之前 [2] p.18，[3] p.5690')
    assert match(x,y,True)==(75,75,69,18)
    a1,b1=x.split(),y.split()
    assert [k for k,(left,right) in enumerate(zip(a1,b1),1) if left!=right]==[14,23,41,60,74,75]
    assert [a1[i-1] for i in [17,26]]==[b1[i-1] for i in [17,26]]==['1.5914,','1.6010.']
    assert sum(bool(re.fullmatch('[A-Za-z]+[,.]?',t)) for t in a1)==73
    assert a1[41:59]==b1[41:59] and a1[54]=='traditional'
    assert 'tend to be balanceable faster' in x and 'tend to be balanceable faster' in y
    print('表1正文第 17、26 项为同值的两项熵。第 55 项 traditional 均保留。')
    t='Table 2 shows the load of each server after migration with the two algorithms'
    assert t+', the new algorithm and the traditional one.' in b and t+'.' in d
    print('表2引出语从 Table 至 algorithms 措辞相同，其后为逗号和句号。')
    x2=segment(b,'The current entropy of','6. Conclusion')
    y2=segment(d,'The current entropy of','Experiment 2.')
    print('表2后解释段 [2] p.18，[3] p.5690')
    assert match(x2,y2,True)==(88,92,80,11)
    for l,new,base in [(x,'new','traditional'),(y,'MEMBLB','TTVBLB'),(x2,'new','traditional'),(y2,'MEMBLB','TTVBLB')]:
        values=['1.6074','1.6087'] if l in [x2,y2] else ['1.5914','1.6010']
        assert all(f'the {name} algorithm is {val}' in l for name,val in zip((base,new),values))
    for k,s,t in [(1,'29.2','13.2'),(2,'3.2','1.2')]:
        block=segment(q[5694],f'As revealed in Table {k},','By comparing these two results')
        u=block.index('TTVBLB algorithm');v=block.index('MEMBLB algorithm')
        assert s in block[u:v].split() and t in block[v:].split()
    print('表外四项熵依次配对已核。[3] p.5694 再将两张表的四个离均差平方和按算法配对。')
    one=' '.join(p.values());two=' '.join(q.values())
    hit={j:len(re.findall(r'\bthreshold\b',s,re.I)) for j,s in p.items() if re.search(r'\bthreshold\b',s,re.I)}
    print('[2] threshold 全部出现的页与次数',hit)
    assert hit=={15:2,16:5}
    forbidden=['ttvblb','memblb','task threshold','task number threshold','task-count threshold','openstack','haproxy','kvm']
    assert not any(term in one.lower() for term in forbidden)
    print('[2] 全文未见',', '.join(forbidden))
    assert [j for j,s in p.items() if 'virtual machine' in s.lower()]==[19]
    print('[2] virtual machines 仅在 p.19 参考条目4，未用于实验平台描述。')
    ref2=segment(one,'References [1]','Authors')
    ref3=segment(two,'References 1. Dong','© 2014')
    assert len(re.findall(r'\[\d+\]',ref2))==11
    assert all(re.search(r'(?:^| )'+str(i)+r'\. [A-Z]',ref3) for i in range(1,29))
    assert not any(z in two.lower() for z in ['variation trend of entropy','ijgdc','10.14257/','international journal of grid and distributed computing'])
    assert not any(z in one.lower() for z in ['maximum entropy methods in homogeneous clusters','e16115677','10.3390/'])
    assert x2 and ref2 and ref3
    assert not re.search(r'\[\d+\]',segment(a,'5. Experiments and Results','Table 1. The Load')+' '+segment(b,'By applying','6. Conclusion'))
    assert not re.search(r'\[\d+\]',c[c.index('6. Experiments and Results'):]+d[:d.index('Experiment 2.')])
    print('[2] 参考表11项，[3] 参考表28项。正文未命中对方关键题词或 DOI，所比实验段均无编号引文。')
if __name__=='__main__': verify(Path(sys.argv[1]))
