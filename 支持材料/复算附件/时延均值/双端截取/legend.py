"""加宽 M 的图例遮挡范围，另查 C 的末 386 项。运行 python3 -B legend.py 项目根目录 新读数目录。"""
from run import *
from io import StringIO
from majority import dump,high_centers,COLS

def widened(imgs):
    raw,low=make_input('CM',SRC,imgs)
    c,m=cm(SRC)
    h=np.arange(588,734)
    ink=np.zeros((len(h),len(XS)),bool)
    ink[m.h-h[0]]=m.ink
    allowed=binary_erosion(ink|m.legend[None,:]|((XS==0)|(XS==931))[None,:],DIAM,border_value=1)&COLS
    inside=(h>=625)&(h<=693)
    allowed=np.where(inside[:,None],allowed,m.legend[None,:])
    # 在原来允许的中心之外，直接放进图例内所有 588 至 624、694 至 733 格的中心。
    stream=StringIO();dump(stream,h,allowed,ink)
    text=raw.splitlines()
    assert len(text)==1867 and text[934]=='625 693'
    return '\n'.join(text[:934])+'\n'+stream.getvalue(),low,c

def boxes(text,low,exe):
    rows=[]
    for rev in (1,0):
        for mode in (1,2):
            raw=subprocess.check_output([str(exe),str(mode),str(E),str(rev),str(low),str(K),'800'],
                                        input=text,text=True)
            if rev:
                assert not raw.strip()
                continue
            for line in raw.splitlines():
                a,b,l,r,t,k,p=map(int,line.split(','))
                assert 0<=b-a<=800 and 0<=r-l<=800 and 0<t<=k<N-K
                rows.append([mode,a,b,l,r,t,k-(E if mode==2 else 0),p])
    save('M图例放宽_正向外界','嵌套1交叉2 截距下界 截距上界 斜率下界 斜率上界 余槽下界 余槽上界 第0至230列独有项数上界',rows)
    result=[min(r[1]for r in rows),max(r[2]for r in rows),min(r[3]for r in rows),
            max(r[4]for r in rows),min(r[5]for r in rows),max(r[6]for r in rows),max(r[7]for r in rows)]
    print('图例放宽后的截距、斜率、余槽范围与前缀独有项数上界',result)
    return tuple(F(x,Q)for x in result[:4])+tuple(result[4:])

def tail(c,img,k):
    assert (k,POS[-k-1],POS[-k])==(386,901,901)
    # 对第 901 至 929 列中的高点检查每个格最近的原像素是否为纯白。末两列不作限制。
    assert img[16:50,715:737].min()==255
    z=high_centers(img,2,129)
    hi=(z*np.arange(129,734)[:,None]).max(0)
    hi[XS>=930]=733
    assert all(600<hi[x+5]<=685 for x in range(901,930))
    heights={x:int(hi[x+5])for x in range(901,932)}
    slots=[int(x)for x in POS[-k:]]
    upper=sum(heights[x]for x in slots)
    save('C末段逐列上界','列 后缀中项数 最高格',[[x,slots.count(x),heights[x]]for x in heights])
    assert disjoint(c)==(114,5249)
    with (OUT/'C互斥格.csv').open(encoding='utf-8-sig')as f:
        selected=list(csv.reader(f))[1:]
    loss=0
    for _,_,_,u in selected:
        centers=[tuple(map(int,v.split('/')))for v in u.split()]
        loss+=min(heights[x]-h for x,h in centers)
    assert (upper,loss)==(256306,70367)
    return k+F(9*(upper-loss),733)

def main():
    assert __debug__
    vals=[F(x)for x in re.findall(r'(?<![\d.])(\d+\.\d{3})\s*ms\b',source(SRC).pages[8].extract_text())[:20]]
    tc,tm=vals[2],vals[19]
    assert (tc,tm)==(F('1.684'),F('12.304'))
    raw=images(SRC)
    text,low,c=widened(raw)
    with TemporaryDirectory(dir=OUT)as tmp:
        exe=Path(tmp).resolve()/'ends'
        subprocess.run(['c++','-std=c++17','-O3',str(HERE/'two_ends.cpp'),'-o',str(exe)],check=True)
        ml,mh,ll,lh,_,k,w=boxes(text,low,exe)
    base=ml+lh*(F(624*14,733)-tm)
    assert base<1+F(21*9,733)
    pen=lh*F(37*14,733)
    total=tail(c,raw[2],k)
    high=mh+lh*tol+(total-k*base+E*(10-base)+w*pen)/N
    assert high<tc-tol
    report('图例放宽_C的末386项总和上界',total)
    report('图例放宽_M的图例内独有项数上界',w)
    report('图例放宽_每项向下补偿',pen)
    report('图例放宽_C均值上界',high)
    save('M图例放宽_界','项目 精确值 十进制',summary)

if __name__=='__main__':main()
