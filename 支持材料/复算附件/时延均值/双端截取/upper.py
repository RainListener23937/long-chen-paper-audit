"""允许 E 在全宽再出现被高位色带或图例遮住的点。用法为 python3 -B upper.py 项目根目录 新读数目录。"""
from run import *
from io import StringIO
from majority import dump, COLS

def widen(raw):
    text,low=make_input('BE',SRC,raw)
    b,e=be(SRC)
    h=np.arange(427-4,734)
    ink=np.zeros((len(h),len(XS)),bool)
    inside=(e.h>=h[0])&(e.h<=h[-1])
    ink[e.h[inside]-h[0]]=e.ink[inside]
    assert ink.sum()==e.ink.sum()
    allowed=binary_erosion(ink|((XS==0)|(XS==931))[None,:],DIAM,border_value=1)&COLS
    allowed=np.where(((h>=427)&(h<=500))[:,None],allowed,(h>=588)[:,None]&COLS)
    buf=StringIO();dump(buf,h,allowed,ink)
    z=text.splitlines()
    assert z[934]=='427 500' and low==45
    return '\n'.join(z[:934])+'\n'+buf.getvalue(),low,b,e

def search(text,low,exe):
    vals=[]
    for rev in (1,0):
        for mode in (1,2):
            raw=subprocess.check_output([str(exe),str(mode),str(E),str(rev),str(low),str(K),'800'],input=text,text=True)
            if rev:
                assert not raw.strip()
                continue
            for line in raw.splitlines():
                a,b,l,r,t,k=map(int,line.split(','))
                assert 0<=b-a<=800 and 0<=r-l<=800 and 0<t<=k<N-K
                vals.append([mode,a,b,l,r,t,k-(E if mode==2 else 0)])
    save('E高位放宽_正向外界','嵌套1交叉2 截距下界 截距上界 斜率下界 斜率上界 余槽下界 余槽上界',vals)
    r=[min(a[1] for a in vals),max(a[2]for a in vals),min(a[3]for a in vals),max(a[4]for a in vals),
       min(a[5]for a in vals),max(a[6]for a in vals)]
    print('E 放宽后',r)
    return tuple(F(x,Q)for x in r[:4])+tuple(r[4:])

def main():
    if not __debug__:raise ValueError('请开启断言')
    vs=[F(x)for x in re.findall(r'(?<![\d.])(\d+\.\d{3})\s*ms\b',source(SRC).pages[8].extract_text())[:20]]
    tb,te=vs[1],vs[15]
    assert tb==F('1.265') and te==F('8.647')
    assert (N*(te+tol)-(N-K)*F(426*14,733))/K<F(459*14,733)
    text,low,b,e=widen(images(SRC))
    with TemporaryDirectory(dir=OUT)as tmp:
        exe=Path(tmp).resolve()/'ends'
        subprocess.run(['c++','-std=c++17','-O3',str(HERE/'two_ends.cpp'),'-o',str(exe)],check=True)
        ml,mh,ll,lh,lo,hi=search(text,low,exe)
    assert POS[-lo-1]<=826 and min(b.h[b.ink.any(1)])==12
    r=b.h[np.where(b.ink&(XS>=829))[0]]
    s=sum(max(0,int(h)-17) for h in r)
    assert len(r)==6246 and s==184248
    allow=binary_erosion(e.code!=7,DIAM,border_value=1)&COLS
    must=allow&(counts(e.ink & (counts(allow)==1))>0)
    h=e.h[np.where(must&(e.h[:,None]<=437))[0]]
    assert len(h)==411 and int(sum(h))==177905
    L=1+F(13*5,733)
    assert mh+ll*(F(437*14,733)-te)<L
    penalty=E*(mh+lh*(14-te)-L)
    low_E=411*(L-mh+ll*te)-ll*F(14*177905,733)
    low_B=ml-lh*tol+(F(5*s,13*733)-penalty)/N
    report('E高位放宽_越上限13项总扣减',penalty)
    report('E高位放宽_只数B红格时的B均值下界',low_B)
    report('E高位放宽_加入E的411个低点后B均值下界',low_B+low_E/N)
    assert low_B>tb+tol
    save('E高位放宽_界','项目 精确值 十进制',summary)
if __name__=='__main__':main()
