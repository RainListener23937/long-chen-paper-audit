"""Use graph 6-3 line-body outer intervals without a lattice or assumed early centers."""
from align import *
import rp
from collections import Counter
def from_graph(t):
    outer=[]
    rows=[]
    for k in range(3):
        key='T'+str(k);n=rp.N
        lo,hi,_=rp.narrow(t,k,0)
        lower=np.array([float((q-rp.origin)/rp.scale) for q in lo]);upper=np.array([float((q-rp.origin)/rp.scale) for q in hi])
        outer.append((lower,upper))
        for nn,a,b in zip(n,lower,upper):rows.append([key,nn,a,b])
    return inputs(outer),rows
def run():
    V,m=from_graph(40)
    save('outer.csv',[['strategy','n','outer_min','outer_max']]+m)
    stats=Counter(); hits=Counter()
    for p,q in itertools.combinations(V,2):
        if p[0] not in 'TS':continue
        for k in range(5,min(len(V[p][0]),len(V[q][0]))+1):
            for i,j,rev,z in matches(V[p],V[q],k):
                stats[k]+=1
                if z:
                    hits[k]+=1
                    print('match',p,q,k,i,j,rev,z)
    print(stats,hits)
    save('windows.csv',[['length','windows','compatible']]+[[k,stats[k],hits[k]]for k in sorted(stats)])
    save('series.csv',[['series','n','value','tolerance']]+[[name,*v]for name,a in V.items()for v in zip(*a)])
    assert [stats[k] for k in (6,7,8)]==[1596,642,144] and sum(hits[k] for k in (6,7,8))==0
    # Only the following length-five cross-paper hit survives here. Do not extrapolate it without testing the other labels.
    s,t=V['S0'],V['E1.1']
    low,high=affine(tuple(w[1:6] for w in s),tuple(w[4:9][::-1] for w in t))
    print('five-match slope bounds',low,high)
    for k in [6,7]:
        delta=s[1][k]-s[1][5];r=s[2][k]+s[2][5]
        ylo=t[1][4]-t[2][4]+low*(delta-r)
        yhi=t[1][4]+t[2][4]+high*(delta+r)
        print('next score',s[1][k],'predicted t',ylo,yhi,'observed t',t[1][9-k])
        assert yhi<t[1][9-k]-t[2][9-k]
    # 只用向外放宽的整数端点即可排除三条线各自的全程二次式。
    for name,h,w,bounds in [('T0',(30,70,130,190),(-9,20,-16,5),(135,315,885,1974)),
                             ('T1',(100,130,160,190),(-1,3,-3,1),(761,1644,2468,3832)),
                             ('T2',(100,130,160,190),(-1,3,-3,1),(662,1452,2266,3531))]:
        x,y,e=V[name]
        ix=np.searchsorted(x,h)
        assert np.array_equal(x[ix],h)
        assert all(np.dot(w,np.power(h,p))==0 for p in range(3))
        assert np.all(np.array(w)*(y[ix]-bounds)>=abs(np.array(w))*e[ix])
        assert np.dot(w,bounds)>0
        print('消去二次项后的下界',name,np.dot(w,bounds))
    # 允许两图各自重排图例，每档另选斜率及截距。相邻两间距的长短比必须保留。
    for nn,tol in ((130,2.),(160,2.),(190,.5)):
        def bands(name):
            x,y,e=V[name]
            ii,=np.flatnonzero(x==nn)
            r=e[ii] if name[0]=='T' else tol
            return y[ii]-r,y[ii]+r
        q,l,f=map(bands,('T0','T2','T1'))
        u,v,w=map(bands,('S1','S2','S0'))
        assert 0 < f[0]-l[1] <= f[1]-l[0] < l[0]-q[1]
        assert 0 < v[0]-u[1] <= v[1]-u[0] < w[0]-v[1]
        high=(l[1]-q[0])/(f[0]-l[1])
        low=(w[0]-v[1])/(v[1]-u[0])
        assert high<low
        print('长短间距比',nn,'分数容差',tol,'时间上界',high,'满意度下界',low)
    for k in range(3):
        for j in range(3):
            s,t=same(V['T'+str(k)],V['S'+str(j)])
            assert not affine(s,t)
if __name__=='__main__':run()
