// Independent check. No floating point, projections or precomputed rays.
// clang++ -std=c++17 -O3 -Wall -Wextra audit.cpp -o audit && ./audit
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
using Int = int64_t;
using V = array<int,5>;
using E = array<int16_t,95>; // primes below 501
const V lft = {11,11,16,15,10}, rgt = {10,13,12,15,13};
const array<V,2> goals = {lft,rgt};
E mult[501] = {};
int id5;
struct Hash {
    size_t operator()(const E& x) const {
        size_t t=1;
        for (int i=0; i<95; ++i) if (x[i]!=0) t=(t*1000003+uint16_t(x[i]))*101+i;
        return t;
    }
};
int tot(V x) {
    return accumulate(x.begin(),x.end(),0);
}
template<class T> void dump(ostream& out,const T& x) {
    bool first=true;
    for (auto i:x) { if (!first) out<<" "; out<<i; first=false; }
}
void prep() {
    int n=0;
    for (int p=2; p<=500; ++p) {
        int q=2;
        while (p%q) ++q;
        if (p!=q) continue;
        if (p==5) id5=n;
        for (int u=1; u<=500; ++u) {
            int a=u;
            while (a%p==0) {
                mult[u][n]+=u;
                a/=p;
            }
        }
        ++n;
    }
    assert(n==95);
}
E coeff(V x, int t) {
    E ans;
    for (int k=0; k<95; ++k)
        ans[k]=mult[x[0]][k]+mult[x[1]][k]+mult[x[2]][k]+mult[x[3]][k]+mult[x[4]][k]-mult[t][k];
    ans[id5]+=t;
    return ans;
}
template<class T> int content(const T &x) {
    int g=0;
    for (int i:x) {
        if (i==0) continue;
        g=gcd(g,i);
        if (g==1) return 1;
    }
    return g;
}
struct Shape {
    V x;
    int t, g;
};
using Family=vector<Shape>;
unordered_map<E,Family,Hash> dict;
Int shapes=0,keep=0,trios=0,matched=0,etr=0,emt=0;
int hits[2]={},orders[2]={},ehits[2]={},eorders[2]={};
ofstream outr("audit-rays.csv"),outd("audit-lines.csv");
void add(V x, int t) {
    if (x[0]==x[4]) return;
    ++shapes;
    E e=coeff(x,t);
    int g=content(e);
    assert(g>0);
    if (g!=1) for (auto& k:e) k/=g;
    if (t<=63) {
        dict[e].push_back({x,t,g});
        ++keep;
    } else {
        auto it=dict.find(e);
        if (it!=dict.end()) {
            it->second.push_back({x,t,g});
            ++keep;
        }
    }
}
// Generate by total then prefix. All shapes with sum at most 63 are seen first.
void collect(int t, int j=0, V x={}, int s=0) {
    if (j==4) {
        x[4]=t-s;
        assert(x[3]<=x[4] && x[4]<=100);
        add(x,t);
        return;
    }
    const int lo=max(j ? x[j-1] : 0, t-s-100*(4-j));
    const int hi=(t-s)/(5-j);
    for (int k=lo; k<=hi; ++k) {
        x[j]=k;
        collect(t,j+1,x,s+k);
    }
}
// Exact permutation search, choosing first and second entries one server at a time.
// 'i' identical resources are allowed. Columns are kept in sorted shape order.
using W=array<Int,3>;
struct Arrange {
    int which;
    W w;
    V x,y,z;
    int count=0;
    void walk(int i) {
        if (i==5) {
            outr<<which<<',';dump(outr,x);outr<<',';dump(outr,y);outr<<',';dump(outr,z);
            outr<<',';dump(outr,w);outr<<"\n";
            ++count;
            return;
        }
        const Int goal=(w[0]+w[1]+w[2])*goals[which][i];
        for (int a=i; a<5; ++a) {
            if (find(x.begin()+i,x.begin()+a,x[a])!=x.begin()+a) continue;
            for (int b=i; b<5; ++b) {
                if (find(y.begin()+i,y.begin()+b,y[b])!=y.begin()+b) continue;
                Int need=goal-w[0]*x[a]-w[1]*y[b];
                if (need<0 || need%w[2]!=0 || need>100*w[2]) continue;
                auto it=find(z.begin()+i,z.end(),need/w[2]);
                if (it==z.end()) continue;
                swap(x[a],x[i]);swap(y[b],y[i]);swap(*it,z[i]);
                walk(i+1);
                swap(x[a],x[i]);swap(y[b],y[i]);swap(*it,z[i]);
            }
        }
    }
};
void resolve(Shape a,Shape b,Shape c) {
    Int D=lcm(lcm(Int(a.t),Int(b.t)),Int(c.t));
    W w={D/a.t*a.g,D/b.t*b.g,D/c.t*c.g};
    bool same=(w[0]==w[1] && w[1]==w[2]);
    if (same) ++etr; else ++trios;
    if (w[0]*a.t+w[1]*b.t+w[2]*c.t!=63*(w[0]+w[1]+w[2])) return;
    if (same) ++emt; else ++matched;
    Int d=gcd(w[0],gcd(w[1],w[2]));
    for (Int& i:w) i/=d;
    for (int q=0; q<2; ++q) {
        Arrange r{q,w,a.x,b.x,c.x};
        r.walk(0);
        if (r.count>0 && same) { ++ehits[q]; eorders[q]+=r.count; }
        if (r.count>0 && !same) { ++hits[q]; orders[q]+=r.count; }
    }
}
void rays() {
    outr<<"target,raw1,raw2,raw3,weight_ratio\n";
    for (int t=1; t<=500; ++t) {
        collect(t);
        if (t==63) cout<<"T <= 63, shapes "<<shapes<<" primitive vectors "<<dict.size()<<endl;
    }
    cout<<"All shapes "<<shapes<<" kept "<<keep<<endl;
    int relevant=0;
    for (const auto& [e,v]:dict) {
        bool same=true;
        for (auto a:v) if (a.g*v[0].t!=v[0].g*a.t) same=false;
        if (!same) ++relevant;
        for (size_t i=0; i<v.size(); ++i)
        for (size_t j=0; j<=i; ++j)
        for (size_t k=0; k<=j; ++k)
            resolve(v[k],v[j],v[i]);
    }
    cout<<"Equal triples "<<etr<<" weighted total 63 "<<emt<<endl;
    for (int i=0; i<2; ++i) cout<<"Target "<<i<<" equal shape triples "<<ehits[i]<<" permutations "<<eorders[i]<<endl;
    cout<<"Unequal families "<<relevant<<" unequal triples "<<trios<<" weighted total 63 "<<matched<<endl;
    for (int i=0; i<2; ++i) cout<<"Target "<<i<<" shape triples "<<hits[i]<<" permutations "<<orders[i]<<endl;
}
struct Point {
    int t,s;
    V x;
    E e;
};
Int ndir=0,ntrip=0,ngood=0,npairs=0;
void test(int q, const Point& a, const Point& b, const Point& c) {
    ++ntrip;
    const Int A=Int(a.t)*b.s*c.s, B=Int(b.t)*a.s*c.s, C=Int(c.t)*a.s*b.s;
    bool ab=true,bc=true,ac=true;
    for (int k=0; k<95; ++k) {
        if (A*a.e[k]+B*b.e[k]+C*c.e[k]) return;
        if (a.e[k]*b.s!=b.e[k]*a.s) ab=false;
        if (b.e[k]*c.s!=c.e[k]*b.s) bc=false;
        if (a.e[k]*c.s!=c.e[k]*a.s) ac=false;
    }
    ++ngood;
    if (!b.t) ++npairs;
    assert(a.t+b.t+c.t==0);
    assert(ab || ac || bc);
    if (!ab || !ac) {
        if (ab) assert(c.x==goals[q]);
        if (ac) assert(b.x==goals[q]);
        if (bc) assert(a.x==goals[q]);
    }
    outd<<q<<',';dump(outd,a.x);outd<<',';dump(outd,b.x);outd<<',';dump(outd,c.x);
    outd<<','<<a.t<<' '<<b.t<<' '<<c.t<<','<<ab<<' '<<bc<<' '<<ac<<'\n';
}
void line(int q,const V& d) {
    if (content(d)!=1) return;
    ++ndir;
    const V& l=goals[q];
    int lo=-100,hi=100;
    for (int i=0; i<5; ++i) {
        if (d[i]>0) {
            lo=max(lo,-l[i]/d[i]); hi=min(hi,(100-l[i])/d[i]);
        } else if (d[i]<0) {
            lo=max(lo,(100-l[i])/d[i]); hi=min(hi,-l[i]/d[i]);
        }
    }
    assert(lo<=-1 && hi>=1);
    Point a[201];
    int n=0;
    for (int t=lo; t<=hi; ++t) {
        V x=l;
        for (int i=0; i<5; ++i) x[i]+=d[i]*t;
        if (all_of(x.begin()+1,x.end(),[&](int v){return v==x[0];})) continue;
        int s=tot(x);
        a[n++]={t,s,x,coeff(x,s)};
    }
    for (int i=0; i<n && a[i].t<0; ++i)
    for (int j=i; j<n; ++j)
    for (int k=n-1; k>=j && a[k].t>0; --k)
        test(q,a[i],a[j],a[k]);
}
void directions(int q,int j=0,V d={},bool started=false) {
    if (j==5) { line(q,d); return; }
    int lim=goals[q][j];
    for (int h=started?-lim:0; h<=lim; ++h) {
        d[j]=h;
        directions(q,j+1,d,started || h!=0);
    }
}
int main() {
    prep();
    rays();
    outd<<"target,raw1,raw2,raw3,t123,equalities_12_23_13\n";
    for (int q=0; q<2; ++q) {
        ndir=ntrip=ngood=npairs=0;
        directions(q);
        cout<<"Target "<<q<<" directions "<<ndir<<" triples "<<ntrip<<" solutions "<<ngood<<" with zero "<<npairs<<endl;
    }
}
