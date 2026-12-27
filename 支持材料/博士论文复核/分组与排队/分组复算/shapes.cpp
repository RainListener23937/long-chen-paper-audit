// 全空间分母。各格红蓝总分与黑线固定，g=红−蓝，分差绝对值至多15。
// 流式统计一阶和二阶粗糙度、方向和转折。逐表内存与表数无关。
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
using namespace std;
using ll=long long;
using row=array<int,8>;
constexpr row n{7,30,50,70,110,130,160,190};
constexpr int kcount=25;
struct S{
    int changes=0;
    bool strict=true,dir=true;
    int dist=0,x=0,y=0;
    ll a=0,b=0,c=0,d=0;
    bool pattern=true,soft=true,ps=true,ss=true;
};
inline int sign(int x){return (x>0)-(x<0);}
inline ll sqr(int x){return (ll)x*x;}
struct Shape{
    row F{},L{},Q{},D{},T{},U{},H{},x{},y{},r{},s{},rx{},sx{};
    S ref{};
    ll count[kcount]{};
    void setup(){
        for(auto p:{&F,&L,&Q})for(auto& a:*p)if(scanf("%d",&a)!=1)abort();
        for(int j=0;j<8;j++){
            D[j]=F[j]-L[j];T[j]=F[j]+L[j];
            U[j]=min({15,T[j],2*(Q[j]-1)-T[j]});
            U[j]-=(U[j]+T[j])%2;
            H[j]=j?2760/(n[j]-n[j-1]):0;
            assert(!j||H[j]*(n[j]-n[j-1])==2760);
            if(j){
                x[j]=T[j]-T[j-1];y[j]=x[j]*H[j];
            }
            if(j>1){
                int a=D[j]-2*D[j-1]+D[j-2];
                int b=(D[j]-D[j-1])*H[j]-(D[j-1]-D[j-2])*H[j-1];
                r[j]=sign(x[j]-x[j-1]+a);
                s[j]=sign(x[j]-x[j-1]-a);
                rx[j]=sign(y[j]-y[j-1]+b);
                sx[j]=sign(y[j]-y[j-1]-b);
            }
            ref=step(ref,j,j?D[j-1]:0,D[j]);
        }
        assert(ref.dist==0&&ref.dir&&ref.strict&&ref.pattern&&ref.ps);
    }
    inline S step(S v,int k,int prev,int g)const{
        v.dist=max(v.dist,abs(g-D[k])/2);
        v.strict&=g!=0;v.dir&=g*D[k]>0;
        if(k){
            v.changes+=g*prev<0;
            int dx=g-prev,dy=H[k]*dx;
            v.a+=sqr(dx);v.c+=sqr(dy);
            if(k>1){
                int ex=dx-v.x,ey=dy-v.y;
                v.b+=sqr(ex);v.d+=sqr(ey);
                int du=x[k]-x[k-1],dv=y[k]-y[k-1];
                int l=sign(du+ex),b=sign(du-ex);
                v.pattern&=(l==r[k]&&b==s[k]);
                v.soft&=(!r[k]||l==r[k])&&(!s[k]||b==s[k]);
                l=sign(dv+ey);b=sign(dv-ey);
                v.ps&=(l==rx[k]&&b==sx[k]);
                v.ss&=(!rx[k]||l==rx[k])&&(!sx[k]||b==sx[k]);
            }
            v.x=dx;v.y=dy;
        }
        return v;
    }
    inline void add(const S& v){
        bool eq=v.strict&&v.changes==ref.changes;
        bool o=v.a<=ref.a&&v.b<=ref.b,m=v.c<=ref.c&&v.d<=ref.d;
        auto near=[](ll a,ll b){return 4*a>=3*b && 4*a<=5*b;};
        bool no=near(v.a,ref.a)&&near(v.b,ref.b),nn=near(v.c,ref.c)&&near(v.d,ref.d);
        count[0]++;count[1]+=v.strict;count[2]+=eq;count[3]+=v.dir;
        count[4]+=o;count[5]+=m;count[6]+=o&&eq;count[7]+=m&&eq;
        count[8]+=o&&v.dir;count[9]+=m&&v.dir;count[10]+=no;
        count[11]+=nn;count[12]+=no&&eq;count[13]+=nn&&eq;
        count[14]+=v.pattern;count[15]+=v.soft;count[16]+=v.ps;count[17]+=v.ss;
        count[18]+=v.dist<=1;count[19]+=v.dist<=2;count[20]+=v.dist<=3;
        count[21]+=v.pattern&&v.dir;count[22]+=v.soft&&v.dir;
        count[23]+=v.ps&&v.dir;count[24]+=v.ss&&v.dir;
    }
    template<int j>void walk(const S& v,int prev){
        for(int u=-U[j];u<=U[j];u+=2){
            S more=step(v,j,prev,u);
            if constexpr(j<7)walk<j+1>(more,u);
            else add(more);
        }
    }
};
int main(){
    Shape x;x.setup();x.walk<0>({},0);
    for(auto v:x.count)printf("%lld\n",v);
    assert(x.count[0]==777600000);
}
