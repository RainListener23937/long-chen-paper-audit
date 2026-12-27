// 图 6-4 放宽差值的完整搜索。输入三行八列整数，依次为 FCFS、LCFS、QoSbased。
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>
using namespace std;
using ll=long long;
constexpr int N=8;
constexpr int ALL=1,SPLIT=2,TWO=4,PAIR=8,PAIRFULL=16;
constexpr ll den=105*6*9,num=326;
struct Sum {
    ll y=0,xy=0,yy=0,A=0,B=0,D=1,E=0;
    void add(int i,ll z) {
        y+=z; xy+=i*z; yy+=z*z;
        int k=i+1,s=k*i/2,t=s*(2*k-1)/3;
        if(i==0){ A=y; return; }
        D=k*t-s*s; A=t*y-s*xy; B=k*xy-s*y; E=D*yy-y*A-xy*B;
        assert(E>=0);
    }
    bool next(int i,ll z,int weight)const {
        return 3*abs(z*D-A-B*i)<=2*D*weight;
    }
};
using Row=array<int,8>;
struct Setting { int left,right,lag,p,q; };
struct Scan {
    Row orig[3],Y[3];
    Row lo{},hi{},sum{},len{};
    int origcode=0;
    ll count=1,calls=0;
    map<int,int> found;
    map<int,int> prefix;
    vector<Setting> combinations;
    void init(int bound) {
        for(auto& r:orig)for(int& i:r){if(scanf("%d",&i)!=1)abort();}
        Y[2]=orig[2];
        for(int k=0;k<N;k++){
            sum[k]=orig[0][k]+orig[1][k];
            lo[k]=max({0,sum[k]-orig[2][k]+1,(sum[k]-bound+1)/2});
            hi[k]=sum[k]-lo[k];
            len[k]=hi[k]-lo[k]+1;
            assert(lo[k]<=hi[k]&&(!k||lo[k]>hi[k-1]));
            assert(orig[0][k]>=lo[k] && orig[0][k]<=hi[k]);
            count*=len[k];assert(count<(1LL<<31));
            origcode=origcode*len[k]+(orig[0][k]-lo[k]);
        }
        for(int a=0;a<3;a++)for(int b=a+1;b<3;b++)for(int lag=-2;lag<=2;lag++)
            for(int u=1;u<=4;u++)for(int v=-4;v<=4;v++)if(v&&min(u,abs(v))==1)
                combinations.push_back({a,b,lag,u,v});
        assert(combinations.size()==210);
    }
    void extend(const Setting &c, int k, int code, Sum s, Sum fit, bool full, bool split) {
        const int lag=abs(c.lag),m=N-lag,j=k-lag,wt=c.p+abs(c.q);
        const bool pair=c.left==0 && c.right==1 && c.lag==2 && c.p==1 && c.q==2;
        const int r=k+min(c.lag,0),t=k-max(c.lag,0);
        for(int a=lo[k];a<=hi[k];a++){
            Y[0][k]=a;Y[1][k]=sum[k]-a;
            int id=code*len[k]+a-lo[k];
            if(j<0) {extend(c,k+1,id,s,fit,full,split); continue;}
            ++calls;
            int v=c.p*Y[c.left][r]+c.q*Y[c.right][t];
            auto part=s;part.add(j,v);
            // 最优平方和随点的增加不减。用原图全段 326/(105*6*9) 和前段 1/24 作界。
            bool ok=full && part.E*den<=num*part.D*m*wt*wt;
            bool good=split && (k<6?24*part.E<=part.D*(m-2)*wt*wt:fit.next(j,v,wt));
            if(!ok&&!good)continue;
            if(k==5 && good)prefix[id]=1;
            if(k==N-1) {
                int bits=(ok?ALL:0)|(good?SPLIT:0)|(good&&lag==2?TWO:0)|
                         (good&&pair?PAIR:0)|(ok&&pair?PAIRFULL:0);
                found[id]|=bits;
            } else extend(c,k+1,id,part,k==5?part:fit,ok,good);
        }
    }
    void run(){
        for(const auto &c:combinations)extend(c,0,0,{},{},true,true);
        assert(found.at(origcode)==31);
        fprintf(stderr,"space %lld prefixes %lld passed-prefix %zu visits %lld hit %zu\n",count,count/len[6]/len[7],prefix.size(),calls,found.size());
        printf("F7,F30,F50,F70,F110,F130,F160,F190,bits\n");
        for(auto [code,v]:found){
            int tmp=code;
            for(int k=N-1;k>=0;k--){Y[0][k]=lo[k]+tmp%len[k];tmp/=len[k];}
            for(int j:Y[0])printf("%d,",j);
            printf("%d\n",v);
        }
    }
};
int main(){ Scan a; a.init(15);a.run(); }
