// 图 6-4 机制对照。参数、样本数、种子见实验方案.md。
// c++ -O3 -std=c++17 -ffp-contract=off sim64.cpp -o sim64
// sim64 场景编号 输出文件 ：逐张输出三条线的 8 个按整分计的数。
#include <array>
#include <algorithm>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <cassert>
#include <cmath>
#include <utility>
#include <queue>
#include <functional>
#include <cstdint>
using namespace std;
constexpr int jobs=190, K=8;
constexpr int ns[K]={7,30,50,70,110,130,160,190};
struct Batch {
    double s[jobs],t[jobs],key[jobs];
    void draw(int g,int n,mt19937_64& rng,double D){
        auto U=[&](){return ((rng()>>12)+.5)*0x1p-52;};
        for(int i=0;i<n;++i){
            t[i]=(g==3||g==7)&&i ? t[i-1]-log(U())/25.:0;
            s[i]=g==5?(U()<.25?9.:1.):-log(U());
            key[i]=s[i]*exp(-t[i]/D);
        }
    }
    // 总分在开工时累加。所有服务在一次循环中只在一个节点执行一次。
    double score(int n,int m,int kind,double D)const{
        double avail[5]={},sum=0;
        using Entry=pair<double,int>;
        priority_queue<Entry,vector<Entry>,greater<Entry>> heap;
        int top=0,stack[jobs],p=0;
        for(int k=0;k<n;k++){
            auto a=min_element(avail,avail+m);
            double now=*a;
            if(k==p) now=max(now,t[p]);
            while(p<n && t[p]<=now){
                if(kind==2)heap.emplace(key[p],p);
                else if(kind==1)stack[top++]=p;
                p++;
            }
            int i=k;
            if(kind==2){i=heap.top().second;heap.pop();}
            if(kind==1){i=stack[--top];}
            assert(i>=0 && i<n && t[i]<=now);
            sum+=exp((t[i]-now)/D);
            *a=now+s[i];
        }
        return sum;
    }
    double slow(int n,int m,int kind,double D)const{
        double a[5]={},sum=0; bool used[jobs]={};
        for(int j=0;j<n;j++){
            auto u=min_element(a,a+m);
            double r=1e100;
            for(int i=0;i<n;i++)if(!used[i])r=min(r,t[i]);
            double x=max(*u,r);int best=-1;
            for(int i=0;i<n;i++)if(!used[i] && t[i]<=x){
                if(best<0 || kind==1 || (kind==2 && exp((t[i]-x)/D)/s[i]>exp((t[best]-x)/D)/s[best]))
                    best=i;
            }
            assert(best>=0);used[best]=true;
            sum+=exp((t[best]-x)/D);
            *u=x+s[best];
        }
        return sum;
    }
};
int main(int argc,char **argv){
    if(argc!=3)return 2;
    const int g=atoi(argv[1]);assert(1<=g&&g<=8);
    const int m=g==4?1:5,R=g==6||g==7?16:1,M=R==1?50000:10000;
    const double D=g==4?80.:(g==5?48.:(g==8?32.:16.));
    mt19937_64 rnd(202612280600ULL+g);
    FILE *out=fopen(argv[2],"wb");
    if(!out)return 3;
    for(int h=0;h<M;h++){
        double sums[3][K]={};
        for(int j=0;j<R;j++){
            Batch z;
            if(g==2)z.draw(g,jobs,rnd,D);
            for(int k=0;k<K;k++){
                const int n=ns[k];
                if(g!=2)z.draw(g,n,rnd,D);
                for(int a=0;a<3;a++){
                    double v=z.score(n,m,a,D);
                    if(h<2 && j==0) assert(abs(v-z.slow(n,m,a,D))<1e-9);
                    assert(v>0 && v<=n+1e-10);
                    sums[a][k]+=v;
                }
            }
        }
        for(auto& line:sums)for(double v:line){
            long row=lround(v*330/sums[2][7]);assert(row>=0&&row<65536);
            unsigned char buf[2]={(unsigned char)(row&255),(unsigned char)(row>>8)};
            if(fwrite(buf,1,2,out)!=2)return 4;
        }
    }
    return fclose(out)!=0;
}
