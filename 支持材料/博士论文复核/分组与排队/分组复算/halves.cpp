// 图 6-4。每次只看四档，把同一候选和同一直线传到完全不相交的另四档。
// 输入三行依次 FCFS, LCFS, QoSbased。输出全表八个红线值和两种筛选掩码。
// 任一通过阈值、第一名中有解、唯一第一名分别占 1,2,4。每种方向占 3 位。
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>
using namespace std;
using ll=long long;
using Row = array<int,8>;
constexpr int scale=60;
struct Half { int id, base, step; int v[3][4]; };
struct Rule {
    int x,y,t,p,q;
    int len()const {return 4-abs(t);}
    int denom()const {int w=p+abs(q);return w*w*len();}
    array<int,4> combine(const Half &h)const {
        array<int,4> z{};
        for(int j=0;j<len();++j)
            z[j]=p*h.v[x][j+max(t,0)]+q*h.v[y][j+max(-t,0)];
        return z;
    }
};
struct Fit {int c,a,b,e;};
struct Data {
    Row init[3],sums{},lo{},radix{},place{};
    vector<Rule> rules;
    // record[code] 的第 0 列为整系数直线，第 1 列为实数回归。
    map<int,array<int,2>> record;
    int target=0;
    void read(){
        for(auto &r:init) for(int &a:r) if(scanf("%d",&a)!=1)abort();
        int d=1;
        for(int k=7;k>=0;--k){
            sums[k]=init[0][k]+init[1][k];
            lo[k]=max({0,sums[k]-init[2][k]+1,(sums[k]-14)/2});
            radix[k]=sums[k]-2*lo[k]+1;
            place[k]=d;
            target+=(init[0][k]-lo[k])*d;
            d*=radix[k];
        }
        assert(d==777600000);
        for(int x=0;x<3;++x)for(int y=x+1;y<3;++y)
            for(int t=-1;t<=1;++t)for(int p=1;p<=4;++p)for(int q=-4;q<=4;++q)
                if(q&&min(p,abs(q))==1)rules.push_back({x,y,t,p,q});
        assert(rules.size()==126);
    }
    vector<Half> build(int base,int step)const {
        int count=1;
        for(int j=0;j<4;++j)count*=radix[base+step*j];
        vector<Half> out;
        for(int i=0;i<count;++i){
            Half h{0,base,step,{}};
            int b=i;
            for(int j=0;j<4;++j){
                int k=base+step*j;
                int d=b%radix[k];b/=radix[k];h.id+=place[k]*d;
                h.v[0][j]=lo[k]+d;
                h.v[1][j]=sums[k]-h.v[0][j];
                h.v[2][j]=init[2][k];
            }
            out.push_back(h);
        }
        return out;
    }
    // 训练达标的整系数候选逐点残差至多 1。只需穷尽首尾 ±1 所定直线。
    vector<Fit> learn(const Half &h,int real)const{
        vector<Fit> good;
        for(int i=0;i<int(rules.size());++i){
            Rule r=rules[i];int m=r.len();
            auto z=r.combine(h);
            auto score=[&](int a,int b){
                ll e=0;
                for(int j=0;j<m;j++){
                    ll v=(ll)scale*z[j]-a-b*(h.base+h.step*j);
                    e+=v*v;
                }
                if(e*(real?162:27)<=scale*scale*r.denom())good.push_back({i,a,b,int(e)});
            };
            if(real){
                // x = base+j step。斜率为省去均值后的正交投影。
                int b=m==3 ? 30*(z[2]-z[0])/h.step
                    : 6*(3*(z[3]-z[0])+z[2]-z[1])/h.step;
                int a=0;for(int j=0;j<m;++j)a+=scale*z[j]-b*(h.base+j*h.step);
                assert(a%m==0);score(a/m,b);
            }else{
                int span=(m-1)*h.step;
                for(int u=z[0]-1;u<=z[0]+1;u++)for(int v=z[m-1]-1;v<=z[m-1]+1;v++){
                    if((v-u)%span)continue;
                    int b=(v-u)/span;
                    score(scale*(u-h.base*b),scale*b);
                }
            }
        }
        sort(good.begin(),good.end(),[&](Fit a,Fit b){
            return a.e*rules[b.c].denom()<b.e*rules[a.c].denom();
        });
        return good;
    }
    void join(const vector<Half>& train,const vector<Half>& test,int real,int block){
        using Lines=map<pair<int,int>,vector<pair<int,int>>>;
        vector<Lines> model(rules.size());
        int winners=0,passes=0;
        for(const auto &h:train){
            vector<Fit> good=learn(h,real);
            if(good.empty())continue;
            ++passes;
            Fit best=good[0]; int ties=0;
            for(Fit f:good)ties+=f.e*rules[best.c].denom()==best.e*rules[f.c].denom();
            winners+=ties==1;
            int j=0;
            for(Fit f:good){
                int b=1+(j<ties?2:0)+(j==0&&ties==1?4:0);
                model[f.c][{f.a,f.b}].push_back({h.id,b});
                ++j;
            }
        }
        ll pairs=0;
        for(int i=0;i<int(rules.size());++i)if(!model[i].empty()){
            const Rule &r=rules[i];
            int w=r.p+abs(r.q),tol=real?scale*19*w/36:scale*w/3;
            // 首个检验值索引到候选直线，其余值逐点查。
            using Item=Lines::value_type;
            map<int,vector<const Item*>> index;
            for(const auto &it:model[i]){
                auto [a,b]=it.first;
                int z0=a+b*test[0].base;
                for(int z=z0/scale-4;z<=z0/scale+4;++z)
                    if(abs(z0-z*scale)<=tol)index[z].push_back(&it);
            }
            for(const auto& h:test){
                auto z=r.combine(h);
                auto found=index.find(z[0]); if(found==index.end())continue;
                for(const auto *ptr:found->second){
                    auto [a,b]=ptr->first;
                    bool ok=true;
                    for(int j=1;j<r.len();++j){
                        int resid=scale*z[j]-a-b*(h.base+j*h.step);
                        if(abs(resid)>tol){ok=false;break;}
                    }
                    if(ok)for(auto [v,bits]:ptr->second){
                        record[v+h.id][real]|=bits<<(3*block); ++pairs;
                    }
                }
            }
        }
        fprintf(stderr,"real %d, split %d, train %zu, qualifying %d, unique %d, hits with multiplicity %lld\n",
                real,block,train.size(),passes,winners,pairs);
    }
    void run(){
        for(int d:{2,1}){
            auto A=build(0,d), B=build(d==2?1:4,d);
            for(int real=0;real<2;real++){
                join(B,A,real,2*(2-d));
                join(A,B,real,2*(2-d)+1);
            }
        }
        printf("F7,F30,F50,F70,F110,F130,F160,F190,integer,real\n");
        assert((record.at(target)[0]&7)==7 && (record.at(target)[1]&7)==7);
        fprintf(stderr,"rows %zu, target %d %d\n",record.size(),record.at(target)[0],record.at(target)[1]);
        for(const auto &[code,bits]:record){
            for(int i=0;i<8;i++)printf("%d,",lo[i]+(code/place[i])%radix[i]);
            printf("%d,%d\n",bits[0],bits[1]);
        }
    }
};
int main(){Data d;d.read();d.run();}

