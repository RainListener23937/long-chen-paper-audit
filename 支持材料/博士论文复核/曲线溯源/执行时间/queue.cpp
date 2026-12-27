// Figure 6-3. Single-threaded paired FCFS, LCFS and S/T simulations. See 协议.md.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <queue>
#include <random>
#include <string>
#include <vector>
using namespace std;
constexpr int npts=7, jobs=190, m=5;
constexpr int sizes[]={7,30,70,100,130,160,190};
constexpr double tol=1e-8;
using Four=array<double,4>;
using Chart=array<array<double,npts>,3>;
using TimeSet=array<double,jobs>;
constexpr Four obsF={754.456355,1652.835425,2457.970476,3844.634412};
constexpr Four obsL={658.500300,1458.533872,2257.729718,3547.572554};
constexpr Four obsQ={549.251697,876.468513,1359.329584,1986.226384};
constexpr int egap[]={3,6,12}, egrid[]={5,7,12};
constexpr int allstatus=7;
inline int lowint(double x) {return int(ceil(x-tol));}
inline int highint(double x) {return int(floor(x+tol));}
inline bool rising(const double* a){return a[0]<a[1] && a[1]<a[2] && a[2]<a[3];}

// I. Integer gap multipliers. A gap must be within E of h*k, h >=60, k integer.
bool gapsearch(const Four &g,int i,double lo,double hi,int e) {
    if(i==4) return true;
    int s=max(1,lowint((g[i]-e)/hi)), t=highint((g[i]+e)/lo);
    for(int k=s;k<=t;k++){
        double l=max(lo,(g[i]-e)/k), h=min(hi,(g[i]+e)/k);
        if(l<=h+tol && gapsearch(g,i+1,l,h,e)) return true;
    }
    return false;
}
// Returns 1 for 1pqr, 2 for 12pq, 4 for 1223. All relevant bits set.
int gaps(const Four &g,int e) {
    double lo=max(60.,g[0]-e),hi=g[0]+e;
    if(hi+tol<lo || *min_element(g.begin(),g.end())<60-e-tol) return 0;
    double l=max(lo,(g[1]-e)/2),h=min(hi,(g[1]+e)/2);
    if(l<=h+tol){
        double l2=max({l,(g[2]-e)/2,(g[3]-e)/3});
        double h2=min({h,(g[2]+e)/2,(g[3]+e)/3});
        if(l2<=h2+tol) return 7;
        if(gapsearch(g,2,l,h,e)) return 3;
    }
    return gapsearch(g,1,lo,hi,e)?1:0;
}

// II. Shared lattice. For fixed coefficients, intercept feasibility reduces to
// pairwise interval intersections for h. All inequalities include the boundary.
struct Lattice{
    double z[12],k[12],twice;
    int result=0;
    bool inc;
    Lattice(const double *x,const double *y,const double *w,int eps):twice(2*eps),inc(rising(w)){
        double p[8];
        copy(x,x+4,p);
        copy(y,y+4,p+4);
        sort(p,p+8);
        z[0]=p[0]; z[1]=p[7];
        for(int i=1;i<=6;i++) z[i+1]=p[i];
        for(int i=0;i<4;i++) z[i+8]=w[i];
        for(int i=11;i>=0;i--) z[i]-=z[0];
        k[0]=0;
    }
    void extend(int i,double lo,double hi,int q){
        if(i==12){
            result|=2;
            if(abs(k[11]-3*k[10]+3*k[9]-k[8])<tol) result|=4;
            return;
        }
        if(i==8 && !q){
            result|=1;
            if(inc) for(int j=1;j<=4 && result<allstatus;j++) extend(i,lo,hi,j);
            return;
        }
        double scale=q?q:1;
        double v=z[i];
        double low=(v-twice)/((v-twice)<0?lo:hi);
        double high=(v+twice)/((v+twice)<0?hi:lo);
        int first=lowint(low*scale), last=highint(high*scale);
        if(!q){
            first=max(first,i==2?0:int(k[i-1]));
            last=min(last,int(k[1]));
        }else if(i>8) first=max(first,int(lround(k[i-1]*q)));
        for(int t=first;t<=last;t++){
            k[i]=t/scale;
            double l=lo,h=hi;
            for(int j=0;j<i;j++){
                double delta=k[i]-k[j], value=v-z[j];
                if(abs(delta)<tol){
                    if(abs(value)>twice+tol) {l=h+1;break;}
                }else{
                    if(delta<0){value=-value;delta=-delta;}
                    l=max(l,(value-twice)/delta);
                    h=min(h,(value+twice)/delta);
                }
                if(l>h+tol) break;
            }
            if(l<=h+tol) extend(i+1,l,h,q);
            if(result==allstatus || (!inc && result))return;
        }
    }
    int run(){
        if(z[1]+tol<1200)return 0;
        int last=highint((z[1]+twice)/60);
        for(int d=1;d<=last;d++){
            k[1]=d;
            double lo=max(60.,(z[1]-twice)/d),hi=(z[1]+twice)/d;
            if(lo<=hi+tol) extend(2,lo,hi,0);
            if(result==allstatus || (!inc && result))break;
        }
        return result;
    }
};
struct Stat{
    int code[3]={0,0,0};
    void add(int e,int gap,int grid){
        code[e]|=gap|(grid<<3);
        if(gap&4) code[e]|=grid<<6;
    }
};
struct Count{
    long n=0,hit[3][9]={};
    void add(const Stat &x){
        n++;
        for(int e=0;e<3;e++)for(int k=0;k<9;k++)hit[e][k]+=!!(x.code[e]&(1<<k));
    }
};
struct Report{
    Count direct,scan,S,C;
    double sums[3][4]={};
    long separated=0;
    void add(const Chart &chart){
        Stat d,s;
        bool sep=true,close=true,above=true;
        for(int j=0;j<4;j++){
            double f=chart[0][j+3],l=chart[1][j+3],q=chart[2][j+3];
            for(int i=0;i<3;i++) sums[i][j]+=chart[i][j+3];
            above&=(f>l);
            sep&=(f-l>=60 && l>q);
            double rg=(f-l)/(obsF[j]-obsL[j]), rt=(f+l)/(obsF[j]+obsL[j]);
            close&=(rg>=.5 && rg<=1.5 && rt>=.65 && rt<=1.35);
            if(j==3){sep&=(q<=.35*(f+l)); close&=(q>=.175*(f+l));}
        }
        separated+=above;
        for(int first=3;first>=0;first--)for(int u=0;u<2;u++)for(int v=u+1;v<3;v++){
            const double *x=chart[u].data()+first,*y=chart[v].data()+first,*z=chart[3-u-v].data()+first;
            if(!rising(x)||!rising(y))continue;
            bool designated=(first==3 && u==0 && v==1);
            bool positive=x[0]>y[0];
            Four g;
            for(int i=0;i<4;i++) g[i]=positive?x[i]-y[i]:y[i]-x[i];
            int oldGap=0,oldGrid=0;
            for(int e=0;e<3;e++){
                int gp=oldGap==allstatus?allstatus:gaps(g,egap[e]);
                int gr=oldGrid==allstatus?allstatus:Lattice(x,y,z,egrid[e]).run();
                assert((gp&oldGap)==oldGap && (gr&oldGrid)==oldGrid);
                oldGap=gp;oldGrid=gr;
                if(designated)d.add(e,positive?gp:0,gr);
                s.add(e,gp,gr);
            }
        }
        direct.add(d);scan.add(s);
        if(sep)S.add(d);
        if(sep && close)C.add(d);
    }
    void save(const string &path,int scenario,int round){
        ofstream out(path);
        out<<"scenario,round,scope,N,Egap,Egrid,1pqr,12pq,1223,pair,triple,AP,bothPair,bothTriple,bothAP,all_F_above_L\n";
        auto lines=[&](const Count &r,const string &name){
            for(int e=0;e<3;e++){
                out<<scenario<<","<<round<<","<<name<<","<<r.n<<","<<egap[e]<<","<<egrid[e];
                for(int k=0;k<9;k++)out<<","<<r.hit[e][k];
                out<<","<<separated<<"\n";
            }
        };
        lines(direct,"direct");lines(scan,"scan");lines(S,"S");lines(C,"C");
        ofstream means(path+".means");
        means<<setprecision(12);
        for(int u=0;u<3;u++){
            means<<scenario<<","<<round<<","<<"FLQ"[u];
            for(int j=0;j<4;j++)means<<","<<sums[u][j]/direct.n;
            means<<"\n";
        }
    }
};

// III. Scheduling.
struct Stream{
    mt19937_64 eng;
    Stream(int scene):eng(202612270000ULL+scene){}
    double U(){return ((eng()>>12)+.5)*0x1p-52;}
    double exp1(){return -log(U());}
    void draw(int type,int n,TimeSet &a,TimeSet &p){
        for(int i=0;i<n;i++){
            a[i]=type==3 && i?a[i-1]+exp1()/25:0;
            p[i]=type==5?(U()<.25?9.:1.):exp1();
            if(type==4||type==6)p[i]*=1+.12*(1-2*(i+.5)/n);
        }
    }
};
inline int lightest(const double *w){
    int j=0;
    for(int u=1;u<m;u++)if(w[u]<w[j])j=u;
    return j;
}
array<double,3> batch(int n,const TimeSet &p){
    double f=0,l=0,q=0,tf[m]={},tl[m]={},tq[m]={};
    TimeSet a;
    for(int i=0;i<n;i++){
        f+=(tf[lightest(tf)]+=p[i]);
        l+=(tl[lightest(tl)]+=p[n-1-i]);
        a[i]=p[i];
    }
    sort(a.begin(),a.begin()+n);
    // SPT completion epochs are nondecreasing in dispatch order. Use oldest server first.
    for(int i=0;i<n;i++)q+=(tq[i%m]+=a[i]);
    return {f,l,q};
}
array<double,3> released(int n,const TimeSet &a,const TimeSet &p){
    array<double,3> y={};
    TimeSet key;
    for(int i=0;i<n;i++)key[i]=p[i]*exp(-a[i]/10.);
    for(int kind=0;kind<3;kind++){
        double t[m]={};
        int next=0,stack[jobs],top=0;
        using Item=pair<double,int>;
        priority_queue<Item,vector<Item>,greater<Item>> heap;
        for(int j=0;j<n;j++){
            int s=lightest(t);
            if((kind==0 || (kind==1 && !top) || (kind==2 && heap.empty())) && next<n)t[s]=max(t[s],a[next]);
            int i;
            if(kind==0)i=next++;
            else if(kind==1){
                while(next<n && a[next]<=t[s])stack[top++]=next++;
                assert(top>0);
                i=stack[--top];
            }else{
                while(next<n && a[next]<=t[s]){heap.emplace(key[next],next);next++;}
                assert(!heap.empty());
                i=heap.top().second;heap.pop();
            }
            assert(t[s]>=a[i]);
            t[s]+=p[i];
            y[kind]+=t[s]-a[i];
        }
    }
    return y;
}
Chart generate(Stream &rng,int type){
    TimeSet a,p;
    Chart chart={};
    int reps=type==6?16:1;
    for(int r=0;r<reps;r++){
        if(type==2)rng.draw(type,jobs,a,p);
        for(int col=0;col<npts;col++){
            int n=sizes[col];
            if(type!=2)rng.draw(type,n,a,p);
            auto y=type==3?released(n,a,p):batch(n,p);
            for(int i=0;i<3;i++)chart[i][col]+=y[i]/reps;
        }
    }
    double scale=2*3696.1/(chart[0][6]+chart[1][6]);
    for(auto &line:chart)for(double &y:line)y*=scale;
    return chart;
}
void selftest(){
    Four g;
    for(int i=0;i<4;i++)g[i]=obsF[i]-obsL[i];
    for(int j=0;j<3;j++){
        int gap=gaps(g,egap[j]);
        int grid=Lattice(obsF.data(),obsL.data(),obsQ.data(),egrid[j]).run();
        assert(gap==7 && (grid&1));
        assert((j==0 && grid==1)||(j>0 && grid==7));
    }
    assert(!(gaps(g,2)&4));
    Stream test(998);
    TimeSet a,p;
    for(int type:{1,5})for(int n:sizes){
        test.draw(type,n,a,p);
        auto x=batch(n,p),y=released(n,a,p);
        for(int i=0;i<3;i++)assert(abs(x[i]-y[i])<1e-9);
    }
}
int main(int argc,char **argv){
    selftest();
    if(argc<3)return 0;
    int type=atoi(argv[1]),runs=atoi(argv[2]);
    Stream rng(type);
    Report main,coarse;
    bool quantize=type==1||type==6;
    string name="case"+to_string(type);
    for(int i=0;i<runs;i++){
        auto chart=generate(rng,type);
        main.add(chart);
        if(quantize){
            for(auto &line:chart)for(double &x:line)x=round(x/25.)*25.;
            coarse.add(chart);
        }
    }
    main.save(name+".csv",type,0);
    if(quantize)coarse.save(name+"_25.csv",type,25);
    cout<<type<<" "<<runs<<" "<<main.S.n<<" "<<main.C.n<<endl;
    return 0;
}
