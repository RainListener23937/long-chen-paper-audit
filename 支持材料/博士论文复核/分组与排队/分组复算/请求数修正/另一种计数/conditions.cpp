// Direct exhaustive conditional denominators and independent filtering of all positive tables.
#include <cassert>
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <numeric>
#include <cstdio>
using namespace std;
using i64=long long;
using vals=array<int,8>;
const vals red={12,28,58,110,140,167,184,205}, blue={11,32,65,98,136,173,198,220}, black={14,74,115,154,235,264,305,330}, n={7,30,50,70,110,130,160,190};
int sgn(int v){return (v>0)-(v<0);}
struct point{
 int f,l,g,gap;
};
point observation(int k,int f){
 int l=red[k]+blue[k]-f;
 return {f,l,f-l,abs(f-l)};
}
point orig[8],seq[8],available[8][16];int num[8];
int weight[2][8];
struct stats{
 i64 a[2]={},b[2]={};
 int kinks[2]={1,1},weak[2]={1,1};
 bool directed=true,tiefree=true,keep6=true,keepeven=true,sameabs=true;
 int crossings=0,distance=0;
 uint64_t multi=0;
 void step(int i,const point *p) {
    const auto &x=p[i];
    multi+=1ULL<<(x.gap*4);
    sameabs&=x.gap==orig[i].gap;
    directed&=sgn(x.g)==sgn(orig[i].g);
    tiefree&=x.g!=0;
    distance=max(distance,abs(x.f-orig[i].f));
    if(i<6)keep6&=(x.f==orig[i].f);
    if(i%2)keepeven&=(x.f==orig[i].f);
    if(i<1)return;
    crossings+=x.g*p[i-1].g<0;
    for(int mode=0;mode<2;mode++){
       int s=weight[mode][i];
       int dg=(x.g-p[i-1].g)*s;a[mode]+=i64(dg)*dg;
       if(i<2)continue;
       int t=weight[mode][i-1];
       int dd=dg-(p[i-1].g-p[i-2].g)*t;b[mode]+=i64(dd)*dd;
       for(auto field:{&point::f,&point::l}){
          auto bend=[&](const point*row){return sgn((row[i].*field-row[i-1].*field)*s-(row[i-1].*field-row[i-2].*field)*t);};
          int q=bend(p),ref=bend(orig);
          kinks[mode]&=q==ref;
          weak[mode]&=q==ref||ref==0;
       }
    }
 }
};
stats reference_data;
i64 ntables[29][13];
void record(const stats &v,int flag=0){
 auto near=[](i64 actual,i64 target){return 3*target<=4*actual&&4*actual<=5*target;};
 bool smooth[2],close[2];
 for(int j=0;j<2;j++){
  smooth[j]=v.a[j]<=reference_data.a[j]&&v.b[j]<=reference_data.b[j];
  close[j]=near(v.a[j],reference_data.a[j])&&near(v.b[j],reference_data.b[j]);
 }
 bool d=v.directed,t=v.tiefree&&v.crossings==reference_data.crossings;
 bool o=smooth[0],m=smooth[1],a=close[0],b=close[1],e=v.kinks[0],f=v.weak[0],g=v.kinks[1],h=v.weak[1];
 bool ok[29]={true,v.tiefree,t,d,o,m,o&&t,m&&t,o&&d,m&&d,a,b,a&&t,b&&t,e,f,g,h,
              v.distance<=1,v.distance<=2,v.distance<=3,e&&d,f&&d,g&&d,h&&d,
              v.multi==reference_data.multi,v.sameabs,v.keep6,v.keepeven};
 if(flag){
  for(int i=0;i<29;i++)if(ok[i])for(int j=0;j<12;j++)ntables[i][1+j]+=bool(flag&(1<<j));
 }else{
  for(int i=0;i<29;i++)ntables[i][0]+=ok[i];
 }
}
template<int I>void walk(stats p){
 for(int j=0;j<num[I];j++){
   seq[I]=available[I][j];
   stats q=p;
   q.step(I,seq);
   if constexpr(I==7)record(q);
   else walk<I+1>(q);
 }
}
int main(){
 int m=1;
 for(int i=1;i<8;i++)m=lcm(m,n[i]-n[i-1]);
 for(int i=0;i<8;i++){
  if(i){weight[0][i]=1;weight[1][i]=m/(n[i]-n[i-1]);}
  orig[i]=observation(i,red[i]);reference_data.step(i,orig);
  for(int f=0;f<black[i];f++){
     auto x=observation(i,f);
     if(0<=x.l&&x.l<black[i]&&x.gap<=15)available[i][num[i]++]=x;
  }
 }
 walk<0>(stats{});
 while(true){
    stats v;
    int val;
    if(scanf("%d,",&val)!=1)break;
    seq[0]=observation(0,val);v.step(0,seq);
    for(int i=1;i<8;i++){assert(scanf("%d,",&val)==1);seq[i]=observation(i,val);v.step(i,seq);}
    int flags;assert(scanf("%d",&flags)==1);record(v,flags);
 }
 for(int i=0;i<29;i++){
    for(int j=0;j<13;j++)printf("%lld%c", ntables[i][j],j==12?'\n':',');
 }
}
