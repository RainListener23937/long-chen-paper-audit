// A fresh feasibility search based on interval propagation of every coordinate.
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <array>
#include <cstdint>
#include <iostream>
#include <vector>
#include <unordered_map>
using namespace std;
using row=array<int,8>;
using point=uint64_t;
struct box {row l,r;};
struct inequality {int norm,offset;row a;int bound;};
vector<inequality> cuts;
unordered_map<point,int> tables;
long long visits=0,solutions=0;
int group=0;
int lowdiv(int top,int positive){return top>=0?top/positive:-((-top+positive-1)/positive);}
int highdiv(int top,int positive){return -lowdiv(-top,positive);}
bool tighten(box &z){
    for(;;){
      bool revisit=false;
      for(const auto &line:cuts){
        int low=line.offset, high=line.offset;
        for(int i=0;i<8;i++){
          int t=line.a[i];
          int a=t*z.l[i],b=t*z.r[i];
          low+=min(a,b);high+=max(a,b);
        }
        int c=line.bound;
        if(low>c||high< -c)return false;
        if(low>=-c && high<=c)continue;
        for(int i=0;i<8;i++){
          int t=line.a[i];if(t==0||z.l[i]==z.r[i]) continue;
          int a=t*z.l[i], b=t*z.r[i];
          int rmin= -c-high+max(a,b), rmax=c-low+min(a,b);
          int l=t>0?highdiv(rmin,t):highdiv(-rmax,-t);
          int r=t>0?lowdiv(rmax,t):lowdiv(-rmin,-t);
          if(l>z.l[i]){z.l[i]=l;revisit=true;}
          if(r<z.r[i]){z.r[i]=r;revisit=true;}
          if(z.l[i]>z.r[i])return false;
        }
      }
      if(!revisit)return true;
    }
}
void inspect(box z){
    visits++;
    if(!tighten(z))return;
    int j=-1;
    for(int i=7;i>=0;i--){
      const int w=z.r[i]-z.l[i];if(!w)continue;
      if(j<0||w<z.r[j]-z.l[j])j=i;
    }
    if(j>=0){
      int r=z.r[j];
      for(int x=z.l[j];x<=r;x++){z.l[j]=z.r[j]=x;inspect(z);}
      return;
    }
    int flags=15;
    for(const auto&cut:cuts){
       int v=cut.offset;
       for(int i=0;i<8;++i)v+=z.l[i]*cut.a[i];
       v=abs(v);
       assert(2*v<=cut.norm);
       if(2*v==cut.norm)flags&=~2;
       if(5*v>2*cut.norm)flags&=~4;
       if(86*v>29*cut.norm)flags&=~8;
    }
    point id=0;
    for(int v:z.l)id=id*256+v;
    tables[id]|=group*flags;
    solutions++;
}
int main(){
    box limits;
    for(int i=0;i<8;i++){cin>>limits.l[i]>>limits.r[i];assert(limits.l[i]>=0&&limits.r[i]<256);}
    int nrules;cin>>nrules;
    for(int j=0;j<nrules;j++){
       int m;cin>>group>>m;
       cuts.resize(m);
       for(auto &s:cuts){
          cin>>s.norm>>s.offset;
          for(auto &a:s.a)cin>>a;
          s.bound=s.norm/2;
       }
       inspect(limits);
    }
    assert(cin);
    cerr<<nrules<<" rules "<<visits<<" nodes "<<solutions<<" solutions "<<tables.size()<<" distinct.\n";
    vector<point> ids;for(auto &rec:tables)ids.push_back(rec.first);
    sort(ids.begin(),ids.end());
    unsigned total[12]={};
    for(point id:ids){
       for(int i=7;i>=0;i--)printf("%d,",int((id>>(8*i))&255));
       int val=tables[id];printf("%d\n",val);
       for(int i=0;i<12;i++)total[i]+=bool((val>>i)&1);
    }
    for(unsigned v:total)cerr<<v<<" ";cerr<<"\n";
}
