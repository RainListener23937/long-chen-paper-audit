#include <iostream>
#include <vector>
#include <cassert>
#include <array>
#include <cstdio>
using namespace std;
struct eq{
 int n,b,c[8];
};
struct candidate{int group,wt;vector<eq> lines;};
int main(){
 int t;for(int k=0;k<16;k++)cin>>t;
 int n;cin>>n;
 vector<candidate> rules(n);
 for(auto&rule:rules){
  int m;cin>>rule.group>>m>>rule.wt;rule.lines.resize(m);
  for(auto &s:rule.lines){
    cin>>s.n>>s.b;for(int&a:s.c)cin>>a;
  }
 }
 int stats[5][13]={};
 int id,v[8];
 while(cin>>id){
    for(int&j:v)cin>>j;
    int types=0;
    for(auto&rule:rules){
        int flags=1;
        for(auto&s:rule.lines){
           int w=s.b;
           for(int i=0;i<8;i++)w+=v[i]*s.c[i];
           w=abs(w);
           if(258*w>29*rule.wt*s.n){flags=0;break;}
           if(2*w==s.n)flags&=~2;
           if(5*w>2*s.n)flags&=~4;
           if(86*w>29*s.n)flags&=~8;
        }
        types|=flags*rule.group;
    }
    ++stats[id][0]; for(int i=0;i<12;i++)stats[id][i+1]+=bool(types&(1<<i));
    if(id==2&&types)cerr<<v[6]<<","<<v[7]<<","<<types<<"\n";
 }
 for(auto&r:stats)for(int i=0;i<13;i++)printf("%d%c",r[i],i==12?'\n':',');
}
