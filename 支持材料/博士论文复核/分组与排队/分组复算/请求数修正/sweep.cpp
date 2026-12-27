// 图 6-4。精确对照搜索。每条条件消去常数、档号和两端的请求数差。
// 只有单个表码参与去重。比较式中的整数倍没有转成浮点数。
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <numeric>
#include <vector>
using namespace std;
using Row=array<int,8>;
using Wide=long long;
struct Test{
  Row v{};
  int norm=0,limit=0,c=0;
  int dot(const Row& z) const {
    int s=c;
    for(int j=0;j<8;j++)s+=v[j]*z[j];
    return abs(s);
  }
};
struct Bound {
  Row v{};
  int last=0,lo=0,hi=0;
  bool pass(const Row& d) const {
    int s=0;
    for(int j=0;j<=last;j++)s+=v[j]*d[j];
    return lo<=s && s<=hi;
  }
};
struct Count {
  Row orig[3],total{},low{},len{},d{},scale{};
  int original=0,all=1,visited=0;
  Wide calls=0;
  vector<Row> rows[3];
  map<int,int> flags;
  int mode;
  vector<Test> tests;
  vector<Bound> bounds[8];
  void init(){
    for(auto& row:orig)for(int& x:row)cin>>x;
    int h;
    for(int t=0;t<3;t++){
      cin>>h;rows[t].resize(h);
      for(Row& r:rows[t])for(int& x:r)cin>>x;
    }
    assert(cin);
    for(int j=7;j>=0;j--){
      total[j]=orig[0][j]+orig[1][j];
      low[j]=max({0,total[j]-orig[2][j]+1,(total[j]-15+1)/2});
      len[j]=total[j]-2*low[j]+1;
      assert(len[j]>0 && orig[0][j]>=low[j] && orig[0][j]<low[j]+len[j]);
      if(j<7)assert(low[j]+len[j]<=low[j+1]);
      scale[j]=all; all*=len[j]; original+=(orig[0][j]-low[j])*scale[j];
    }
  }
  void extend(int pos,int id){
    calls++;
    if(pos==8){
      int exact=1,small=1,sharp=1;
      for(const auto &a:tests){
        int t=a.dot(d);
        assert(2*t<=a.norm);
        if(2*t==a.norm)exact=0;
        if(5*t>2*a.norm)small=0;
        if(86*t>29*a.norm)sharp=0;
      }
      int f=1|(exact<<1)|(small<<2)|(sharp<<3);
      flags[id]|=(mode?f:0)|(f<<4)|(mode==2?f<<8:0);
      return;
    }
    for(int j=0;j<len[pos];j++){
      d[pos]=j;
      bool good=true;
      for(const auto& a:bounds[pos])
        if(!a.pass(d)){good=false;break;}
      if(good)extend(pos+1,id+j*scale[pos]);
    }
  }
  void count(int x,int y,int t,int p,int q){
    visited++;
    tests.clear();
    for(auto &b:bounds)b.clear();
    mode=(p<=4 && abs(q)<=4 && min(p,abs(q))==1);
    if(x==0 && y==1 && p==1 && q==2 && t==2)mode=2;
    for(auto r:rows[abs(t)]){
      Test a;
      for(int i=0;i<8-abs(t);i++){
        a.norm+=abs(r[i]);
        auto add=[&](int who,int k,int s){
          if(who==2)a.c+=s*orig[2][k];
          else if(who==1){ a.v[k]-=s;a.c+=s*(total[k]-low[k]); }
          else { a.v[k]+=s;a.c+=s*low[k]; }
        };
        add(x,i+max(t,0),p*r[i]);
        add(y,i+max(-t,0),q*r[i]);
      }
      a.limit=a.norm/2;
      tests.push_back(a);
      // 只固定前 0..j 列时，余项独立取各自端点，得到允许的最大最小值。
      int mn=a.c,mx0=a.c;
      for(int j=7;j>=0;j--){
        if(!a.v[j])continue;
        bounds[j].push_back({a.v,j,-a.limit-mx0,a.limit-mn});
        int g=(len[j]-1)*a.v[j];
        mn+=min(g,0);mx0+=max(g,0);
      }
      if(mn>a.limit || mx0<-a.limit)return;
    }
    for(auto &b:bounds)
      sort(b.begin(),b.end(),[](const Bound& x,const Bound& y){
        return (x.hi-x.lo)*Wide(abs(y.v[y.last]))<(y.hi-y.lo)*Wide(abs(x.v[x.last]));
      });
    extend(0,0);
  }
  void run(){
    init();
    for(int x=0;x<3;x++)for(int y=x+1;y<3;y++)for(int t=-2;t<=2;t++)
      for(int p=1;p<=8;p++)for(int q=-8;q<=8;q++)if(q&&gcd(p,abs(q))==1)
        count(x,y,t,p,q);
    assert(visited==1290 && flags.at(original)==4095);
    cerr<<all<<" tables, "<<visited<<" rules, "<<calls<<" prefixes, "<<flags.size()<<" hits.\n";
    for(auto [id,f]:flags){
      for(int j=0;j<8;j++)cout<<low[j]+id/scale[j]%len[j]<<',';
      cout<<f<<'\n';
    }
  }
};
int main(){Count scan;scan.run();}

