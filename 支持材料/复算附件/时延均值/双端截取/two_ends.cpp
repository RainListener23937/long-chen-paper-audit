// 继承时延范围/bounds.cpp 的图面格输入和参数矩形排除，另容许少数越上限的独有项。
// 用法 ends 模式(1=嵌套,2=交叉) 上端额度E 方向(0=正,1=反) 反向低格 最少共用
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cassert>
#include <vector>
#include <iostream>
using namespace std;
constexpr int n=12000,B=932,H=734,Q=1000000;
using I=long long;
struct Data{
  int a,b,mx=-1,mn=999,high[B];
  int m[B],h[B][16],low[B];
  int sum[B][H+1];
  void read(){
    cin>>a>>b;
    for(int x=0;x<B;x++){
      int k,j;cin>>k; assert(k>=1);
      for(int r=0;r<k;r++){
        cin>>j;if(r==0)low[x]=j;high[x]=j;
        sum[x][j]=1;
      }
      for(int r=1;r<=H;r++)sum[x][r]+=sum[x][r-1];
      cin>>m[x];assert(m[x]<=13);
      for(int r=0;r<m[x];r++){cin>>h[x][r];mx=max(mx,h[x][r]);mn=min(mn,h[x][r]);}
    }
  }
  bool hit(int col,int f,int t) const {return f<=t&&sum[col][max(t,0)]>sum[col][min(f-1,H)];}
} S,T;
int col[n+1],L[B],U[B],st,wd,dt,ct;
I lb[H],ub[H],slo[H],shi[H];
int d2l[H],d2r[H],s2l[H],s2r[H];
int ma[n+1],mb[n+1],ca[n+1],cb[n+1];
int extra_min,extra_max,mreq,small,prior;
bool rev=false,crossing;
int K=10000,E,top;
long long attempts=0,states=0;
string tag;
constexpr I FACT=733000LL;
int dM=450,dR=450;
bool valid(int a,int b,int u,int v){
  attempts++;long long initial=states; prior=n-K;
  I floor,possible_low,ceil;
  if(rev){
    floor=I(S.mn-S.a+1)*(Q-u);possible_low=0;
    ceil=I(S.b-S.a+1)*(Q-u);
    for(int h=T.a;h<=T.b;h++){
      lb[h]=I(a)+I(h-T.a)*u;
      ub[h]=I(b)+I(h-T.a+1)*v;
    }
    if (lb[top]>ceil||ub[ct]<possible_low || ub[small]<possible_low || ub[T.b]<I(mreq-S.a)*(Q-v))return false;
    // 反向归一化。S 为右图，T 为左图。时延表先换到各自最低格下沿起算的格数。
    using Z=__int128;
    I den=14000000LL*wd;
    I tx=tag=="AD"?1052000LL:(tag=="BE"?1265000LL:1684000LL);
    I sm=(dt*1000LL-500)*733*wd-(S.a-1)*den;
    I sx=(dt*1000LL+500)*733*wd-(S.a-1)*den;
    I tm=(tx-500-st*1000LL)*733*14000-(T.a-1)*den;
    I tmx=(tx+500-st*1000LL)*733*14000-(T.a-1)*den;
    assert(sm>0&&tm>0);
    Z rhsLow=Z(Q-v)*sm-Z(b)*den-Z(v)*tmx;
    Z rhsHigh=Z(Q-u)*sx-Z(a)*den-Z(u)*tm;
    if(n*rhsLow>Z(n-K)*max(0LL,ceil-lb[T.a])*den)return false;
    if(-n*rhsHigh>Z(E)*max(0LL,ub[T.b])*den)return false;
    for(int h=S.a;h<=S.b;h++){
      slo[h]=I(h-S.a)*(Q-v);
      shi[h]=I(h-S.a+1)*(Q-u);
    }
  } else {
    floor=shi[S.mn];possible_low=slo[S.a];
    ceil=I(st+wd)*Q*733;
    for(int h=T.a;h<=T.b;h++){
      int l=14000*(h-1)-733*dt,r=h*14000-733*dt;
      lb[h]=I(a)*FACT+min(I(l)*u,I(l)*v);
      ub[h]=I(b)*FACT+max(I(r)*u,I(r)*v);
    }
    if (lb[top]>ceil||ub[ct]<possible_low||ub[T.b]<slo[mreq])return false;
    // 若两项都舍入到表值，均值约束给出初步排除条件。__int128 防止总和溢出。
    int tx=tag=="AD"?1052000:(tag=="BE"?1265000:1684000);
    // 单位是 733000000000 分之一毫秒。半个末位乘斜率的系数为 366.5，向外放到 367。
    I baseMin=I(a)*FACT-367LL*v, baseMax=I(b)*FACT+367LL*v;
    if(__int128(n)*baseMax < __int128(K)*slo[S.a]+__int128(n-K)*min(lb[T.a],slo[S.a]))return false;
    if(__int128(n)*(baseMin-(tx+500LL)*FACT)>__int128(E)*max(0LL,ub[T.b]-slo[S.a]))return false;
    if(__int128(n)*((tx-500LL)*FACT-baseMax)>__int128(n-K)*max(0LL,ceil-lb[T.a]))return false;
  }
  int j=S.a,k=S.a;
  for(int h=T.a;h<=T.b;h++){
    while(j<=S.b && shi[j]<lb[h])++j;
    while(k<=S.b && slo[k]<=ub[h])++k;
    d2l[h]=j;d2r[h]=k-1;
  }
  j=T.a;k=T.a;
  for(int h=S.a;h<=S.b;h++){
    while(j<=T.b && ub[j]<slo[h])++j;
    while(k<=T.b && lb[k]<=shi[h])++k;
    s2l[h]=j;s2r[h]=k-1;
  }
  // p[i] 表示已遇到的当前 S 列强制高度，cost[i] 表示上端独有项的保守最少消耗。
  // 取并集与最小值的松弛可能留下伪解，只作为排除依据。
  int *p=ma,*q=mb,*cost=ca,*next=cb,low=0,high=0;
  p[0]=0;cost[0]=0;
  int okX[B],okY[B];
  bool early=false;
  // 交叉时只要 S 提前取满，未处理的 T 余项不超过上端预算 E。
  int add=crossing?E:0;
  auto endEarly=[&](){extra_min=0;extra_max=E;return early;};
  for(int y=0;y<B;y++){
    // 粗矩形推到五千状态后可先对半继续。所有进入结果的细矩形均处理到最后一列。
    if((b-a>dM||v-u>dR)&&states-initial>5000&&!rev) return true;
    const int size=U[y]-L[y]+1;
    int d1=0,tar=0,upper=0;
    for(int r=0;r<T.m[y];r++){
      int t=T.h[y][r];
      d1+=(ub[t]<possible_low);
      if(lb[t]>=floor){
        upper|=1<<r;
        // 嵌套时，若上端未高过 S 的强制最高点，或严格低于 T 第 E+1 高，
        // 它就不能因为太高被 S 舍掉。
        if(crossing||E==0||ub[t]<=slo[S.mx]||t<top)tar|=1<<r;
      }
    }
    int minAbove=lb[T.low[y]]>=floor?size:__builtin_popcount(upper);
    int from=crossing?minAbove:max(minAbove-E,__builtin_popcount(tar));
    if (lb[T.low[y]]>=floor && (T.high[y]<top||ub[T.high[y]]<=slo[S.mx]))from=size;
    int to=ub[T.high[y]]<possible_low?add:size-d1+add;
    if(crossing && U[y]>=n-E && high+size+E>=n)early=true;
    if(from>to||low==n)return endEarly();
    for(int x=col[low+1];x<=col[min(n,high+to)];x++){
      int pos=0;
      for(int r=0;r<T.m[y];r++){
        int t=T.h[y][r];if(S.hit(x,d2l[t],d2r[t]))pos|=1<<r;
      }
      okY[x]=pos;pos=0;
      for(int r=0;r<S.m[x];r++){
        int t=S.h[x][r];
        // 若 S 的这一高度可能越过 T 的上限，放宽到无须在 T 里另找到匹配。
        if(T.hit(y,s2l[t],s2r[t])||(crossing&&E>0&&shi[t]>=lb[T.mx]))pos|=1<<r;
      }
      okX[x]=pos;
    }
    int m0=n+1,m1=-1;
    fill(q+low,q+min(n,high+to)+1,-1);
    auto push=[&](int t,int bits,int price){
      if(price>E)return;
      if(q[t]<0){q[t]=bits;next[t]=price;}
      else {q[t]|=bits;next[t]=min(next[t],price);}
      m0=min(m0,t);m1=max(m1,t);
    };
    for(int i=low;i<=high;i++)if(p[i]>=0){
      states++;
      if(i==n){early=true;continue;}
      int x=col[i+1],prev=p[i];
      if(from==0)push(i,prev,cost[i]+minAbove);
      int seen=0;
      for(int j=i+1;j<=min(n,i+to);){
        int end=min({i+to,U[x],n});
        int must=(1<<S.m[x])-1;
        int missing=__builtin_popcount(must&~prev);
        if(missing>U[x]-j+1)break;
        seen|=okY[x];
        prev|=okX[x];
        int need=__builtin_popcount(must&~prev);
        if((seen&tar)==tar){
          int retained=min(size-d1,size-T.m[y]+__builtin_popcount(seen));
          int lo=max(i+(crossing?from:max(from,minAbove-E+cost[i])),j);
          int hi=min({end,U[x]-need,i+retained+add-(crossing?cost[i]:0)});
          int missingUpper=__builtin_popcount(upper&~seen);
          for(int t=lo;t<=hi;t++){
            int price=crossing?max(0,t-i-retained):max({0,missingUpper,minAbove-t+i});
            push(t,(t==U[x]?0:prev),cost[i]+price);
          }
        }
        if(need)break;
        j=end+1;x++;prev=0;
      }
    }
    if(m1<m0||U[y]-m1>n-K)return endEarly();
    low=max(m0,U[y]+K-n); high=m1;
    // 走过图例后，第 0 至 230 列内 T 独有项数不超过截至当前的 T 独有项数。
    if(y>=230)prior=min(prior,U[y]-low+add);
    swap(p,q);swap(cost,next);
  }
  extra_min=early?0:n-high;extra_max=min(n-K,n-low+add);
  return true;
}
void branch(int a,int b,int c,int d){
  if(!valid(a,b,c,d))return;
  if((b-a<=dM)&&(d-c<=dR)){
    if(!rev && T.a==588) printf("%d,%d,%d,%d,%d,%d,%d\n",a,b,c,d,extra_min,extra_max,prior);
    else printf("%d,%d,%d,%d,%d,%d\n",a,b,c,d,extra_min,extra_max);
    return;
  }
  if((b-a)*1LL*dR>=(d-c)*1LL*dM){
    int mid=a+(b-a)/2;branch(a,mid,c,d);branch(mid,b,c,d);
  }else{
    int mid=(c+d)/2;branch(a,b,c,mid);branch(a,b,mid,d);
  }
}
int main(int argc,char** argv){
  assert(argc==6 || argc==7);
  crossing=atoi(argv[1])==2;
  E=atoi(argv[2]);rev=atoi(argv[3]);K=atoi(argv[5]);
  if(argc==7)dM=dR=atoi(argv[6]);
  assert(K==10000 && E==13);
  cin>>tag>>st>>wd>>dt;
  if(rev){
    dM=10000; dR=50;T.read();S.read();
  }else{S.read();T.read();}
  assert(cin && S.mn>=S.a);
  assert(rev || T.mx<=T.b);
  for(int h=S.a;h<=S.b;h++){
    slo[h]=I(st*733+(h-1)*wd)*Q;
    shi[h]=I(st*733+h*wd)*Q;
  }
  for(int i=1;i<=n;i++){
    int x=931*i/12000;col[i]=x;
    if(!L[x])L[x]=i;
    U[x]=i;
  }
  vector<int> peaks,forced,topT,topS;
  for(int x=0;x<B;x++){
    for(int j=L[x];j<=U[x];j++)peaks.push_back(T.high[x]);
    for(int j=0;j<T.m[x];j++){forced.push_back(T.h[x][j]);topT.push_back(T.h[x][j]);}
    if(U[x]<=K)for(int j=0;j<S.m[x];j++)topS.push_back(S.h[x][j]);
  }
  sort(peaks.begin(),peaks.end());
  sort(forced.begin(),forced.end());
  sort(topT.rbegin(),topT.rend());sort(topS.rbegin(),topS.rend());
  assert(int(topT.size())>E&&int(topS.size())>E);
  top=topT[E];mreq=topS[crossing?E:0];
  ct=peaks[n-K];
  // 放宽 E 的高位遮挡时，均值和最低格已保证至少一个共用点不高于第 459 格。
  if(!rev && tag=="BE" && T.b==733)ct=459;
  if(rev){
    small=forced.size()>n-K?forced[n-K]:T.b;
    if(n-K<=2000)small=min(small,atoi(argv[4]));
    assert(small>=T.a && small<=T.b && mreq>=S.a);
    branch(-733*Q,733*Q,0,Q);
    fprintf(stderr,"%s reverse: %lld boxes, %lld states\n",tag.c_str(),attempts,states);
    return 0;
  }
  I minT=I(top-1)*14000-I(dt)*733;
  assert(minT>0);
  long long dmax=I(ct)*14000-I(dt)*733;
  assert(dmax>0 && dmax<minT);
  int maxr=1+int((I(st+wd)*733*Q-slo[S.mn])/(minT-dmax));
  int minmu=int((slo[S.mn]-dmax*maxr)/FACT)-1;
  fprintf(stderr,"%s T middle %d, peak %d, low intercept %d, high slope %d\n",tag.c_str(),ct,top,minmu,maxr);
  branch(minmu,(st+wd)*1000,0,maxr);
  fprintf(stderr,"%lld boxes, %lld states\n",attempts,states);
}
