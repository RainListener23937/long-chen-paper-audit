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
int ma[n+1],mb[n+1];
int extra_min,extra_max,mreq,small;
bool reversedPair=false;
int K=6000;
long long attempts=0,states=0;
string tag;
// mu is the value of the short trace at the long trace's reference value dt, in 1e-6 ms.
// The slope sends a change in T to a change in S and is expressed in millionths.
constexpr I FACT=733000LL;
bool valid(int a,int b,int u,int v){
  attempts++;
  // S 的门槛不可能高于 S 最低一格的上端，低于该格下端的 T 读数也不能进入 S。
  I floor,possible_low,ceil;
  if(reversedPair){
    // 反方向以两侧最低格的底边为原点。用 (1-r)*s = b+r*t 收进有限矩形。
    floor=I(S.mn-S.a+1)*(Q-u),possible_low=0;
    ceil=I(S.b-S.a+1)*(Q-u);
    for(int h=T.a;h<=T.b;h++){
      lb[h]=I(a)+I(h-T.a)*u;
      ub[h]=I(b)+I(h-T.a+1)*v;
    }
    if (lb[T.mx]>ceil||ub[ct]<possible_low || ub[small]<possible_low || ub[T.b]<I(mreq-S.a)*(Q-v))return false;
    for(int h=S.a;h<=S.b;h++){
      slo[h]=I(h-S.a)*(Q-v);
      shi[h]=I(h-S.a+1)*(Q-u);
    }
  } else {
    floor=shi[S.mn],possible_low=slo[S.mn];
    ceil=I(st+wd)*Q*733;
    for(int h=T.a;h<=T.b;h++){
      int l=14000*(h-1)-733*dt,r=h*14000-733*dt;
      lb[h]=I(a)*FACT+min(I(l)*u,I(l)*v);
      ub[h]=I(b)*FACT+max(I(r)*u,I(r)*v);
    }
    if (lb[T.mx]>ceil||ub[ct]<possible_low||ub[T.mx]<slo[S.h[0][S.m[0]-1]])return false;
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
  // p[i] 为使用了 S 的 i 项后，尚未走完的 S 列哪些必有高度可能已配到。
  // -1 表示不可达。同一 i 的候选取并集，故保留的是必要条件。
  int *p=ma,*q=mb,low=0,high=0;p[0]=0;
  int okX[B],okY[B];
  for(int y=0;y<B;y++){
    const int size=U[y]-L[y]+1;
    int d1=0,d2=0; // must omit; must share
    for(int r=0;r<T.m[y];r++){
      int t=T.h[y][r];
      if(lb[t]>ceil)return false;
      d1+=ub[t]<possible_low;
      d2+=lb[t]>=floor;
    }
    int from=lb[T.low[y]]<floor?d2:size,to=size-d1;
    if(reversedPair && ub[T.high[y]]<possible_low)to=0;
    if(from>to)return false;
    // By nonnegativity of the slope the last d2 entries are obligatory.
    int tar=(1<<d2)-1;
    for(int x=col[low+1];x<=col[high+to];x++){
      int pos=0;
      for(int r=0;r<T.m[y];r++){
        int t=T.h[y][r];pos=(pos<<1)|S.hit(x,d2l[t],d2r[t]);
      }
      okY[x]=pos;
      pos=0;
      for(int r=0;r<S.m[x];r++){
        int t=S.h[x][r];pos=(pos<<1)|T.hit(y,s2l[t],s2r[t]);
      }
      okX[x]=pos;
    }
    int m0=n+1,m1=-1;
    fill(q+low,q+high+to+1,-1);
    for(int i=low;i<=high;i++)if(p[i]>=0){
      states++;
      int x=col[i+1],prev=p[i];
      if(from==0){
        q[i]=q[i]<0?prev:q[i]|prev;
        m0=min(m0,i);m1=max(m1,i);
      }
      // 若本列接受 k 个，则消耗 S 的 i+1..i+k。逐个可能的末列更新。
      // prev 和 seen 对各个高度独立放宽，最后未配到的 T 必有高度只能是额外项。
      int seen=0;
      for(int j=i+1;j<=i+to;){
        int end=min(i+to,U[x]);
        int must=(1<<S.m[x])-1;
        int missing=__builtin_popcount(must&~prev);
        if(missing>U[x]-j+1)break;
        seen|=okY[x];
        prev|=okX[x];
        int need=__builtin_popcount(must&~prev);
        if((seen&tar)==tar){
          int lo=max(i+from,j);
          int hi=min(min(end,U[x]-need),i+size-T.m[y]+__builtin_popcount(seen));
          if(lo<=hi){
            for(int t=lo;t<=hi;t++){
              int next=(t==U[x]?0:prev);
              q[t]=q[t]<0?next:q[t]|next;
            }
            m0=min(m0,lo);m1=max(m1,hi);
          }
        }
        if(need)break;
        j=end+1;x++;prev=0;
      }
    }
    if(m1<m0||U[y]-m1>n-K)return false;
    low=reversedPair?max(m0,U[y]+K-n):m0;high=m1;
    swap(p,q);
  }
  extra_min=n-high;extra_max=min(n-K,n-low);
  return true;
}
int dM=450,dR=450;
void branch(int a,int b,int c,int d){
  if(!valid(a,b,c,d))return;
  if((b-a<=dM)&&(d-c<=dR)){
    printf("%d,%d,%d,%d,%d,%d\n",a,b,c,d,extra_min,extra_max);
    return;
  }
  if((b-a)*1LL*dR>=(d-c)*1LL*dM){
    int mid=a+(b-a)/2;branch(a,mid,c,d);branch(mid,b,c,d);
  }else{
    int mid=(c+d)/2;branch(a,b,c,mid);branch(a,b,mid,d);
  }
}
int main(int argc,char** argv){
  cin>>tag>>st>>wd>>dt;
  reversedPair=argc==2;
  if(reversedPair){
    K=10000; dM=10000; dR=50;
    T.read();S.read();
  }else{S.read();T.read();}
  assert(cin && S.mn==S.a);
  assert(reversedPair || T.mx==T.b);
  for(int h=S.a;h<=S.b;h++){
    slo[h]=I(st*733+(h-1)*wd)*Q;
    shi[h]=I(st*733+h*wd)*Q;
  }
  for(int i=1;i<=n;i++){
    int x=931*i/12000;col[i]=x;
    if(!L[x])L[x]=i;
    U[x]=i;
  }
  if(reversedPair){
    vector<int> peaks,forced;
    for(int x=0;x<B;x++){
      for(int j=L[x];j<=U[x];j++)peaks.push_back(T.high[x]);
      for(int j=0;j<T.m[x];j++)forced.push_back(T.h[x][j]);
      // 前 K 项都是共用项，所以完整落在其中的 S 列必须有人配对。
      if(U[x]<=K)
        for(int j=0;j<S.m[x];j++)mreq=max(mreq,S.h[x][j]);
    }
    sort(peaks.begin(),peaks.end());
    sort(forced.begin(),forced.end());
    ct=peaks[n-K];
    small=forced.size()>n-K?forced[n-K]:T.b;
    // 同余类中第 2001 个墨格所需的最高中心，由调用者按原图计算。
    small=min(small,atoi(argv[1]));
    assert(small>=T.a && small<=T.b && mreq>=S.a);
    branch(-733*Q,733*Q,0,Q);
    fprintf(stderr,"%s reverse: %lld boxes, %lld states\n",tag.c_str(),attempts,states);
    return 0;
  }
  assert(S.m[0]>0);
  I minT=I(T.mx-1)*14000-I(dt)*733;
  assert(minT>0);
  vector<int> peaks;
  for(int x=0;x<B;x++)for(int j=L[x];j<=U[x];j++)peaks.push_back(T.high[x]);
  sort(peaks.begin(),peaks.end());
  // 6001 个位置各自的最高候选不高于 ct。若共用至少一半，至少一项进入 S。
  ct=peaks[6000];
  long long dmax=I(ct)*14000-I(dt)*733;
  assert(dmax>0 && dmax<minT);
  int maxr=1+int((I(st+wd)*733*Q-slo[S.mn])/(minT-dmax));
  int minmu=int((slo[S.mn]-dmax*maxr)/FACT)-1;
  fprintf(stderr,"%s: T middle %d, peak %d, low intercept %d, high slope %d\n",
          tag.c_str(),ct,T.mx,minmu,maxr);
  branch(minmu,(st+wd)*1000,0,maxr);
  fprintf(stderr,"%lld boxes, %lld states\n",attempts,states);
}
