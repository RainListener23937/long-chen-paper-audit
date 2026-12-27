// 独立算法。穷尽所有六档前缀。按中心化时间序号的正交投影直接算误差。
#include <algorithm>
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <cassert>
#include <array>
#include <cmath>
#include <bitset>
using namespace std;
using i64=long long;
using row=array<int,8>;
struct curve {int a,b,t,i,j,r,s,len,w;bool pair;};
int total[8]; row lo,hi,orig[3],x[3];
vector<curve> cand;
i64 stats[32]={},npre=0,passed=0;
int weights[9][12];
struct Fit{
    int c,g,ss,d,q; i64 e;
    Fit(int m,int v[]){
        c=0;g=0;ss=0;d=m*(m*m-1)/3;q=d*m;
        for(int k=0;k<m;k++){ c+=v[k];g+=weights[m][k]*v[k];ss+=v[k]*v[k]; }
        e=i64(q)*ss-i64(d)*c*c-i64(m)*g*g;
        assert(e>=0);
    }
    bool check(int k,int m,int z,int w)const{
        i64 u=(i64)z*q-c*d-weights[m][k]*g*m;
        return 3*abs(u)<=2*q*w;
    }
};
void do_one(){
    ++npre;
    int bits[16][16]={};bool useful=false;bool any=false;
    int v[8];
    for(auto &c:cand){
        int m=c.len,z=m-2;
        for(int k=0;k<z;k++)v[k]=x[c.a][k+c.i]*c.r+x[c.b][k+c.j]*c.s;
        Fit pre(z,v);
        bool small=pre.e*24<=i64(z*pre.q*c.w*c.w);
        any=any||small;
        if(!small && pre.e*5670>i64(m*pre.q*c.w*c.w)*326)continue;
        useful=true;
        for(int u=lo[6];u<=hi[6];u++){
            x[0][6]=u;x[1][6]=total[6]-u;
            v[z]=x[c.a][z+c.i]*c.r+x[c.b][z+c.j]*c.s;
            bool ok=small && pre.check(z,z,v[z],c.w);
            Fit next(z+1,v);
            if(!ok && next.e*5670>i64(m*next.q*c.w*c.w)*326)continue;
            for(int a=lo[7];a<=hi[7];a++){
                x[0][7]=a;x[1][7]=total[7]-a;
                v[z+1]=x[c.a][z+1+c.i]*c.r+x[c.b][z+1+c.j]*c.s;
                bool split=ok && pre.check(z+1,z,v[z+1],c.w);
                Fit all(m,v);
                bool full=all.e*5670<=i64(m*all.q*c.w*c.w)*326;
                bits[u-lo[6]][a-lo[7]]|=(int)full+2*split+4*(split&&m==6)+8*(split&&c.pair)+16*(full&&c.pair);
            }
        }
    }
    if(!useful){ stats[0]+=(hi[6]-lo[6]+1)*(hi[7]-lo[7]+1);return;}
    passed+=any;
    for(int i=0;i<=hi[6]-lo[6];i++)
        for(int j=0;j<=hi[7]-lo[7];j++){
            int b=bits[i][j]; stats[b]++;
            if(b)printf("%d,%d,%d,%d,%d,%d,%d,%d,%d\n",x[0][0],x[0][1],x[0][2],x[0][3],x[0][4],x[0][5],lo[6]+i,lo[7]+j,b);
        }
}
void enter(int k){
    if(k==6){do_one();return;}
    for(int i=lo[k];i<=hi[k];i++){
        x[0][k]=i;x[1][k]=total[k]-i;
        enter(k+1);
    }
}
int main(){
    for(auto &p:orig)for(auto &i:p)if(scanf("%d",&i)!=1)abort();
    x[2]=orig[2];
    for(int m=0;m<=8;m++)for(int k=0;k<10;k++)weights[m][k]=2*k-m+1;
    for(int i=0;i<8;i++){
        total[i]=orig[0][i]+orig[1][i];
        lo[i]=1000;hi[i]=-1;
        for(int u=0;u<=total[i];u++){
            int v=total[i]-u;
            if(max(u,v)<orig[2][i]&&abs(u-v)<=15){lo[i]=min(lo[i],u);hi[i]=max(hi[i],u);}
        }
        assert(hi[i]-lo[i]<=15&&hi[i]>=lo[i]);
    }
    for(int a=0;a<3;a++)for(int b=a+1;b<3;b++)for(int t=-2;t<=2;t++)
        for(int r=1;r<=4;r++)for(int s=-4;s<=4;s++)if(s && (r==1 || abs(s)==1))
            cand.push_back({a,b,t,max(0,t),max(0,-t),r,s,8-abs(t),r+abs(s),a==0&&b==1&&t==2&&r==1&&s==2});
    printf("F7,F30,F50,F70,F110,F130,F160,F190,bits\n");
    enter(0);
    fprintf(stderr,"prefix %lld passed %lld\n",npre,passed);
    for(int i=0;i<32;i++)if(stats[i])fprintf(stderr,"%d %lld\n",i,stats[i]);
}
