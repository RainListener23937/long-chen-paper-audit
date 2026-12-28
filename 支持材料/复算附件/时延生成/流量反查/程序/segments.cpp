// 输入和单元检查见 segments.py。枚举固定数列经任意对称区间筛选后的所有连续窗。
// 蓝线逐期顺取，红线每 12 期可任选排列。输出包含全部可行解的外包，再单独给出实解。
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <unordered_set>
using namespace std;
using Bits = uint64_t;
constexpr int N=800000, L=48, ALL=(1<<12)-1;
constexpr double INF=numeric_limits<double>::infinity(), eps=1e-7;
double z[N], gap[N], blue[72][2];
int prev_i[N], next_i[N], rank_i[N];
uint8_t pale[64][921], ink[64][921];     // 红线第 93 至 156 行
int core=100, darkness=50;
double X(int t) { return 81+91.*t/32; }

// 逐次删除绝对值最大的元素 j。删除前取所有含 j 的完整窗口。
// gap[i] 是 i 到其现存后继之间已删除元素的最小绝对值。若无则为无穷。
// 较晚删除的绝对值只会更小。并列值由源位置定序，只留 (lower,upper] 非空者。
template<int length, class Test>
long long windows(Test test) {
    for (int i=0;i<N;i++) { prev_i[i]=i-1; next_i[i]=i+1; gap[i]=INF; }
    long long count=0;
    for (int k=0;k<=N-length;k++) {
        int j=rank_i[k], m=length, n=m, ids[2*length];
        ids[m]=j;
        while (m>1 && prev_i[ids[m]]>=0) { ids[m-1]=prev_i[ids[m]]; --m; }
        while (n<2*length-1 && next_i[ids[n]]<N) { ids[n+1]=next_i[ids[n]]; ++n; }
        for (int i=m;i+length-1<=n;i++) {
            double lower=abs(z[j]),upper=INF;
            for (int r=i;r<i+length-1;r++) upper=min(upper,gap[ids[r]]);
            if (lower>=upper) continue;
            for (int sign : {1,-1}) { test(ids+i,sign,lower,upper); ++count; }
        }
        if (prev_i[j]>=0) {
            next_i[prev_i[j]]=next_i[j];
            gap[prev_i[j]]=abs(z[j]);
        }
        if (next_i[j]<N) prev_i[next_i[j]]=prev_i[j];
    }
    return count;
}

// 行号 y=A-s*v，v=sign*z，s>=0。给定 s 时，各条带在 A 轴上必须两两相交。
// 加入条带 l<=y<=h 时，与已有条带逐对夹住 s。所有边界向外放宽。
struct Slabs {
    int n=0;
    double v[L], lower[L], upper[L], smin=0, smax=INF;
    bool add(double x,double l,double h) {
        l-=eps; h+=eps;
        for (int i=0;i<n;i++) {
            double d=x-v[i];
            if (d==0) { if (l>upper[i] || h<lower[i]) return false; continue; }
            double p=(lower[i]-h)/d,q=(upper[i]-l)/d;
            smin=max(smin,min(p,q)); smax=min(smax,max(p,q));
            if (smin>smax) return false;
        }
        v[n]=x; lower[n]=l; upper[n]=h; ++n;
        return true;
    }
    pair<double,double> bounds(double x) const {
        double lo=-INF,hi=INF;
        assert(isfinite(smax));
        for (int i=0;i<n;i++) {
            double p=(v[i]-x)*smin,q=(v[i]-x)*smax;
            lo=max(lo,lower[i]+min(p,q)); hi=min(hi,upper[i]+max(p,q));
        }
        return {lo-eps,hi+eps};
    }
};
void emit(int *ids,int length,int sign,double lower,double upper) {
    cout << ' ' << sign << ' ' << lower << ' ' << upper;
    for (int i=0;i<length;i++) cout << ' ' << ids[i]+1;
    cout << '\n';
}
int blueHits[3][2];
void ordered(int *ids,int sign,double lower,double upper) {
    for (int g=0;g<3;g++) for (int rev=0;rev<2;rev++) {
        Slabs c;
        int i=0;
        for (;i<24;i++) {
            const auto& range=blue[24*g+(rev ? 23-i : i)];
            if (!c.add(sign*z[ids[i]],range[0],range[1])) break;
        }
        if (i!=24) continue;
        ++blueHits[g][rev];
        cout << "blue " << g+1 << ' ' << rev;
        emit(ids,24,sign,lower,upper);
    }
}

namespace red {
constexpr int left=86,right=214;
Bits required[right+1];
int can[4][64][64], checkTo[L], from[L];
double low[4][12],high[4][12];
void init() {
    for (int c=left;c<=right;c++) for (int r=0;r<64;r++)
        if (ink[r][c]>=darkness) required[c]|=Bits(1)<<r;
    for (int g=0;g<4;g++) {
        // 每一小时的内部列，前后小时的标记和跨界连线都够不到。
        int top=999,bottom=-1;
        for (int c=floor(X(g*12)+5.5)+1;c<X(g*12+13)-5.5;c++) {
            assert(c>=left && c<=right);
            for (int r=0;r<64;r++) if (ink[r][c]>=darkness) {
                top=min(top,93+r); bottom=max(bottom,93+r);
            }
        }
        int row[64]={};
        for (int i=0;i<12;i++) {
            int t=g*12+i;
            double x=X(t+1);
            from[t]=ceil(x-5.5); checkTo[t]=ceil(min(X(t+2)-5.5,x-2))-1;
            low[g][i]=INF; high[g][i]=-INF;
            for (int c=ceil(x-1);c<=x+1;c++) for (int r=0;r<64;r++)
                if (pale[r][c]>=core) {
                    row[r]|=1<<i;
                    low[g][i]=min(low[g][i],92.+r);
                    high[g][i]=max(high[g][i],94.+r);
                }
            assert(low[g][i]<=high[g][i]);
        }
        // 各时点的下界、上界分别排序，夹住这一小时十二个行号的次序统计量。
        sort(low[g],low[g]+12); sort(high[g],high[g]+12);
        high[g][0]=min(high[g][0],top+5.5);
        low[g][11]=max(low[g][11],bottom-5.5);
        for (int a=0;a<64;a++) {
            int mask=0;
            for (int b=a;b<64;b++) { mask|=row[b]; can[g][a][b]=mask; }
        }
    }
    assert(checkTo[L-1]==right);
}

int mask[12], match[12],seen, choice[L];
bool augment(int i) {
    while (int free=mask[i]&~seen) {
        int j=__builtin_ctz(free);
        seen|=1<<j;
        if (match[j]<0 || augment(match[j])) { match[j]=i; return true; }
    }
    return false;
}
double weight[L],yl[L],yh[L];
// 用整窗最高、最低两点的行号作坐标，其他点均为这两行号的凸组合。
bool compatible(double a,double b,double c,double d) {
    for (int g=0;g<4;g++) {
        int cover=0;
        for (int i=0;i<12;i++) {
            int k=g*12+i;
            double u=weight[k];
            yl[k]=a*u+c*(1-u)-eps; yh[k]=b*u+d*(1-u)+eps;
            int l=max(0,int(ceil(yl[k]-94))),h=min(63,int(floor(yh[k]-92)));
            if (l>h || !(mask[i]=can[g][l][h])) return false;
            cover|=mask[i];
        }
        if (cover!=ALL) return false;
        fill(match,match+12,-1);
        for (int i=0;i<12;i++) { seen=0; if (!augment(i)) return false; }
        for (int j=0;j<12;j++) {
            int m=0;
            for (int i=0;i<12;i++) if ((mask[i]>>j)&1) m|=1<<i;
            choice[g*12+j]=m;
        }
    }
    return true;
}

// 每列 64 位，逐位对应所查的原图各行。前一条连线的范围完全在本中心左右 5.5 内。
Bits marks[L][12][12][12];
Bits rows(double a,double b) {
    int l=max(0,int(ceil(a-93-eps))),r=min(63,int(floor(b-93+eps)));
    if (l>r) return 0;
    return (~Bits(0)<<l)&(~Bits(0)>>(63-r));
}
void prepare() {
    for (int t=0;t<L;t++) {
        double x=X(t+1),p=X(t);
        for (int i=0;i<12;i++) if ((choice[t]>>i)&1) {
            int v=t/12*12+i;
            for (int j=0;j<12;j++) if (!t || ((choice[t-1]>>j)&1)) {
                int u=t ? (t-1)/12*12+j : 0;
                for (int k=from[t];k<=x+5.5;k++) {
                    Bits m=rows(yl[v]-5.5,yh[v]+5.5);
                    if (t && k>=p-2 && k<=x+2) {
                        // 取横向两像素内所有线段的纵向包络，再上下扩两像素。
                        double a=max(0.,(k-2-p)/(x-p)),b=min(1.,(k+2-p)/(x-p));
                        double l=min((1-a)*yl[u]+a*yl[v],(1-b)*yl[u]+b*yl[v]);
                        double h=max((1-a)*yh[u]+a*yh[v],(1-b)*yh[u]+b*yh[v]);
                        m|=rows(l-2,h+2);
                    }
                    marks[t][j][i][k-from[t]]=m;
                }
            }
        }
    }
}
unordered_set<Bits> failed;
int used[L];
bool place(int t,int free,uint32_t history) {
    if (t==L) return true;
    // 相邻中心间隔 91/32，四个间隔已超过 11。保留前五个选择足够重建尚会用到的笔画。
    Bits key=(Bits(t)<<40)|(Bits(free)<<24)|(history&0xfffff);
    if (failed.count(key)) return false;
    int options=choice[t]&free;
    while (options) {
        int v=__builtin_ctz(options),bit=1<<v;
        options^=bit; used[t]=v;
        bool ok=true;
        // 一旦后续中心与连线都够不到某一列，立刻检验该列的所有深色像素。
        for (int k=(t ? max(left,checkTo[t-1]+1) : left);k<=checkTo[t];k++) {
            Bits m=required[k];
            for (int j=t;j>=0 && X(j+1)+5.5>=k && m;j--)
                if (k>=from[j]) m&=~marks[j][j ? used[j-1] : 0][used[j]][k-from[j]];
            if (m) { ok=false; break; }
        }
        if (ok && place(t+1,free==bit ? ALL : (free^bit),history*16+v)) return true;
    }
    failed.insert(key);
    return false;
}

long long counts[4];
bool paired,passed;
double amin,amax,bmin,bmax;
double lowV,highV;
void search(double a,double b,double c,double d,double minSpan,double maxSpan) {
    if (c-b>maxSpan+eps || d-a<minSpan-eps || !compatible(a,b,c,d)) return;
    if (max(b-a,d-c)>.12) {
        if (b-a>=d-c) {
            double mid=(a+b)*.5;
            search(a,mid,c,d,minSpan,maxSpan); search(mid,b,c,d,minSpan,maxSpan);
        } else {
            double mid=(c+d)*.5;
            search(a,b,c,mid,minSpan,maxSpan); search(a,b,mid,d,minSpan,maxSpan);
        }
        return;
    }
    paired=true;
    prepare(); failed.clear();
    if (!place(0,ALL,0)) return;
    passed=true;
    for (double t:{a,b}) for (double u:{c,d}) {
        double slope=(u-t)/(1844*(highV-lowV)),intercept=1-(t-14.2)/1844-highV*slope;
        amin=min(amin,intercept); amax=max(amax,intercept);
        bmin=min(bmin,slope); bmax=max(bmax,slope);
    }
}
void test(int *ids,int sign,double lower,double upper) {
    Slabs s;
    double v[L];
    for (int g=0;g<4;g++) {
        for (int i=12*g;i<12*g+12;i++) v[i]=sign*z[ids[i]];
        auto p=minmax_element(v+g*12,v+g*12+12);
        if (!s.add(*p.second,low[g][0],high[g][0]) ||
            !s.add(*p.first,low[g][11],high[g][11])) return;
    }
    counts[0]++;
    for (int g=0;g<4;g++) {
        double vals[12];
        copy_n(v+12*g,12,vals);
        sort(vals,vals+12,greater<double>());
        for (int j=1;j<11;j++) if (!s.add(vals[j],low[g][j],high[g][j])) return;
    }
    counts[1]++;
    lowV=*min_element(v,v+L); highV=*max_element(v,v+L);
    assert(highV>lowV);
    auto top=s.bounds(highV),bottom=s.bounds(lowV);
    for (int i=0;i<L;i++) weight[i]=(v[i]-lowV)/(highV-lowV);
    paired=passed=false; amin=bmin=INF; amax=bmax=-INF;
    search(top.first,top.second,bottom.first,bottom.second,s.smin*(highV-lowV),s.smax*(highV-lowV));
    counts[2]+=paired;
    if (passed) {
        counts[3]++;
        cout << "red";
        emit(ids,L,sign,lower,upper);
        cout << "bounds " << amin << ' ' << amax << ' ' << bmin << ' ' << bmax << '\n';
    }
}
} // namespace red
int main() {
    cin.read(reinterpret_cast<char*>(z),sizeof z);
    cin.read(reinterpret_cast<char*>(blue),sizeof blue);
    cin.read(reinterpret_cast<char*>(pale),sizeof pale);
    cin.read(reinterpret_cast<char*>(ink),sizeof ink);
    assert(cin && sizeof(double)==8);
    cout << setprecision(17);
    iota(rank_i,rank_i+N,0);
    sort(rank_i,rank_i+N,[](int i,int j) {
        return abs(z[i])!=abs(z[j]) ? abs(z[i])>abs(z[j]) : i<j;
    });
    auto nb=windows<24>(ordered);
    cout << "blue_counts " << nb;
    for (auto& group:blueHits) for (int v:group) cout << ' ' << v;
    cout << endl;
    red::init();
    auto nr=windows<L>(red::test);
    cout << "red_counts " << nr;
    for (auto c:red::counts) cout << ' ' << c;
    cout << endl;
}
