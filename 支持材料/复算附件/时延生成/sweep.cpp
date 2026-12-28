// 图 6 中段的 25 个必有中心。枚举尺度、位置及截点，未读表 1 或其他图。
// 标准输入依次为 80 万个 double，20 组轴下沿、跨度、25 对横格号和高度。
// 轴以十万分之一毫秒计，输入的整数字段均为本机字节序 int32。
// 标准输出给出通道、跳过块数、1000μ、100σ、100c。五位有效数字交由 Python 精验。
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

constexpr int S=800000, N=12000, L=265, W=312, K=65, Q=25;
struct Cell { int x; double lo,hi; };
struct Trial { int j,D; };
using Witness=std::array<Cell,Q>;
static std::array<Witness,20> obs;
static std::array<double,S> z;
static std::array<int,S> order,previous,next_id;
static int jump[W];

void input() {
    std::cin.read(reinterpret_cast<char*>(z.data()),S*sizeof(double));
    for (auto &cells:obs) {
        int32_t base,span;
        std::cin.read(reinterpret_cast<char*>(&base),4);
        std::cin.read(reinterpret_cast<char*>(&span),4);
        for (auto &e:cells) {
            int32_t x,h;
            std::cin.read(reinterpret_cast<char*>(&x),4);
            std::cin.read(reinterpret_cast<char*>(&h),4);
            assert(x>=L && x<L+W-1);
            // 将毫秒乘 1000，每格范围两侧各放宽 0.501，覆盖五位有效数字的舍入。
            e={x-L,(base+(h-1)*double(span)/733)/100-.501,(base+h*double(span)/733)/100+.501};
            assert(e.lo>100 && e.hi<15000);
        }
        std::sort(cells.begin(),cells.end(),[](Cell a,Cell b){return a.hi>b.hi;});
    }
    assert(std::cin && *std::min_element(z.begin(),z.end())>-5 && *std::max_element(z.begin(),z.end())<5);
    // 所有门限远离舍入临界，不用针对每个位置参数另算一遍。
    for (int j=1;j<=100;j++) for (double r:z) {
        double a=r*(10*j);
        assert(std::abs(a-std::round(a))>1.e-9);
    }
    std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[](int a,int b){return z[a]<z[b];});
}

// 每次删项仍按时间次序维护双向链表。若在某列首项之前或正中删除，
// 该列首项须移至链表中的下一项。越靠右的列具有越大的原下标。
void remove_item(int r) {
    for (int x=W-1;x>=0 && jump[x]>=r;x--) jump[x]=next_id[jump[x]];
    int a=previous[r], b=next_id[r];
    if (a!=-1) next_id[a]=b;
    if (b!=S) previous[b]=a;
}

bool all_hit(const Witness &cells,int m,int scale) {
    for (int i=1;i<Q;i++) {
        const Cell &e=cells[i];
        double lo=e.lo-m,hi=e.hi-m;
        int n=jump[e.x], stop=jump[e.x+1];
        while(n!=stop) {
            double a=z[n]*scale;
            if (a>=lo && a<=hi) break;
            n=next_id[n];
        }
        if (n==stop) return false;
    }
    return true;
}

int main() {
    input();
    std::vector<Trial> trials;
    // j=100σ，D=1000(μ-c)。D<=-50j 全删，D>=50j 全留。
    // 全留只需取连续十个值，覆盖 1000μ 模 10 的全部余数。
    for (int j=1;j<=100;j++) for (int D=1-50*j;D<=50*j+9;D++) trials.push_back({j,D});
    std::sort(trials.begin(),trials.end(),[](Trial a,Trial b){return a.D*b.j>b.D*a.j;});
    std::array<int,5000> tried{};
    int stamp=0;
    for (int k=0;k<K;k++) {
        int first=N*k, count=S-first, d=0;
        for (int n=first;n<S;n++) {previous[n]=n-1;next_id[n]=n+1;}
        previous[first]=-1;
        for (int x=0;x<W;x++) jump[x]=first+((L+x)*N+930)/931-1;
        for (auto v:trials) {
            int scale=10*v.j;
            // 以截断门限 -D/(10j) 由低到高扫描，删掉未舍入时延低于 c 的项。
            while (d<S && scale*z[order[d]] < -v.D) {
                int r=order[d++];
                if (r<first) continue;
                if (--count<N) break;
                remove_item(r);
            }
            if (count<N) break;
            // 每经过一个 0.1 的标准化门限，都用独立逐项扫描核对全部列首。
            if (v.j==1) {
                int n=first, accepted=0;
                for (int x=0;x<W;x++) {
                    int target=((L+x)*N+930)/931-1;
                    while (accepted<target) accepted+=(scale*z[n++]>=-v.D);
                    while (scale*z[n]<-v.D) n++;
                    assert(n==jump[x]);
                }
            }
            for (int i=0;i<20;i++) {
                stamp++;
                const auto &cells=obs[i];
                Cell e=cells[0];
                for (int n=jump[e.x];n!=jump[e.x+1];n=next_id[n]) {
                    // m=1000μ，q=100c，m=10q+D。最高格每一原项限定可行整数 q。
                    double y=scale*z[n]+v.D;
                    int low=int(std::ceil((e.lo-y)*.1));
                    for (int q=low;10*q+y<=e.hi;q++) {
                        if (10*q>cells.back().hi) break;
                        assert(q>=-2000 && q<3000);
                        if (tried[q+2000]==stamp) continue;
                        tried[q+2000]=stamp;
                        int m=10*q+v.D;
                        if (all_hit(cells,m,scale)) std::cout<<i<<' '<<k<<' '<<m<<' '<<v.j<<' '<<q<<'\n';
                    }
                }
            }
        }
    }
}
