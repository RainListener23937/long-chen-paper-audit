// All contiguous windows of k terms after arbitrary, common two-sided clipping.
// Necessary center hull inequalities for a real shift/scale of either sign.
// Same source rank ties expanded in time order. This can add false positives
// but never excludes a genuine clipped candidate.
#include <vector>
#include <algorithm>
#include <numeric>
#include <cassert>
#include <cmath>
using namespace std;
constexpr int K=72;
struct Node{int pred,succ;};
struct Solver{
    int n,sz,k,cap;
    const double *X,*lo,*hi;
    vector<int> rank,order;
    vector<Node> tree;
    int nb_[2*K+1],*nb=nb_+K;
    int qmin[K],qmax[K],top[K];
    int first_[2*K+1], *first=first_+K;
    long *num;
    int *ids;
    double worldL,worldH;
    inline bool slope(int i, int j, double &m, double &M) const {
        double d = X[top[i]]-X[top[j]];
        double l=lo[i]-hi[j],h=hi[i]-lo[j];
        if(d==0)return l<=0 && h>=0;
        double x=l/d,y=h/d;
        m=max(m,min(x,y)); M=min(M,max(x,y));
        return m<=M;
    }
    inline void tryfit(int a, int sign, double zmin, double zmax){
        // a is number of selected ranks below s. b is number above.
        int b=k-1-a;
        if(nb[-a]<0 || nb[b]>=n)return;
        ++num[1];
        if(X[order[nb[-a]]]<zmin || X[order[nb[b]]]>zmax)return;
        ++num[2];
        // Earliest non-s source inside these ranks. Check its rank before sorting.
        int second=min(first[-a],first[b]);
        int lower=sign>0?qmin[1]:k-1-qmax[1];
        int upper=sign>0?qmax[1]:k-1-qmin[1];
        if(rank[second]<nb[lower-a]||rank[second]>nb[upper-a])return;
        for(int i=-a;i<=b;i++) top[i+a]=order[nb[i]];
        sort(top,top+k);
        for(int i=2;i<k-1;i++){
            int low=sign>0?qmin[i]:k-1-qmax[i], high=sign>0?qmax[i]:k-1-qmin[i];
            int r=rank[top[i]];
            if(r<nb[low-a]||r>nb[high-a])return;
        }
        ++num[3];
        double m=-INFINITY,M=INFINITY;
        if(!slope(0,k-1,m,M))return;
        for(int i=1;i<k-1;i++){
            if(!slope(i,k-1,m,M))return;
            for(int j=0;j<i;j++)if(!slope(i,j,m,M))return;
        }
        if(num[4]<cap)copy(top,top+k,ids+k*num[4]);
        ++num[4];
    }
    double lowrel,highrel;
    inline void insert(int e){
        int r=rank[e],d;
        if(r>nb[0]){
            d=k-1;
            while(d>1 && nb[d-1]>r){nb[d]=nb[d-1];first[d]=first[d-1];--d;}
            first[d]=min(first[d-1],e);
        }else{
            d=1-k;
            while(d< -1 && nb[d+1]<r){nb[d]=nb[d+1];first[d]=first[d+1];++d;}
            first[d]=min(first[d+1],e);
        }
        nb[d]=r;
        ++num[0];
        // y0>yE. For increasing data values the fitted slope must be negative.
        const int lower = d>0?max(k-1-qmax[0],k-1-qmax[k-1]-d):max(qmin[0],qmin[k-1]-d);
        const int upper = d>0?min(k-1-qmin[0],k-1-qmin[k-1]-d):min(qmax[0],qmax[k-1]-d);
        if(lower>upper)return;
        const double x=X[order[nb[0]]],dx=X[e]-x;
        if(dx==0)return;
        // All k retained values must be compatible with some admissible map
        // of both endpoints and the global y bounds. Extra outward slack.
        const double y=x+dx*lowrel,w=x+dx*highrel;
        const double err=1e-10*(1+abs(x)+abs(y)+abs(w));
        for(int a=lower;a<=upper;++a)tryfit(a,d>0?-1:1,min(y,w)-err,max(y,w)+err);
    }
    inline void visit(int node){
        if(tree[node].pred<=nb[1-k]&&tree[node].succ>=nb[k-1])return;
        if(node>=sz){insert(node-sz);return;}
        visit(node+node);visit(node+node+1);
    }
    void run(){
        assert(k>=3 && k<=K && lo[0]>hi[k-1]);
        worldL=*min_element(lo,lo+k);worldH=*max_element(hi,hi+k);
        lowrel=(lo[0]-worldH)/(lo[0]-hi[k-1]);
        highrel=(lo[0]-worldL)/(lo[0]-hi[k-1]);
        for(int i=0;i<k;i++){
            qmin[i]=0;qmax[i]=k-1;
            for(int j=0;j<k;j++){
                qmin[i]+=hi[j]<lo[i];
                qmax[i]-=lo[j]>hi[i];
            }
        }
        rank.resize(n);order.resize(n);iota(order.begin(),order.end(),0);
        sort(order.begin(),order.end(),[this](int a,int b){return X[a]!=X[b]?X[a]<X[b]:a<b;});
        for(int j=0;j<n;j++)rank[order[j]]=j;
        sz=1;while(sz<n)sz*=2;
        tree.assign(2*sz,Node{-1,n});
        for(int j=0;j<n;j++)tree[j+sz].succ=rank[j];
        for(int q=sz-1;q>0;q--)tree[q].succ=min(tree[q+q].succ,tree[q+q+1].succ);
        for(int r=0;r<n;r++){
            auto s=order[r];
            fill(nb+1-k,nb,-1);
            fill(nb+1,nb+k,n);
            fill(first+1-k,first+k,n);
            nb[0]=r;
            int j=sz+s;
            while(j>1){
                if(j%2==0)visit(j+1);
                j/=2;
            }
            j=sz+s;tree[j]={r,n};
            for(j/=2;j>0;j/=2){
                tree[j].pred=r;
                tree[j].succ=min(tree[j+j].succ,tree[j+j+1].succ);
            }
        }
    }
};
extern "C" void sweep(const double* values,int n,const double* lows,const double* highs,int k,
                      long* nums,int* ids,int cap){
    Solver b;b.n=n;b.X=values;b.num=nums;b.ids=ids;b.cap=cap;b.lo=lows;b.hi=highs;b.k=k;
    b.run();
}
