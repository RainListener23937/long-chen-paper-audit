// Additional analysis on the same simulated charts. See 协议.md.
#define main previous_main
#include "queue.cpp"
#undef main
struct Seven {
    double z[21],k[21],width;
    bool incQ,allup;
    int out[2]={};
    Seven(const double *f,const double *l,const double *q,int eps):width(2*eps),incQ(rising(q+3)){
        allup=incQ && rising(f) && rising(l) && rising(q);
        double p[8];
        copy(f+3,f+7,p);copy(l+3,l+7,p+4);
        sort(p,p+8);
        z[0]=0;k[0]=0;
        z[1]=p[7]-p[0];
        for(int i=1;i<=6;i++)z[i+1]=p[i]-p[0];
        for(int i=0;i<4;i++)z[i+8]=q[i+3]-p[0];
        for(int i=0;i<3;i++){
            z[12+i]=f[i]-p[0];z[15+i]=l[i]-p[0];z[18+i]=q[i]-p[0];
        }
    }
    void record(int flags,double h) {
        out[0]|=flags;
        if(h+tol>=99)out[1]|=flags;
    }
    bool done(int target,double hi)const{
        return ((out[0]&target)==target && (hi+tol<99 || (out[1]&target)==target));
    }
    void extend(int i,double lo,double hi,int q,bool ap){
        if(i==8 && !q){
            record(1,hi);
            if(incQ)for(int c=1;c<=4;c++){
                if(done(allup?31:7,hi))break;
                extend(i,lo,hi,c,false);
            }
            return;
        }
        if(i==12){
            ap=abs(k[11]-3*k[10]+3*k[9]-k[8])<tol;
            record(ap?6:2,hi);
            if(!allup)return;
        }
        if(i==21){
            record(ap?24:8,hi);
            return;
        }
        int target=i<12?(allup?31:(incQ?7:1)):(ap?24:8);
        double scale=q?q:1;
        const double x=z[i],pa=x-width,pb=x+width;
        int first=lowint(pa*scale/(pa<0?lo:hi)),last=highint(pb*scale/(pb<0?hi:lo));
        if(!q){
            first=max(first,i>2?int(k[i-1]):0);
            last=min(last,int(k[1]));
        }else if(i!=8 && i!=12 && i!=15 && i!=18){
            first=max(first,int(lround(k[i-1]*q)));
        }
        for(int r=first;r<=last;r++){
            if(done(target,hi))break;
            k[i]=r/scale;
            double l=lo,h=hi;
            for(int j=0;j<i;j++){
                double dy=x-z[j],dk=k[i]-k[j];
                if(abs(dk)<tol){
                    if(abs(dy)>width+tol){l=h+1;break;}
                }else{
                    if(dk<0){dk=-dk;dy=-dy;}
                    l=max(l,(dy-width)/dk);
                    h=min(h,(dy+width)/dk);
                }
                if(l>h+tol)break;
            }
            if(l<=h+tol)extend(i+1,l,h,q,ap);
        }
    }
    void find(){
        if(z[1]+tol<1200)return;
        for(int j=1;j<=highint((z[1]+width)/60);j++){
            k[1]=j;
            double l=max(60.,(z[1]-width)/j),h=(z[1]+width)/j;
            if(l<=h+tol)extend(2,l,h,0,false);
            if(done(allup?31:(incQ?7:1),h))break;
        }
    }
};
struct Summary7 {
    long rows=0,total[2][2][2][10]={};
    void add(const Chart &chart){
        ++rows;
        int tags[2][2][2]={};
        for(int u=0;u<2;u++)for(int v=u+1;v<3;v++){
            const double *f=chart[u].data(),*l=chart[v].data(),*q=chart[3-u-v].data();
            if(!rising(f+3)||!rising(l+3))continue;
            Four g;
            bool pos=f[3]>l[3];
            for(int j=0;j<4;j++)g[j]=pos?f[3+j]-l[3+j]:l[3+j]-f[3+j];
            for(int k=0;k<2;k++){
                int eps=k?12:7;
                bool match=(gaps(g,k?12:6)&4);
                Seven test(f,l,q,eps); test.find();
                if(rows<=250){
                    int r=Lattice(f+3,l+3,q+3,eps).run();
                    assert((test.out[0]&7)==r);
                }
                for(int h=0;h<2;h++){
                    int value=test.out[h];
                    if(u==0&&v==1)tags[0][h][k]=value|(pos&&match?value<<5:0);
                    tags[1][h][k]|=value|(match?value<<5:0);
                }
            }
        }
        for(int i=0;i<2;i++)for(int h=0;h<2;h++)for(int k=0;k<2;k++)
            for(int t=0;t<10;t++)total[i][h][k][t]+=!!(tags[i][h][k]&(1<<t));
    }
    void save(int type,int coarse){
        ofstream f("seven"+to_string(type)+(coarse?"_25":"")+".csv");
        f<<"case,round,scope,N,hmin,Egrid,pair,triple,AP,seven,sevenAP,gapPair,gapTriple,gapAP,gapSeven,gapSevenAP\n";
        for(int i=0;i<2;i++)for(int h=0;h<2;h++)for(int k=0;k<2;k++){
            f<<type<<","<<coarse<<","<<(i?"pairs":"direct")<<","<<rows<<","<<(h?99:60)<<","<<(k?12:7);
            for(int t=0;t<10;t++)f<<","<<total[i][h][k][t];
            f<<"\n";
        }
    }
};
int main(int argc,char **argv){
    assert(argc==3);
    int type=atoi(argv[1]),runs=atoi(argv[2]);
    Stream rng(type);
    Summary7 report,rounded;
    bool coarse=type==1||type==6;
    for(int i=0;i<runs;i++){
        auto chart=generate(rng,type);
        report.add(chart);
        if(coarse){
            for(auto &line:chart)for(double &x:line)x=round(x/25.)*25.;
            rounded.add(chart);
        }
    }
    report.save(type,0);
    if(coarse)rounded.save(type,25);
    cout<<type<<" "<<runs<<endl;
}
