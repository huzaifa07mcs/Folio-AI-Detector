// Build with g++ -O3 -std=c++17 -static ml/training/unified.cpp -o work/unified/fit.exe
// Run from work/unified. The runtime uses a portable float array, never this executable.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
constexpr unsigned N=64, D=1u<<22, B=32, target=10000000;
struct Row{uint32_t w[N],doc; unsigned char y,src; uint16_t pad=0;};
static_assert(sizeof(Row)==264);
struct Set {
    vector<uint64_t> a;
    Set(int bits):a(1ull<<bits){}
    bool insert(uint64_t k){
        k|=1;
        size_t pos=(k*11400714819323198485ull)>>(64-__builtin_ctzll(a.size()));
        for(size_t n=0;n<a.size();++n,pos=(pos+1)&(a.size()-1)){
            if(a[pos]==k)return false;
            if(!a[pos]){a[pos]=k;return true;}
        }
        throw runtime_error("deduplication table full");
    }
};
uint32_t mix(uint32_t x){
    x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;x^=x>>16;return x;
}
struct Features {
    uint32_t keys[2*N];
    float value(const Row& r,const vector<float>& weights){
        float z=0;
        uint32_t prev=0;
        for(unsigned i=0;i<N;i++){
            uint32_t x=r.w[i];
            keys[2*i]=mix(x)&(D-1);
            keys[2*i+1]=mix(x^(prev*16777619u)^0xabcdef01u)&(D-1);
            z+=weights[keys[2*i]]+weights[keys[2*i+1]];
            prev=x;
        }
        return z;
    }
};
vector<string> files={"exclude","v2_holdout_labeled","v2_holdout_unseen_model_labeled","paired_test","permissive_train","share-alike_train","academic","v2_train_labeled","pairs","pile2","pile3","pile4","pile5","pile6","mage","pile0","pile1","paired_train"};
void prepare(){
    Set docs(23),seen(25);
    mt19937 rng(714);
    ofstream batches[B],cal("cal.bin",ios::binary),counts("counts.csv");
    for(unsigned i=0;i<B;i++)batches[i].open("part"+to_string(i)+".bin",ios::binary);
    counts<<"source,eligible_documents,human_passages,ai_passages,duplicates\n";
    uint32_t id=0;
    for(size_t s=0;s<files.size();s++){
        ifstream f(files[s]+".raw",ios::binary);
        if(!f)throw runtime_error("missing "+files[s]);
        unsigned n=0,used=0,c[2]={},dups=0;
        vector<int32_t> off;
        vector<unsigned char> labels,buf;
        while(f.read((char*)&n,4)){
            if(!n||n>1000000)throw runtime_error("invalid batch");
            off.resize(n+1);labels.resize(n);
            f.read((char*)labels.data(),n);f.read((char*)off.data(),4*(n+1));
            buf.resize(off.back()-off[0]);f.read((char*)buf.data(),buf.size());
            if(!f)throw runtime_error("incomplete batch");
            for(unsigned i=0;i<n;i++){
                Row r{}; r.y=labels[i];r.src=s;r.doc=id++;
                bool valid=false,hold=false;
                unsigned k=0,blocks=0,alpha=0;
                uint64_t key=14695981039346656037ull;
                for(int p=off[i]-off[0],end=off[i+1]-off[0];p<end && blocks<32;){
                    if(buf[p]<=32){p++;continue;}
                    uint32_t token=2166136261u;
                    bool digit=false;
                    while(p<end&&buf[p]>32){
                        unsigned char ch=buf[p++];
                        if(ch>='A'&&ch<='Z')ch+=32;
                        if(ch>='a'&&ch<='z')alpha++;
                        key=(key^ch)*1099511628211ull;
                        if(ch>='0'&&ch<='9'){
                            if(digit)continue;
                            ch='0';digit=true;
                        }else digit=false;
                        token=(token^ch)*16777619u;
                    }
                    key=(key^32)*1099511628211ull;
                    r.w[k++]=token;
                    if(!blocks&&k==24){
                        if(!docs.insert(key))break;
                        hold=(key%97==0);
                    }
                    if(k<N)continue;
                    if(!seen.insert(key))dups++;
                    else if(alpha>=120&&s>=4){
                        if(hold){if(!blocks)cal.write((char*)&r,sizeof r);}
                        else{
                            auto &o=batches[rng()%B];o.write((char*)&r,sizeof r);
                            if(!o)throw runtime_error("storage full");
                            c[r.y]++;valid=true;
                        }
                    }
                    ++blocks;k=alpha=0;key=14695981039346656037ull;
                }
                used+=valid;
            }
        }
        counts<<files[s]<<','<<used<<','<<c[0]<<','<<c[1]<<','<<dups<<endl;
        cout<<files[s]<<" documents "<<used<<" candidates "<<c[0]<<" / "<<c[1]<<endl;
    }
}
void train(){
    vector<float> w(D),acc(D,0.1f);
    mt19937 rng(1714);
    unsigned used=0,counts[32][2]={};
    uint64_t total[2]={}, cumulative[B][2]={};
    for(unsigned i=0;i<B;i++){
        ifstream in("part"+to_string(i)+".bin",ios::binary|ios::ate);
        size_t size=in.tellg();in.seekg(0);
        vector<Row> rows(size/sizeof(Row));in.read((char*)rows.data(),size);
        for(auto &r:rows)total[r.y]++;
        for(int j=0;j<2;j++)cumulative[i][j]=total[j];
    }
    cout<<"Total available "<<total[0]<<" / "<<total[1]<<endl;
    if(total[0]+total[1]<target)throw runtime_error("insufficient nonoverlapping excerpts");
    unsigned limit[2];
    limit[0]=min(total[0],max(uint64_t(target/2),uint64_t(target)-min(total[1],uint64_t(target))));
    limit[1]=target-limit[0];
    unsigned classes[2]={},docCounts[32]={};
    vector<bool> docs(1u<<23,false);
    for(unsigned i=0;i<B&&used<target;i++){
        ifstream in("part"+to_string(i)+".bin",ios::binary|ios::ate);
        size_t size=in.tellg();in.seekg(0);
        vector<Row> rows(size/sizeof(Row));in.read((char*)rows.data(),size);
        shuffle(rows.begin(),rows.end(),rng);
        unsigned upto[2]={unsigned(limit[0]*cumulative[i][0]/total[0]),unsigned(limit[1]*cumulative[i][1]/total[1])};
        for(auto &r:rows){
            if(classes[r.y]>=upto[r.y])continue;
            Features f;
            float z=f.value(r,w);
            float err=(r.y-1.f/(1.f+expf(-z)))*float(target)/(2.f*limit[r.y]);
            for(auto j:f.keys){
                acc[j]+=err*err;
                w[j]+=.069f*err/sqrtf(acc[j]);
            }
            classes[r.y]++;counts[r.src][r.y]++;used++;
            if(!docs.at(r.doc)){docs[r.doc]=true;docCounts[r.src]++;}
        }
        if(i%4==3)cout<<used<<" fitted"<<endl;
    }
    if(used!=target)throw runtime_error("quota shortfall");
    ofstream out("weights.f32",ios::binary);out.write((char*)w.data(),D*4);
    ofstream summary("fitted.csv");summary<<"source,human,ai,documents\n";
    for(size_t s=4;s<files.size();s++)summary<<files[s]<<','<<counts[s][0]<<','<<counts[s][1]<<','<<docCounts[s]<<endl;
    ifstream cal("cal.bin",ios::binary);ofstream pred("cal.csv");Row r;
    while(cal.read((char*)&r,sizeof r)){Features f;pred<<int(r.y)<<','<<f.value(r,w)<<'\n';}
}
int main(int argc,char**argv){
    try{if(argc==1)prepare();train();}catch(exception& e){cerr<<e.what()<<endl;return 1;}
}
