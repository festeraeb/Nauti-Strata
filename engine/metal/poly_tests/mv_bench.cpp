// metal/poly_tests/mv_bench.cpp - one token's quantized products (poly_mul) on the shapes of a decode step: the experts
// of a token (8 of them, by expert ids) and a dense projection, for every type poly_mul has.  Not a test: run by hand.
//   poly_mv_bench [reps (at least; enough for 20 ms a column), default 200 [types "8,22,19,..." [shapes inkling|qwen|qwen4|sweep|dense|prompt|many,
//                 default inkling and qwen [rounds, default 5]]]]
// inkling: Inkling 2 Mini (2,304 wide, experts of 2,304 x 1,152 with their gate and up in one call, downs of 1,152);
// qwen: Qwen3.6-35B-A3B (2,048 wide, experts of 2,048 x 512).  Each call reads other experts or another copy of the
// matrix than the last, so the weights come from memory.  Columns: "now" the engine's launch (native_mmvq_ids /
// native_mmvq); with MV_COMPARE=1 also the kernel on 1 and on 4 outputs a threadgroup ("_1" and ""), and the same
// from the type's block decoder ("deq", the dot every type had before).  Every round runs every column in turn and each
// column keeps its best round, so a Mac that is shared hurts them alike.  MV_OLD=path adds a column "old": the same
// launches on that quantized.metal, an earlier one with one output a threadgroup (NVFP4's NVFP4_ROWS, 4).
// MV_BENCH_CACHE=dir keeps the quantized weights there between runs.
#include "test_utils.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "mmq.hpp"
#include "../src/poly/launch.hpp"
#include "../src/poly/quantized.hpp"
#include "ggml.h"
#include "strata/gpu/metal.hpp"
#include <algorithm>
#include <chrono>
#include <memory>
#include <random>
#include <sstream>
#include <string>
namespace k=strata::kernels;
namespace p=strata::poly;
namespace md=strata::poly::metal_detail;
int main(int argc,char** argv){
    const int reps0=argc>1?std::atoi(argv[1]):200;
    constexpr int kMaxReps=5000;
    std::vector<int> types={8,22,19,42,16,14,12,40,2,3,6,7,10,11,13,17,18,20,21,23,29,39};
    if(argc>2){types.clear();std::stringstream ss(argv[2]);std::string t;while(std::getline(ss,t,','))if(!t.empty())types.push_back(std::stoi(t));}
    const std::string only=argc>3?argv[3]:"";
    const int rounds=argc>4?std::atoi(argv[4]):5;
    const char* cache=std::getenv("MV_BENCH_CACHE");
    const bool compare=std::getenv("MV_COMPARE")!=nullptr;
    const char* old=std::getenv("MV_OLD");
    struct Col{const char* head;const char* suffix;int nr;const char* lib;};   // nr 0: the engine's launch, -1: the old file's
    std::vector<Col> cols={{"now","",0,""}};
    if(old)cols.push_back({"old","",-1,"poly_mv_old"});
    if(compare)cols.insert(cols.end(),{{"dot 1","_1",1,"poly_mv_bench"},{"dot 4","",4,"poly_mv_bench"},{"deq 1","_deq1",1,"poly_mv_bench"},
                                       {"deq 4","_deq4",4,"poly_mv_bench"}});
    const std::string blocks="#include <metal_stdlib>\nusing namespace metal;\n#define GGML_COMMON_DECL_METAL\n#define GGML_COMMON_IMPL_METAL\n"+
                             md::read_source(STRATA_POLY_QUANT_COMMON)+md::read_source(STRATA_POLY_DEQUANT_SOURCE);
    const std::string source=blocks+"#define MV_DEQ\n"+md::read_source(STRATA_POLY_QUANT_SOURCE);
    const std::string old_source=old?blocks+"#define NVFP4_ROWS 4\n"+md::read_source(old):"";
    g::Stream s;ck(g::stream_create(&s));g::metal::set_optimize(true);
    if(only=="qwen4_bw2"){
        auto make_quant_rows=[](int type,int ni,int no){
            const size_t rb=k::native_mmvq_weight_bytes(type,ni,1);
            const int sample=std::min(no,512);
            std::vector<unsigned char> head(rb*sample);
            auto gt=ggml_type(type);ggml_quantize_init(gt);
            std::vector<float> wf(size_t(sample)*ni);
            for(size_t i=0;i<wf.size();++i) wf[i]=0.4f*std::sin(float(i)*0.37f+0.13f);
            std::vector<float> imp(ni,1.0f);
            ggml_quantize_chunk(gt,wf.data(),head.data(),0,sample,ni,imp.data());
            std::vector<unsigned char> out(rb*no);
            for(int r=0;r<no;++r) std::memcpy(out.data()+size_t(r)*rb,head.data()+size_t(r%sample)*rb,rb);
            return out;
        };
        auto want_type=[&](int t){
            return argc<=2 || !argv[2][0] || std::find(types.begin(),types.end(),t)!=types.end();
        };
        struct Sh{int ni,no;};
        const Sh shapes_bw[]={{2048,248320},{2048,8192},{2048,4096},{2048,512},{2048,256},{8192,2048}};
        std::printf("%-8s %-18s %8s %8s %9s %9s %7s\n",
                    "type","shape","opt0 us","opt1 us","opt0 GB/s","opt1 GB/s","check");
        for(int type:{14,13,12,8}){
            if(!want_type(type)) continue;
            for(const Sh& sh:shapes_bw){
                if(sh.no==256 && type!=8) continue;
                const size_t per=k::native_mmvq_weight_bytes(type,sh.ni,sh.no);
                const int copies=per>(64ull<<20)?1:std::clamp<int>(int((40ull<<20)/std::max<size_t>(per,1)),2,32);
                auto one=make_quant_rows(type,sh.ni,sh.no);
                Buffer dw(per*copies);
                for(int e=0;e<copies;++e) ck(g::memcpy_sync(static_cast<unsigned char*>(dw.ptr)+per*e,one.data(),per,g::kHostToDevice));
                for(int rows:{1,2,3,4}){
                    if(sh.no==248320 && type==8) continue;
                    Buffer dx(values(size_t(rows)*sh.ni)),q(k::native_q8_1_bytes(sh.ni,rows)),y(size_t(rows)*sh.no*4);
                    k::native_quantize_q8_1(dx.as(),q.ptr,sh.ni,rows,s);
                    ck(g::stream_synchronize(s));
                    auto run_one=[&](bool opt,int i){
                        g::metal::set_optimize(opt);
                        const void* w=static_cast<unsigned char*>(dw.ptr)+per*(i%copies);
                        k::native_mmvq(type,w,q.ptr,y.as(),sh.ni,sh.no,rows,s);
                    };
                    run_one(false,0);ck(g::stream_synchronize(s));
                    auto ref=y.read(size_t(rows)*sh.no);
                    run_one(true,0);ck(g::stream_synchronize(s));
                    auto got=y.read(size_t(rows)*sh.no);
                    float top=0,mdiff=0;
                    for(size_t i=0;i<ref.size();++i){top=std::max(top,std::fabs(ref[i]));mdiff=std::max(mdiff,std::fabs(got[i]-ref[i]));}
                    const bool ok=std::isfinite(mdiff) && mdiff<=1e-3f*(1.0f+top);
                    int reps=std::max(10,std::min(reps0,200));
                    const auto t0=std::chrono::steady_clock::now();
                    for(int i=0;i<reps;++i) run_one(true,i);
                    ck(g::stream_synchronize(s));
                    const double us0=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
                    if(us0<25000) reps=std::min(kMaxReps,int(reps*25000.0/std::max(us0,1.0))+1);
                    else if(us0>100000) reps=std::max(6,int(reps*40000.0/us0));
                    double best[2]={1e30,1e30};
                    for(int r=0;r<rounds;++r) for(int v=0;v<2;++v){
                        if(v==0 && sh.no==248320 && rows>2){best[0]=0;continue;}
                        run_one(v!=0,0);ck(g::stream_synchronize(s));
                        const auto a0=std::chrono::steady_clock::now();
                        for(int i=1;i<=reps;++i) run_one(v!=0,i);
                        ck(g::stream_synchronize(s));
                        best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-a0).count()/reps);
                    }
                    const double bytes=double(per)+double(k::native_q8_1_bytes(sh.ni,rows))+4.0*double(sh.no)*rows;
                    char lb[32];std::snprintf(lb,sizeof lb,"%d->%d r=%d",sh.ni,sh.no,rows);
                    std::printf("%-8s %-18s %8.1f %8.1f %9.2f %9.2f %7s\n",
                                ggml_type_name(ggml_type(type)),lb,best[0],best[1],
                                best[0]>0?bytes/best[0]/1e3:0.0,bytes/best[1]/1e3,ok?"OK":"FAIL");
                    std::fflush(stdout);
                }
            }
        }
        // Basic kernels: gemv_f32 (router 2048->256/512) & moe_sum (n=2048, used=8)
        std::printf("\n%-12s %-18s %8s %8s %9s %9s\n","basic","shape","opt0 us","opt1 us","opt0 GB/s","opt1 GB/s");
        for(int no_g:{256,512}){
            const int ni_g=2048;
            const size_t per=size_t(ni_g)*no_g*4;
            const int copies=16;
            Buffer dw(values(size_t(copies)*ni_g*no_g,0.2f));
            for(int rows:{1,2,3,4,8}){
                Buffer dx(values(size_t(rows)*ni_g,0.5f)),dy(size_t(rows)*no_g*4);
                auto run_g=[&](bool opt,int i){
                    g::metal::set_optimize(opt);
                    p::gemv_f32(dw.as()+size_t(i%copies)*ni_g*no_g,dx.as(),dy.as(),ni_g,no_g,no_g,rows,s);
                };
                int reps=200;
                double best[2]={1e30,1e30};
                for(int r=0;r<rounds;++r) for(int v=0;v<2;++v){
                    run_g(v!=0,0);ck(g::stream_synchronize(s));
                    const auto a0=std::chrono::steady_clock::now();
                    for(int i=1;i<=reps;++i) run_g(v!=0,i);
                    ck(g::stream_synchronize(s));
                    best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-a0).count()/reps);
                }
                const double bytes=double(per)+4.0*double(ni_g)*rows+4.0*double(no_g)*rows;
                char lb[32];std::snprintf(lb,sizeof lb,"%d->%d r=%d",ni_g,no_g,rows);
                std::printf("%-12s %-18s %8.1f %8.1f %9.2f %9.2f\n","gemv_f32",lb,best[0],best[1],
                            bytes/best[0]/1e3,bytes/best[1]/1e3);
            }
        }
        for(int rows:{1,2,4}){
            const int n_m=2048, used_m=8, copies=64;
            const size_t x_el=size_t(rows)*used_m*n_m;
            const size_t w_el=size_t(rows)*used_m;
            const size_t a_el=size_t(rows)*n_m;
            Buffer dx(values(copies*x_el,0.5f)), dw(values(copies*w_el,0.2f)), da(values(copies*a_el,0.1f));
            auto run_m=[&](bool opt,int i){
                g::metal::set_optimize(opt);
                const int c=i%copies;
                p::moe_sum(dx.as()+c*x_el,dw.as()+c*w_el,da.as()+c*a_el,n_m,used_m,rows,s);
            };
            int reps=400;
            double best[2]={1e30,1e30};
            for(int r=0;r<rounds;++r) for(int v=0;v<2;++v){
                run_m(v!=0,0);ck(g::stream_synchronize(s));
                const auto a0=std::chrono::steady_clock::now();
                for(int i=1;i<=reps;++i) run_m(v!=0,i);
                ck(g::stream_synchronize(s));
                best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-a0).count()/reps);
            }
            const double bytes=4.0*(double(x_el)+double(w_el)+2.0*double(a_el));
            char lb[32];std::snprintf(lb,sizeof lb,"n=%d k=%d r=%d",n_m,used_m,rows);
            std::printf("%-12s %-18s %8.1f %8.1f %9.2f %9.2f\n","moe_sum",lb,best[0],best[1],
                        bytes/best[0]/1e3,bytes/best[1]/1e3);
        }
        ck(g::stream_destroy(s));ggml_quantize_free();return 0;
    }
    if(only=="qwen4"){
        auto make_quant_rows=[](int type,int ni,int no){
            const size_t rb=k::native_mmvq_weight_bytes(type,ni,1);
            const int sample=std::min(no,512);
            std::vector<unsigned char> head(rb*sample);
            if(type==40){
                std::mt19937 rng(40);
                for(size_t i=0;i<head.size();++i) head[i]=uint8_t(i%36<4?0x30+rng()%8:rng());
            }else{
                auto gt=ggml_type(type);ggml_quantize_init(gt);
                std::vector<float> wf(size_t(sample)*ni);
                for(size_t i=0;i<wf.size();++i) wf[i]=0.4f*std::sin(float(i)*0.37f+0.13f);
                std::vector<float> imp(ni,1.0f);
                ggml_quantize_chunk(gt,wf.data(),head.data(),0,sample,ni,imp.data());
            }
            std::vector<unsigned char> out(rb*no);
            for(int r=0;r<no;++r) std::memcpy(out.data()+size_t(r)*rb,head.data()+size_t(r%sample)*rb,rb);
            return out;
        };
        auto want_type=[&](int t){
            return argc<=2 || !argv[2][0] || std::find(types.begin(),types.end(),t)!=types.end();
        };
        struct Q4Dense{int type;int ni,no,rows;};
        const Q4Dense dense_cases[]={
            {13,2048,6144,1},{13,2048,6144,2},{13,2048,6144,4},
            {13,2048,12288,1},{13,2048,12288,2},
            {14,2048,248320,1},{14,2048,248320,2},
            {14,2048,4096,1},{14,2048,4096,2},
            {14,4096,2048,1},{14,4096,2048,2},
            {12,2048,6144,1},{12,2048,6144,2},{12,2048,6144,4},
            {12,2048,248320,1},{12,2048,248320,2},
        };
        std::printf("%-10s %-20s %8s %8s %9s %9s %7s\n",
                    "type","shape","opt0 us","opt1 us","opt0 GB/s","opt1 GB/s","check");
        for(const Q4Dense& c:dense_cases){
            if(!want_type(c.type)) continue;
            const size_t per=k::native_mmvq_weight_bytes(c.type,c.ni,c.no);
            // Target ~40 MiB across copies to flush M4 SLC; keep copies=1 for large LM head (>64 MiB).
            const int copies=per>(64ull<<20)?1:std::clamp<int>(int((40ull<<20)/std::max<size_t>(per,1)),2,16);
            auto one=make_quant_rows(c.type,c.ni,c.no);
            Buffer dw(per*copies);
            for(int e=0;e<copies;++e) ck(g::memcpy_sync(static_cast<unsigned char*>(dw.ptr)+per*e,one.data(),per,g::kHostToDevice));
            Buffer dx(values(size_t(c.rows)*c.ni)),q(k::native_q8_1_bytes(c.ni,c.rows)),y(size_t(c.rows)*c.no*4);
            k::native_quantize_q8_1(dx.as(),q.ptr,c.ni,c.rows,s);
            ck(g::stream_synchronize(s));
            auto run_one=[&](bool opt,int i){
                g::metal::set_optimize(opt);
                const void* w=static_cast<unsigned char*>(dw.ptr)+per*(i%copies);
                k::native_mmvq(c.type,w,q.ptr,y.as(),c.ni,c.no,c.rows,s);
            };
            // Warmup & parity check opt=0 vs opt=1
            run_one(false,0);ck(g::stream_synchronize(s));
            auto ref=y.read(size_t(c.rows)*c.no);
            run_one(true,0);ck(g::stream_synchronize(s));
            auto got=y.read(size_t(c.rows)*c.no);
            float top=0,mdiff=0;
            for(size_t i=0;i<ref.size();++i){top=std::max(top,std::fabs(ref[i]));mdiff=std::max(mdiff,std::fabs(got[i]-ref[i]));}
            const bool ok=std::isfinite(mdiff) && mdiff<=1e-3f*(1.0f+top);
            // Calibrate reps to >=25 ms
            int reps=std::max(10,std::min(reps0,200));
            const auto t0=std::chrono::steady_clock::now();
            for(int i=0;i<reps;++i) run_one(true,i);
            ck(g::stream_synchronize(s));
            const double us0=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
            if(us0<25000) reps=std::min(kMaxReps,int(reps*25000.0/std::max(us0,1.0))+1);
            else if(us0>100000) reps=std::max(8,int(reps*40000.0/us0));
            double best[2]={1e30,1e30};
            for(int r=0;r<rounds;++r) for(int v=0;v<2;++v){
                run_one(v!=0,0);ck(g::stream_synchronize(s));
                const auto a0=std::chrono::steady_clock::now();
                for(int i=1;i<=reps;++i) run_one(v!=0,i);
                ck(g::stream_synchronize(s));
                best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-a0).count()/reps);
            }
            const double bytes=double(per)+double(k::native_q8_1_bytes(c.ni,c.rows))+4.0*double(c.no)*c.rows;
            char sh[32];std::snprintf(sh,sizeof sh,"%d->%d r=%d",c.ni,c.no,c.rows);
            std::printf("%-10s %-20s %8.1f %8.1f %9.2f %9.2f %7s\n",
                        ggml_type_name(ggml_type(c.type)),sh,best[0],best[1],
                        bytes/best[0]/1e3,bytes/best[1]/1e3,ok?"OK":"FAIL");
            std::fflush(stdout);
        }
        // MoE k1 (count=8, [512->2048] down & [2048->512] gate/up)
        std::printf("\n%-10s %-20s %8s %8s %9s %9s %7s\n",
                    "type","moe shape","opt0 us","opt1 us","opt0 GB/s","opt1 GB/s","check");
        for(int type:{17,22,18,12}){
            if(!want_type(type)) continue;
            struct MoeCase{const char* tag;int ni,no,count;};
            const MoeCase mcs[]={
                {"k1 512->2048 c=8",512,2048,8},
                {"k1 2048->512 c=8",2048,512,8},
            };
            for(const MoeCase& mc:mcs){
                const size_t per=k::native_mmvq_weight_bytes(type,mc.ni,mc.no);
                const int copies=std::clamp<int>(int((40ull<<20)/std::max<size_t>(per,1)),16,128);
                auto one=make_quant_rows(type,mc.ni,mc.no);
                Buffer dw(per*copies);
                for(int e=0;e<copies;++e) ck(g::memcpy_sync(static_cast<unsigned char*>(dw.ptr)+per*e,one.data(),per,g::kHostToDevice));
                std::vector<const void*> table(copies);
                for(int e=0;e<copies;++e) table[e]=static_cast<unsigned char*>(dw.ptr)+per*e;
                Buffer tab(copies*sizeof(void*)),di(size_t(kMaxReps+2)*mc.count*4);
                tab.put(table.data(),copies*sizeof(void*));
                std::vector<int32_t> ids(size_t(kMaxReps+2)*mc.count);
                for(size_t i=0;i<ids.size();++i) ids[i]=int((i*13+(i/mc.count)*7)%copies);
                di.put(ids.data(),ids.size()*4);
                Buffer dx(values(size_t(mc.count)*mc.ni)),q(k::native_q8_1_bytes(mc.ni,mc.count));
                k::native_quantize_q8_1(dx.as(),q.ptr,mc.ni,mc.count,s);
                Buffer y(size_t(mc.count)*mc.no*4);
                ck(g::stream_synchronize(s));
                auto run_moe=[&](bool opt,int i){
                    g::metal::set_optimize(opt);
                    k::MmvqIds a{tab.as<const void*>(),di.as<int32_t>()+size_t(i)*mc.count,0,q.ptr,
                                 k::native_q8_1_bytes(mc.ni),1,y.as(),size_t(mc.no)};
                    k::native_mmvq_ids(type,a,mc.count,mc.ni,mc.no,s);
                };
                run_moe(false,0);ck(g::stream_synchronize(s));
                auto ref=y.read(size_t(mc.count)*mc.no);
                run_moe(true,0);ck(g::stream_synchronize(s));
                auto got=y.read(size_t(mc.count)*mc.no);
                float top=0,mdiff=0;
                for(size_t i=0;i<ref.size();++i){top=std::max(top,std::fabs(ref[i]));mdiff=std::max(mdiff,std::fabs(got[i]-ref[i]));}
                const bool ok=std::isfinite(mdiff) && mdiff<=1e-3f*(1.0f+top);
                int reps=std::max(50,reps0);
                const auto t0=std::chrono::steady_clock::now();
                for(int i=0;i<reps;++i) run_moe(true,i);
                ck(g::stream_synchronize(s));
                const double us0=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
                if(us0<25000) reps=std::min(kMaxReps,int(reps*25000.0/std::max(us0,1.0))+1);
                double best[2]={1e30,1e30};
                for(int r=0;r<rounds;++r) for(int v=0;v<2;++v){
                    run_moe(v!=0,0);ck(g::stream_synchronize(s));
                    const auto a0=std::chrono::steady_clock::now();
                    for(int i=1;i<=reps;++i) run_moe(v!=0,i);
                    ck(g::stream_synchronize(s));
                    best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-a0).count()/reps);
                }
                const double bytes=double(per)*mc.count+double(k::native_q8_1_bytes(mc.ni,mc.count))+4.0*double(mc.no)*mc.count;
                std::printf("%-10s %-20s %8.1f %8.1f %9.2f %9.2f %7s\n",
                            ggml_type_name(ggml_type(type)),mc.tag,best[0],best[1],
                            bytes/best[0]/1e3,bytes/best[1]/1e3,ok?"OK":"FAIL");
                std::fflush(stdout);
            }
        }
        ck(g::stream_destroy(s));ggml_quantize_free();return 0;
    }
    struct Shape{const char* model;const char* name;int ni,no,used,copies,xr=1;};   // used 0: a dense matrix; xr: the rows of x
    const Shape ink[]={{"inkling","experts gate|up",2304,2304,8,64},{"inkling","experts down",1152,2304,8,64},
                       {"inkling","dense 2304->4096",2304,4096,0,32},{"inkling","dense 4096->2304",4096,2304,0,32}};
    const Shape qwen[]={{"qwen","experts gate|up",2048,1024,8,128},{"qwen","experts down",512,2048,8,128},
                        {"qwen","dense 2048->4096",2048,4096,0,32}};
    std::vector<Shape> shapes;
    if(only=="sweep")shapes={ink[0],ink[1],ink[2],qwen[1]};
    if(only=="dense")shapes={ink[2],ink[3],qwen[2]};
    // a short prompt's launches (lin() takes up to 8 tokens a launch below 32): LFM2.5's dense matrices on 8 tokens and
    // its experts on 20 tokens of 4 experts
    if(only=="prompt")shapes={{"lfm2.5","dense 2048->6144 x8",2048,6144,0,16,8},{"lfm2.5","dense 6144->2048 x8",6144,2048,0,16,8},
                              {"lfm2.5","dense 2048->2048 x8",2048,2048,0,16,8},{"lfm2.5","experts x80",2048,1536,80,64,20}};
    if(only.empty()||only=="inkling")shapes.insert(shapes.end(),std::begin(ink),std::end(ink));
    if(only.empty()||only=="qwen")shapes.insert(shapes.end(),std::begin(qwen),std::end(qwen));
    std::printf("%-8s %-18s %-8s","model","shape","type");
    for(const Col& c:cols)std::printf(" %8s",c.head);
    std::printf("  GB/s now (us)\n");
    for(const Shape& sh:shapes)for(int type:types){
        if(!k::native_mmvq_supported(type) || sh.ni%int(ggml_blck_size(ggml_type(type)))) continue;
        const size_t per=k::native_mmvq_weight_bytes(type,sh.ni,sh.no);
        std::vector<unsigned char> one(per);std::mt19937 rng(1);
        const std::string file=cache?std::string(cache)+"/"+std::to_string(type)+"_"+std::to_string(sh.ni)+"_"+std::to_string(sh.no):"";
        FILE* f=cache?std::fopen(file.c_str(),"rb"):nullptr;
        if(f && std::fread(one.data(),1,per,f)==per) std::fclose(f);
        else {
            if(f) std::fclose(f);
            if(type==40){for(size_t i=0;i<per;++i)one[i]=uint8_t(i%36<4?0x30+rng()%8:rng());}
            else{auto t=ggml_type(type);ggml_quantize_init(t);std::vector<float> w(size_t(sh.no)*sh.ni);for(size_t i=0;i<w.size();++i)w[i]=std::sin(i*.37f);
                 std::vector<float> imp(sh.ni,1);ggml_quantize_chunk(t,w.data(),one.data(),0,sh.no,sh.ni,imp.data());}
            if(cache && (f=std::fopen(file.c_str(),"wb"))){std::fwrite(one.data(),1,per,f);std::fclose(f);}
        }
        Buffer dw(per*sh.copies);for(int e=0;e<sh.copies;++e)ck(g::memcpy_sync(static_cast<unsigned char*>(dw.ptr)+per*e,one.data(),per,g::kHostToDevice));
        std::vector<const void*> table(sh.copies);for(int e=0;e<sh.copies;++e)table[e]=static_cast<unsigned char*>(dw.ptr)+per*e;
        const int used=std::max(sh.used,1);
        Buffer tab(sh.copies*sizeof(void*)),di(size_t(kMaxReps+1)*used*4),dx(values(size_t(sh.xr)*sh.ni)),q(k::native_q8_1_bytes(sh.ni,sh.xr)),
               y(std::max(used,sh.xr)*sh.no*4);
        tab.put(table.data(),sh.copies*sizeof(void*));
        k::native_quantize_q8_1(dx.as(),q.ptr,sh.ni,sh.xr,s);
        std::vector<int32_t> ids(size_t(kMaxReps+1)*used);for(size_t r=0;r<ids.size();++r)ids[r]=int((r*13+r/used*5)%sh.copies);
        di.put(ids.data(),ids.size()*4);
        auto call=[&](const Col& c,int i){
            if(!c.nr){
                if(sh.used){k::MmvqIds a{tab.as<const void*>(),di.as<int32_t>()+size_t(i)*used,0,q.ptr,k::native_q8_1_bytes(sh.ni),used/sh.xr,y.as(),size_t(sh.no)};k::native_mmvq_ids(type,a,used,sh.ni,sh.no,s);}
                else k::native_mmvq(type,table[ids[size_t(i)*used]],q.ptr,y.as(),sh.ni,sh.no,sh.xr,s);
                return;
            }
            md::QArgs a;a.p[1]=q.ptr;a.p[2]=y.ptr;a.ni=sh.ni;a.no=sh.no;a.rows=sh.used?used:sh.xr;a.xstride=k::native_q8_1_bytes(sh.ni);a.ystride=sh.no;
            if(sh.used){a.p[0]=tab.ptr;a.p[3]=di.as<int32_t>()+size_t(i)*used;a.every=used/sh.xr;a.kind=1;}
            else a.p[0]=table[ids[size_t(i)*used]];
            const std::string name="poly_mul_"+std::string(md::quant_name(type))+c.suffix;
            const int nr=c.nr>0?c.nr:type==40?4:1;
            md::dispatch(c.lib,c.nr>0?source:old_source,name.c_str(),a,s,{uint32_t((sh.no+nr-1)/nr),uint32_t(a.rows),1},32,
                         {a.p,6,true,sh.used?a.p[0]:nullptr});
        };
        // enough calls for 20 ms a column: a short burst left the GPU's clocks low and the times twice as far apart
        int reps=reps0;
        std::vector<double> first_us(cols.size());   // each column's first call, its pipeline made then (MV_FIRST=1 prints them)
        {
            const auto f0=std::chrono::steady_clock::now();
            call(cols[0],0);ck(g::stream_synchronize(s));
            first_us[0]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-f0).count();
            const auto t0=std::chrono::steady_clock::now();
            for(int i=1;i<=reps;++i)call(cols[0],i);
            ck(g::stream_synchronize(s));
            const double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
            if(us<20000)reps=std::min(kMaxReps,int(reps*20000/us)+1);
        }
        std::vector<double> best(cols.size(),1e30);
        std::vector<float> first;std::string wrong;   // each column's first call against the engine's: the same sums
        for(int round=0;round<rounds;++round)for(size_t v=0;v<cols.size();++v){
            const auto f0=std::chrono::steady_clock::now();
            call(cols[v],0);ck(g::stream_synchronize(s));
            if(!round && v)first_us[v]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-f0).count();
            if(!round){
                auto out=y.read(size_t(std::max(used,sh.xr))*sh.no);
                if(!v)first=out;
                else{float top=0,d=0;for(size_t i=0;i<out.size();++i){top=std::max(top,std::fabs(first[i]));d=std::max(d,std::fabs(out[i]-first[i]));}
                     if(!(d<=1e-4f*top))wrong+=std::string(" WRONG ")+cols[v].head;}
            }
            const auto t0=std::chrono::steady_clock::now();
            for(int i=1;i<=reps;++i)call(cols[v],i);
            ck(g::stream_synchronize(s));
            best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count()/reps);
        }
        std::printf("%-8s %-18s %-8s",sh.model,sh.name,ggml_type_name(ggml_type(type)));
        for(double b:best)std::printf(" %8.1f",b);
        std::printf("  %7.1f%s",double(per)*used/best[0]/1e3,wrong.c_str());
        if(std::getenv("MV_FIRST")){std::printf("  first calls");for(double f:first_us)std::printf(" %.0f",f);}
        std::printf("\n");
        std::fflush(stdout);
    }
    // Inkling 2's q, k, v, relative positions' and gate's products of a token (3072, 1024, 1024, 384, 3072 outputs of
    // 2304, three inputs): one native_mmvq_many() against five native_mmvq() calls, 32 copies of the five in turn
    if(only.empty()||only=="inkling"||only=="many")for(int type:types){
        constexpr int ni=2304,copies=32;const int outs[5]={3072,1024,1024,384,3072};
        if(!k::native_mmvq_supported(type)||ni%int(ggml_blck_size(ggml_type(type))))continue;
        std::vector<std::unique_ptr<Buffer>> mats,ys;size_t bytes=0;
        for(int j=0;j<5;++j){
            const size_t per=k::native_mmvq_weight_bytes(type,ni,outs[j]);bytes+=per;
            std::vector<unsigned char> w(per);std::mt19937 rng(j);for(size_t i=0;i<per;++i)w[i]=uint8_t(rng());
            if(type!=40)for(size_t b=0;b<per/ggml_type_size(ggml_type(type));++b){   // the blocks' leading half scale, if any, a small one
                unsigned char* blk=w.data()+b*ggml_type_size(ggml_type(type));blk[0]=0;blk[1]=0x20;}
            mats.push_back(std::make_unique<Buffer>(per*copies));
            for(int c=0;c<copies;++c)ck(g::memcpy_sync(static_cast<unsigned char*>(mats.back()->ptr)+per*c,w.data(),per,g::kHostToDevice));
            ys.push_back(std::make_unique<Buffer>(outs[j]*4));
        }
        Buffer dx(values(3*ni)),q(3*k::native_q8_1_bytes(ni));k::native_quantize_q8_1(dx.as(),q.ptr,ni,3,s);
        auto call=[&](bool many,int i){
            k::NativeMmvqMany m{};m.count=5;
            for(int j=0;j<5;++j){m.w[j]=static_cast<unsigned char*>(mats[j]->ptr)+k::native_mmvq_weight_bytes(type,ni,outs[j])*(i%copies);
                                 m.x_q8_1[j]=static_cast<unsigned char*>(q.ptr)+(j<3?j:0)*k::native_q8_1_bytes(ni);m.y[j]=ys[j]->as();m.n_out[j]=outs[j];}
            if(many)k::native_mmvq_many(type,m,ni,s);
            else for(int j=0;j<5;++j)k::native_mmvq(type,m.w[j],m.x_q8_1[j],m.y[j],ni,outs[j],1,s);
        };
        double best[2]={1e30,1e30};const int n=400;
        for(int round=0;round<rounds;++round)for(int v=0;v<2;++v){
            call(v,0);ck(g::stream_synchronize(s));
            const auto t0=std::chrono::steady_clock::now();
            for(int i=1;i<=n;++i)call(v,i);
            ck(g::stream_synchronize(s));
            best[v]=std::min(best[v],std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count()/n);
        }
        std::printf("inkling  attention q|k|v|rel|gate %-8s  five native_mmvq %6.1f us, native_mmvq_many %6.1f us  (%.1f MB)\n",
                    ggml_type_name(ggml_type(type)),best[0],best[1],bytes/1e6);
        std::fflush(stdout);
    }
    ck(g::stream_destroy(s));ggml_quantize_free();return 0;
}
