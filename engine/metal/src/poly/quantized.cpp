// PolyStrata projections on the GGUF block decoders of dequant.metal. All dispatch
// and graph ownership stays in PolyStrata's Metal runtime.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/types.hpp"
#include "launch.hpp"
#include "quantized.hpp"
#include "mmq.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string_view>
#include <vector>
namespace strata::poly::metal_detail {
namespace {
// The block structs and tables (the quant header in its Metal mode) and the block decoders, ahead of a kernel file
std::string block_source() {
    return "#include <metal_stdlib>\nusing namespace metal;\n#define GGML_COMMON_DECL_METAL\n#define GGML_COMMON_IMPL_METAL\n"+
           read_source(STRATA_POLY_QUANT_COMMON)+read_source(STRATA_POLY_DEQUANT_SOURCE);
}
int64_t block_values(int t) { return quant::type_info(t)->blck; }
std::string quant_source() { return block_source()+read_source(STRATA_POLY_QUANT_SOURCE); }
const std::string& mm_source() {
    static const std::string source=block_source()+read_source(STRATA_POLY_MM_SOURCE);
    return source;
}
// The matrix-unit library compiles here (Metal 4's matmul2d); asked once
bool mm_ready() {
    static const bool ready=[] {
        std::string error;
        return gpu::metal::pipeline("poly_mm",mm_source().c_str(),"poly_mm_q4_K_64_64_64_4",error)!=nullptr;
    }();
    return ready;
}
bool is_apple10() {
    static const bool a10=[] {
        gpu::DeviceProp p{};
        return gpu::get_device_properties(&p,0)==gpu::kSuccess && std::string_view(p.gcnArchName)=="apple10";
    }();
    return a10;
}
struct MmTile { int tm=64,tn=64,tk=64,sg=4; };   // mm.metal's tile: rows, outputs, values a step, SIMD groups
struct MArgs {   // mm.metal's MmArgs
    const void* p[6]{};
    uint64_t stride=0,row_bytes=0,ld=0;
    int ni=0,no=0,total=0;
};
static_assert(sizeof(MArgs)==88);
struct GArgs {   // mm.metal's GemmArgs
    const void* p[3]{};
    int m=0,n=0,k=0,pad=0;
};
static_assert(sizeof(GArgs)==40);
// The fp16 copy of a dense matrix (poly_dq) that poly_gemm reads: grown to the largest one, kept; older slabs
// remain valid in retired until process exit so live GraphExec ICB args_buf pointers never dangle.  Larger matrices
// than kDqMax bytes of halves (an output head) and calls of fewer than kDqRows rows stay with poly_mm.
struct DqStore {
    std::mutex mu;
    void* buf=nullptr;
    size_t bytes=0;
    std::vector<void*> retired;
    ~DqStore() {
        if(buf || !retired.empty()) {
            gpu::device_synchronize();
            if(buf) gpu::free_device(buf);
            for(void* p:retired) gpu::free_device(p);
        }
    }
    void* ensure(size_t need) {
        std::lock_guard<std::mutex> lk(mu);
        if(need>bytes) {
            void* next=nullptr;
            if(gpu::malloc_device_raw(&next,need)!=gpu::kSuccess) return nullptr;
            if(buf) retired.push_back(buf);
            buf=next;
            bytes=need;
        }
        return buf;
    }
};
DqStore& dq_store() {
    static DqStore s;
    return s;
}
struct MoEProfStats { uint64_t act_exp,act_rows; };
MoEProfStats moe_prof_stats(const int32_t* bounds,int n,int64_t total,int64_t max_rows,bool has_from,void* s) {
    if(!bounds) return {1ULL,uint64_t(total)};
    if(gpu::metal::prof_level()>=2) {
        gpu::stream_synchronize(static_cast<gpu::Stream>(s));
        if(const auto* hb=static_cast<const int32_t*>(gpu::host_view(bounds))) {
            uint64_t ae=0,ar=0;
            bool ok=hb[0]>=0;
            for(int e=0;e<n && ok;++e) {
                const int32_t d=hb[e+1]-hb[e];
                if(d<0) { ok=false; break; }
                if(d>0) { ar+=uint64_t(d); ++ae; }
            }
            if(ok && (has_from || ar<=uint64_t(total))) return {ae,ar};
        }
    }
    const uint64_t ae=std::min<uint64_t>(uint64_t(n),has_from?uint64_t(n)*uint64_t(max_rows):uint64_t(total));
    const uint64_t ar=has_from?std::min<uint64_t>(uint64_t(total)*8ULL,uint64_t(n)*uint64_t(max_rows))
                              :std::min<uint64_t>(uint64_t(total),uint64_t(n)*uint64_t(max_rows));
    return {ae,ar};
}
constexpr size_t kDqMax=size_t(64)<<20;
constexpr int64_t kDqRows=128;
}
namespace {
bool mm_allowed=!(std::getenv("STRATA_METAL_MM") && std::string(std::getenv("STRATA_METAL_MM"))=="0");
MmTile mm_tile;
}
void allow_mm_rows(bool on) { mm_allowed=on; }
void set_mm_tile(const char* tile) {
    mm_tile=MmTile{};
    if(tile) std::sscanf(tile,"%d,%d,%d,%d",&mm_tile.tm,&mm_tile.tn,&mm_tile.tk,&mm_tile.sg);
}
bool mm_rows(int64_t cols) { return mm_allowed && cols>0 && cols%mm_tile.tk==0 && gpu::metal::optimize() && mm_ready(); }
bool mm_gemm_ready() { return mm_allowed && gpu::metal::optimize() && mm_ready(); }
bool mm_gemm_ex(const void* a,const void* b,float* y,int m,int n,int k,GemmPrec prec,void* s) {
    if(!mm_allowed || m<=0 || n<=0 || k<=0 || !gpu::metal::optimize() || !mm_ready()) return false;
    GArgs g;g.p[0]=a;g.p[1]=b;g.p[2]=y;g.m=m;g.n=n;g.k=k;
    int tm=64,tn=64,sg=4;
    if(prec==GemmPrec::F32) {
        tn=n<=32?32:64;
    } else if(n<=32) {
        tm=16;tn=32;sg=1;
    } else if(n<=128) {
        tm=16;tn=64;sg=2;
    } else if(m>=128 && n>=128) {
        tm=128;tn=64;sg=4;
    }
    const char* pfx=prec==GemmPrec::F32?"poly_gemm_float_":
                    prec==GemmPrec::F16?"poly_gemm_half_half_":
                    prec==GemmPrec::F16_BF16?"poly_gemm_half_bfloat_":"poly_gemm_bfloat_bfloat_";
    const std::string name=prec==GemmPrec::F32
        ? std::string(pfx)+"64_"+std::to_string(tn)+"_4"
        : std::string(pfx)+std::to_string(tm)+"_"+std::to_string(tn)+"_"+std::to_string(sg);
    const uint64_t eb=prec==GemmPrec::F32?4ULL:2ULL;
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t bytes=eb*(uint64_t(m)*k+uint64_t(k)*n)+4ULL*uint64_t(m)*n;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill,bytes,2ULL*uint64_t(m)*n*k});
    }
    const gpu::metal::Access modes[3]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W};
    const size_t sizes[3]={size_t(eb)*size_t(m)*size_t(k),size_t(eb)*size_t(k)*size_t(n),4ULL*size_t(m)*size_t(n)};
    dispatch("poly_mm",mm_source(),name.c_str(),g,s,{uint32_t((n+tn-1)/tn),uint32_t((m+tm-1)/tm),1},uint32_t(sg*32),
             {g.p,3,true,nullptr,modes,sizes});
    return true;
}
bool mm_gemm(const void* a,const void* b,float* y,int m,int n,int k,bool f32,void* s) {
    return mm_gemm_ex(a,b,y,m,n,k,f32?GemmPrec::F32:GemmPrec::F16,s);
}
void to_half(const float* x,void* out_h,int64_t cols,int64_t ld,int64_t rows,void* s) {
    if(rows<=0 || cols<=0) return;
    QArgs a;a.p[0]=x;a.p[1]=out_h;a.ni=int(cols);a.rows=int(rows);a.xstride=ld;
    static const auto source=quant_source();
    const uint32_t threads=uint32_t(std::clamp<int64_t>(cols/4,1,256));
    if(__builtin_expect(gpu::metal::prof_level()>0,0))
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize,6ULL*uint64_t(cols)*rows,0});
    const gpu::metal::Access modes[2]={gpu::metal::Access::R,gpu::metal::Access::W};
    const size_t x_b=rows>1?4ULL*((size_t(rows-1)*size_t(ld))+size_t(cols)):4ULL*size_t(cols);
    const size_t sizes[2]={x_b,2ULL*size_t(cols)*size_t(rows)};
    dispatch("poly_quantized",source,"poly_tohalf",a,s,{uint32_t((cols/4+threads-1)/threads),uint32_t(rows),1},threads,
             {a.p,2,true,nullptr,modes,sizes});
}
uint32_t fast_grid_x(const QArgs& a,uint32_t nr,uint32_t nsg) {
    uint32_t total_sg=0;
    if(a.kind==9) {
        const uint64_t packed[4]={a.stride,a.xstride,a.ystride,a.offset};
        for(int j=0;j<a.count;++j) {
            const uint32_t nj=uint32_t(packed[j/2]>>(32*(j%2)));
            total_sg+=(nj+nr-1u)/nr;
        }
    } else {
        total_sg=(uint32_t(a.no)+nr-1u)/nr;
    }
    return (total_sg+nsg-1u)/nsg;
}
void qrun(const std::string& name,const QArgs& a,void* s,gpu::metal::Grid groups,size_t w_bytes) {
    static const auto source=quant_source();
    std::string kernel=name;
    const bool mul=name.starts_with("poly_mul_");
    const uint64_t total_outputs=uint64_t(groups.x)*groups.y*groups.z;
    // groups.x: the outputs.  4 a threadgroup where the launch has 8,192 outputs or more on Apple10 (M5 Ultra, where
    // fewer leave the GPU too few threadgroups: a dense 2,304 x 4,096 matrix was 13% slower), or 2,048 on Apple9
    // (10-core M4).  Q5_1 always 1: its 4 were 8% slower on Qwen3.6's experts and no faster on Inkling 2's.
    const uint64_t nr4_thresh=is_apple10()?8192ULL:2048ULL;
    const int nr=mul && name!="poly_mul_q5_1" && total_outputs>=nr4_thresh?4:1;
    if(mul && nr==1) kernel+="_1";
    const uint64_t packed[4]={a.stride,a.xstride,a.ystride,a.offset};
    if(mul && a.kind==9) {   // native_mmvq_many: each matrix's outputs in groups of nr
        groups.x=0;
        for(int j=0;j<a.count;++j) groups.x+=(uint32_t(packed[j/2]>>(32*(j%2)))+nr-1)/nr;
    }
    else if(mul) groups.x=(groups.x+nr-1)/nr;
    const bool indirect = mul && (a.kind==1 || a.kind==4 || a.kind==5);
    gpu::metal::Access modes[24]{};
    size_t sizes[24]{};
    size_t nptrs=6;
    if(name.starts_with("poly_quantize")) {
        nptrs=4;
        modes[0]=gpu::metal::Access::R; modes[1]=gpu::metal::Access::W;
        modes[2]=gpu::metal::Access::R; modes[3]=gpu::metal::Access::R;
        const bool has_ids=a.p[2]!=nullptr;
        const size_t row_w=a.kind==2?2ULL*size_t(a.ni):size_t(a.ni);
        const size_t xb=has_ids?0ULL:(a.rows>1?4ULL*((size_t(a.rows-1)*a.xstride)+row_w):4ULL*row_w);
        sizes[0]=xb;
        sizes[1]=size_t(a.ni/32)*36ULL*size_t(a.rows);
        sizes[2]=has_ids?4ULL*size_t(a.rows):0ULL;
        sizes[3]=a.p[3]?(has_ids?0ULL:4ULL*size_t(a.ni)*size_t(a.rows)):0ULL;
    } else if(a.kind==8 || a.kind==9) {
        nptrs=size_t(3*a.count);
        const size_t x_b=size_t(a.ni/32)*36ULL*size_t(a.kind==9?a.rows:1);
        for(int j=0;j<a.count;++j) {
            modes[3*j]=gpu::metal::Access::R; modes[3*j+1]=gpu::metal::Access::R; modes[3*j+2]=gpu::metal::Access::W;
            const size_t no_j=a.kind==8?size_t(a.no):size_t(uint32_t(packed[j/2]>>(32*(j%2))));
            sizes[3*j]=w_bytes && a.kind==8?w_bytes:0;
            sizes[3*j+1]=x_b;
            sizes[3*j+2]=4ULL*no_j*size_t(a.kind==9?a.rows:1);
        }
    } else {
        for(int j=0;j<6;++j) modes[j]=gpu::metal::Access::R;
        modes[2]=gpu::metal::Access::W;
        sizes[0]=w_bytes;
        if(a.kind==0) {
            sizes[1]=size_t(a.ni/32)*36ULL*size_t(a.rows);
            sizes[2]=4ULL*size_t(a.no)*size_t(a.rows);
        } else if(a.kind==1 || a.kind==2 || a.kind==6 || a.kind==7) {
            sizes[2]=(a.kind!=1 && a.p[3])?0ULL:4ULL*((size_t(std::max(a.rows,1)-1)*size_t(a.ystride))+size_t(a.no));
        }
    }
    uint32_t threads = 32;
    if(name=="poly_mul_q8_0" && (a.kind==0 || a.kind==9) && a.rows==1 && groups.y==1 && groups.z==1 &&
       nr==1 && a.ni>=2048 && (a.ni%2048)==0 && total_outputs<=1024 && is_apple10() && gpu::metal::optimize()) {
        // On high-core-count Apple10 (64-core M5 Ultra), small Q8_0 matrices (e.g. 2048->256 GR down) underfill with
        // 4-out/TG _fast (64 TGs) vs 1-out/TG _k4 (256 TGs).
        kernel="poly_mul_q8_0_k4";
        threads=128;
    } else if((name=="poly_mul_q5_K" || name=="poly_mul_q6_K" || name=="poly_mul_q4_K" || name=="poly_mul_q8_0") &&
       (a.kind==0 || a.kind==9) && a.rows==1 && groups.y==1 && groups.z==1 && gpu::metal::optimize()) {
        const uint32_t nr_f = total_outputs>=nr4_thresh ? 4u : 2u;
        const uint32_t nsg_f = (nr_f==4u && name!="poly_mul_q5_K") ? 4u : 2u;
        kernel = name + (nr_f==4u ? "_fast4" : "_fast");
        groups.x = fast_grid_x(a,nr_f,nsg_f);
        threads = nsg_f * 32u;
    }
    dispatch("poly_quantized",source,kernel.c_str(),a,s,groups,threads,
             {a.p,nptrs,true,indirect?a.p[0]:nullptr,modes,sizes,true});
}
// The types whose dot poly_mulr2 has split (quantized.metal: split_q8_0, split_q6_K and the DeqDot types'): each
// weight piece decoded once for all the rows.  The others take poly_mulr, which decodes it again for each row.
bool mulr2_type(int t) {
    switch(t) {
    case 8: case 14: case 40:                                              // q8_0, q6_K, nvfp4
    case 2: case 3: case 6: case 7: case 39: case 10: case 11: case 12: case 13: // q4_0 q4_1 q5_0 q5_1 mxfp4 q2_K q3_K q4_K q5_K
    case 17: case 18: case 20: case 21: case 23: case 29: return true;     // iq2_xs iq3_xxs iq4_nl iq3_s iq4_xs iq1_m
    default: return false;
    }
}
// 256-K superblock-tiled lossless simdgroup_half8x8 -> simdgroup_float8x8 MMA gate (NSG=4, NT=2, 64 outputs/TG):
// - 2048 outputs -> 32 TGs saturates 10-core Apple9 (M4), but leaves half the cores idle on 64-core Apple10 (M5 Ultra);
//   Apple10 gates MMA256 at >= 8192 outputs (128+ TGs).
// - Q4_K / Q5_K: rows>=2 on Apple9, rows>=3 on Apple10; Q6_K: rows>=3; Q8_0: rows>=4 (smaller rows use fast_r2/r3).
bool use_mma256(int type,int rows,uint32_t total_no,int ni) {
    const bool a10 = is_apple10();
    const uint32_t min_no = a10 ? 8192u : 2048u;
    if(total_no<min_no || (ni%256)!=0 || rows>8) return false;
    if(type==12 || type==13) return rows>=(a10?3:2);
    if(type==14) return rows>=3;
    if(type==8)  return rows>=4;
    return false;
}
bool use_fast_mulr2(int type,int rows,uint32_t total_no) {
    if(!(type==13 || type==14 || type==12 || type==8) || rows>8) return false;
    // On high-core-count Apple10 (64-core M5 Ultra), small matrices (< 2048 outputs, e.g. 2048->256 GR down)
    // underfill with multi-output/TG fast_r* (32-64 TGs) vs 1-out/TG k4r4/1r4 (256+ TGs).
    if(is_apple10() && total_no<2048u) return false;
    return true;
}
// native_mmvq() of 2 to 8 rows: uses 256-K lossless MMA for large matrices and specialized low-reg fast SIMD
// kernels (_fast_r2/r3/r4/r8) for small matrices or rows=2..3 where SIMD already saturates DRAM bandwidth.
void mulr_run(int type,const QArgs& a,void* s,size_t w_bytes) {
    static const auto source=quant_source();
    const gpu::metal::Access modes[6]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                       gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R};
    const size_t sizes[6]={w_bytes,size_t(a.ni/32)*36ULL*size_t(a.rows),4ULL*size_t(a.no)*size_t(a.rows),0,0,0};
    const bool r2=mulr2_type(type);
    if(gpu::metal::optimize() && use_mma256(type,a.rows,uint32_t(a.no),a.ni)) {
        const std::string kname = std::string("poly_mulr2_") + quant_name(type) + "_mma256";
        dispatch("poly_quantized",source,kname.c_str(),a,s,{fast_grid_x(a,16u,4u),1,1},128u,
                 {a.p,6,true,nullptr,modes,sizes,true});
        return;
    }
    if(gpu::metal::optimize() && use_fast_mulr2(type,a.rows,uint32_t(a.no))) {
        const char* rsuf = a.rows==2 ? "_fast_r2" : (a.rows==3 ? "_fast_r3" : (a.rows==4 ? "_fast_r4" : "_fast_r8"));
        const uint32_t nr_f = (a.rows==2 && (type==14 || type==8)) ? 4u : 2u;
        const uint32_t nsg_f = 2u;
        const std::string kname = std::string("poly_mulr2_") + quant_name(type) + rsuf;
        dispatch("poly_quantized",source,kname.c_str(),a,s,{fast_grid_x(a,nr_f,nsg_f),1,1},nsg_f*32u,
                 {a.p,6,true,nullptr,modes,sizes,true});
        return;
    }
    if(type==8 && a.rows<=8) {
        const bool k4 = a.ni>=2048 && (a.ni%2048)==0 && a.no<=1024 && gpu::metal::optimize();
        const char* kname = k4 ? (a.rows<=4 ? "poly_mulr2_q8_0_k4r4" : "poly_mulr2_q8_0_k4r8")
                               : (a.rows<=4 ? "poly_mulr2_q8_0_1r4" : "poly_mulr2_q8_0_1");
        dispatch("poly_quantized",source,kname,a,s,{uint32_t(a.no),1,1},
                 k4?128u:32u,{a.p,6,true,nullptr,modes,sizes,true});
        return;
    }
    if((type==12 || type==13 || type==14) && a.rows<=4) {
        const std::string k=std::string("poly_mulr2_")+quant_name(type)+"_1r4";
        dispatch("poly_quantized",source,k.c_str(),a,s,{uint32_t(a.no),1,1},32,
                 {a.p,6,true,nullptr,modes,sizes,true});
        return;
    }
    const int nr=!r2 && type!=7 && a.no>=8192?4:1;
    const std::string kernel=std::string(r2?"poly_mulr2_":"poly_mulr_")+quant_name(type)+(nr==1?"_1":"");
    dispatch("poly_quantized",source,kernel.c_str(),a,s,{uint32_t((a.no+nr-1)/nr),1,1},32,
             {a.p,6,true,nullptr,modes,sizes,true});
}
const char* quant_name(int t) {
    switch(t) {
#define Q(id,name) case id:return #name;
    Q(2,q4_0) Q(3,q4_1) Q(6,q5_0) Q(7,q5_1) Q(8,q8_0) Q(10,q2_K) Q(11,q3_K) Q(12,q4_K) Q(13,q5_K)
    Q(14,q6_K) Q(16,iq2_xxs) Q(17,iq2_xs) Q(18,iq3_xxs) Q(19,iq1_s) Q(20,iq4_nl) Q(21,iq3_s)
    Q(22,iq2_s) Q(23,iq4_xs) Q(29,iq1_m) Q(39,mxfp4) Q(40,nvfp4) Q(42,q2_0)
#undef Q
    default:return nullptr;
    }
}
}
namespace strata::kernels {
using namespace poly::metal_detail;
bool native_mmvq_supported(int t) noexcept { return quant_name(t); }
bool native_mmvq_ids_supported(int t) { return native_mmvq_supported(t); }
size_t native_q8_1_bytes(int n,int rows) {
    if(n<=0 || n%32 || rows<=0) throw std::invalid_argument("Q8_1 shape");
    return size_t(n/32)*36*rows;
}
size_t native_mmvq_weight_bytes(int t,int ni,int no) {
    if(!native_mmvq_supported(t) || ni<=0 || no<=0 || ni%block_values(t)) throw std::invalid_argument("Metal quantized matrix shape");
    return quant::row_bytes(t,ni)*no;
}
void native_quantize_q8_1(const float* x,void* q,int n,int rows,void* s) {
    native_q8_1_bytes(n,rows);
    QArgs a;a.p[0]=x;a.p[1]=q;a.ni=n;a.rows=rows;a.xstride=n;
    if(__builtin_expect(gpu::metal::prof_level()>0,0))
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize,4ULL*uint64_t(n)*rows+native_q8_1_bytes(n,rows),2ULL*uint64_t(n)*rows});
    qrun("poly_quantize",a,s,{uint32_t(n/32),uint32_t(rows),1});
}
void native_swiglu_quantize_q8_1(const float* gate,const float* up,void* q,int n,int rows,void* s) {
    native_q8_1_bytes(n,rows);
    QArgs a;a.p[0]=gate;a.p[1]=q;a.p[3]=up;a.ni=n;a.rows=rows;a.xstride=n;a.kind=1;
    if(__builtin_expect(gpu::metal::prof_level()>0,0))
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize,8ULL*uint64_t(n)*rows+native_q8_1_bytes(n,rows),4ULL*uint64_t(n)*rows});
    qrun("poly_quantize",a,s,{uint32_t(n/32),uint32_t(rows),1});
}
void native_add_rms_norm_q8_1(float* x,const float* add,const float* w,float* y,void* q,int n,int rows,float eps,int,void* s) {
    if(add) poly::axpy(add,1,x,n*rows,true,s);
    poly::rms_norm(x,w,y,n,rows,eps,s);
    native_quantize_q8_1(y,q,n,rows,s);
}
void native_mmvq(int type,const void* w,const void* x,float* y,int ni,int no,int rows,void* s) {
    const size_t w_b=native_mmvq_weight_bytes(type,ni,no);
    QArgs a;a.p[0]=w;a.p[1]=x;a.p[2]=y;a.ni=ni;a.no=no;a.rows=rows;a.xstride=native_q8_1_bytes(ni);a.ystride=no;
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t b=uint64_t(quant::row_bytes(type,ni))*no+native_q8_1_bytes(ni,rows)+4ULL*uint64_t(no)*rows;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,b,2ULL*uint64_t(rows)*ni*no});
    }
    if(rows>=2 && rows<=8 && gpu::metal::optimize()) {   // the weights read once for the rows (poly_mulr, poly_mulr2)
        mulr_run(type,a,s,w_b);
        return;
    }
    qrun(std::string("poly_mul_")+quant_name(type),a,s,{uint32_t(no),uint32_t(rows),1},w_b);
}
bool native_mmvq_slots(int t,const MmvqSlots& a,int count,int ni,int no,void* s) {
    if(!native_mmvq_supported(t) || count<0 || count>8) return false;
    if(!count) return true;
    if(!gpu::metal::optimize()) {
        for(int i=0;i<count;++i) native_mmvq(t,a.w[i],a.x[i],a.y[i],ni,no,1,s);
        return true;
    }
    const size_t w_b=native_mmvq_weight_bytes(t,ni,no);
    QArgs q; q.ni=ni; q.no=no; q.rows=count; q.count=count; q.ystride=1; q.kind=8;
    for(int i=0;i<count;++i) { q.p[3*i]=a.w[i]; q.p[3*i+1]=a.x[i]; q.p[3*i+2]=a.y[i]; }
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t b=uint64_t(count)*(uint64_t(quant::row_bytes(t,ni))*no+native_q8_1_bytes(ni,1)+4ULL*no);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,b,2ULL*uint64_t(count)*ni*no});
    }
    qrun(std::string("poly_mul_")+quant_name(t),q,s,{uint32_t(no),uint32_t(count),1},w_b);
    return true;
}
void native_mmvq_ids_group(const int32_t* ids,int count,void* group_buf,void* s) {
    if(!ids || !group_buf || count<=0 || count>64) return;
    static const auto source=quant_source();
    QArgs q; q.p[0]=ids; q.p[1]=group_buf; q.rows=count;
    const gpu::metal::Access modes[2]={gpu::metal::Access::R,gpu::metal::Access::W};
    const size_t sizes[2]={4ULL*size_t(count),kMmvqIdsGroupBytes};
    dispatch("poly_quantized",source,"poly_mmvq_ids_group",q,s,{1,1,1},64,{q.p,2,true,nullptr,modes,sizes});
}
bool native_mmvq_ids(int t,const MmvqIds& a,int count,int ni,int no,void* s) {
    if(!native_mmvq_supported(t)) return false;
    if(!count) return true;
    native_mmvq_weight_bytes(t,ni,no);
    QArgs q;q.p[0]=a.table;q.p[1]=a.x;q.p[2]=a.y;q.p[3]=a.ids;q.ni=ni;q.no=no;q.rows=count;
    q.xstride=a.x_stride;q.ystride=a.y_stride;q.offset=a.offset;q.every=a.x_every;q.kind=1;
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t b=uint64_t(quant::row_bytes(t,ni))*no*uint64_t(count)+native_q8_1_bytes(ni,count)+4ULL*uint64_t(no)*count;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,b,2ULL*uint64_t(count)*ni*no});
    }
    const uint64_t k1_thresh = is_apple10() ? 8192ULL : 2048ULL;
    if((t==40 || t==12 || t==17 || t==18 || t==22) && no%4==0 && gpu::metal::optimize() && uint64_t(no)*count>=k1_thresh) {
        static const auto source=quant_source();
        const bool grouped = a.group_buf && a.group_ready && count>1 && count<=64;
        if(grouped) q.p[4]=a.group_buf;
        const gpu::metal::Access modes[6]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                           gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R};
        const size_t sizes[6]={0,0,4ULL*((size_t(count-1)*size_t(a.y_stride))+size_t(no)),4ULL*size_t(count),
                               grouped?kMmvqIdsGroupBytes:0,0};
        const uint32_t nsg_k1 = (t==40) ? 1u : (t==12 ? 4u : 8u);
        const uint32_t nr_k1 = (t==17 || t==18 || t==22) ? 8u : 4u;
        const uint32_t out_per_tg = nsg_k1 * nr_k1;
        const std::string k=std::string("poly_mul_")+quant_name(t)+(grouped?"_k1g":"_k1");
        dispatch("poly_quantized",source,k.c_str(),q,s,
                 {uint32_t((uint32_t(no)+out_per_tg-1u)/out_per_tg),uint32_t(count),1},nsg_k1*32u,
                 {q.p,6,true,q.p[0],modes,sizes,true});
        return true;
    }
    qrun(std::string("poly_mul_")+quant_name(t),q,s,{uint32_t(no),uint32_t(count),1});return true;
}
// Any type poly_mul has: the matrices' outputs one after another in one launch (kind 9), each output the sum
// native_mmvq() gives it
bool native_mmvq_many_fits(int t,const NativeMmvqMany& m,int ni) {
    if(!native_mmvq_supported(t) || m.count<1 || m.count>8 || ni<=0 || ni%block_values(t)) return false;
    for(int j=0;j<m.count;++j) if(!m.w[j] || !m.x_q8_1[j] || !m.y[j] || m.n_out[j]<=0) return false;
    return true;
}
void native_mmvq_many(int t,const NativeMmvqMany& m,int ni,void* s) {
    if(!native_mmvq_many_fits(t,m,ni)) throw std::invalid_argument("native_mmvq_many: not these matrices");
    QArgs q;q.ni=ni;q.rows=1;q.count=m.count;q.kind=9;
    uint64_t packed[4]={};   // n_out[j], 32 bits each, in the four 64-bit fields kind 9 does not otherwise read
    uint32_t total=0;
    for(int j=0;j<m.count;++j) {
        q.p[3*j]=m.w[j];q.p[3*j+1]=m.x_q8_1[j];q.p[3*j+2]=m.y[j];
        packed[j/2]|=uint64_t(uint32_t(m.n_out[j]))<<(32*(j%2));
        total+=uint32_t(m.n_out[j]);
    }
    q.stride=packed[0];q.xstride=packed[1];q.ystride=packed[2];q.offset=packed[3];
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t b=uint64_t(quant::row_bytes(t,ni))*total+native_q8_1_bytes(ni,m.count)+4ULL*total;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,b,2ULL*uint64_t(ni)*total});
    }
    qrun(std::string("poly_mul_")+quant_name(t),q,s,{total,1,1});
}
bool native_mmvq_many_rows_fits(int t,const NativeMmvqMany& m,int ni,int rows) {
    if(rows==1) return native_mmvq_many_fits(t,m,ni);
    return rows>=2 && rows<=8 && mulr2_type(t) && gpu::metal::optimize() && native_mmvq_many_fits(t,m,ni);
}
void native_mmvq_many_rows(int t,const NativeMmvqMany& m,int ni,int rows,void* s) {
    if(rows==1) { native_mmvq_many(t,m,ni,s); return; }
    if(!native_mmvq_many_rows_fits(t,m,ni,rows)) throw std::invalid_argument("native_mmvq_many_rows: not these matrices");
    QArgs q;q.ni=ni;q.rows=rows;q.count=m.count;q.kind=9;
    uint64_t packed[4]={};
    uint32_t total=0;
    for(int j=0;j<m.count;++j) {
        q.p[3*j]=m.w[j];q.p[3*j+1]=m.x_q8_1[j];q.p[3*j+2]=m.y[j];
        packed[j/2]|=uint64_t(uint32_t(m.n_out[j]))<<(32*(j%2));
        total+=uint32_t(m.n_out[j]);
    }
    q.stride=packed[0];q.xstride=packed[1];q.ystride=packed[2];q.offset=packed[3];
    static const auto source=quant_source();
    int nr=1;
    std::string kernel=std::string("poly_mulr2_")+quant_name(t)+"_1";
    uint32_t threads=32;
    uint32_t gx=0;
    bool same_x=true;
    for(int j=0;j<m.count;++j) if(m.x_q8_1[j]!=m.x_q8_1[0]) same_x=false;
    if(gpu::metal::optimize() && same_x && use_mma256(t,rows,total,ni)) {
        kernel = std::string("poly_mulr2_") + quant_name(t) + "_mma256";
        threads = 128u;
        gx = fast_grid_x(q,16u,4u);
    } else if(gpu::metal::optimize() && use_fast_mulr2(t,rows,total)) {
        const char* rsuf = rows==2 ? "_fast_r2" : (rows==3 ? "_fast_r3" : (rows==4 ? "_fast_r4" : "_fast_r8"));
        const uint32_t nr_f = (rows==2 && (t==14 || t==8)) ? 4u : 2u;
        const uint32_t nsg_f = 2u;
        kernel = std::string("poly_mulr2_") + quant_name(t) + rsuf;
        threads = nsg_f * 32u;
        gx = fast_grid_x(q,nr_f,nsg_f);
    } else if(t==8 && rows<=8) {
        if(ni>=2048 && (ni%2048)==0 && total<=1024 && gpu::metal::optimize()) {
            kernel = rows<=4 ? "poly_mulr2_q8_0_k4r4" : "poly_mulr2_q8_0_k4r8";
            threads = 128;
        } else if(rows<=4) {
            kernel="poly_mulr2_q8_0_1r4";
        }
        for(int j=0;j<m.count;++j) gx+=(uint32_t(m.n_out[j])+nr-1)/nr;
    } else {
        if((t==12 || t==13 || t==14) && rows<=4) kernel=std::string("poly_mulr2_")+quant_name(t)+"_1r4";
        for(int j=0;j<m.count;++j) gx+=(uint32_t(m.n_out[j])+nr-1)/nr;
    }
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t b=uint64_t(quant::row_bytes(t,ni))*total+native_q8_1_bytes(ni,rows)*uint64_t(m.count)+4ULL*uint64_t(total)*rows;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,b,2ULL*uint64_t(rows)*ni*total});
    }
    gpu::metal::Access modes[24]{};
    size_t sizes[24]{};
    const size_t x_b=native_q8_1_bytes(ni,rows);
    for(int j=0;j<m.count;++j) {
        modes[3*j]=gpu::metal::Access::R; modes[3*j+1]=gpu::metal::Access::R; modes[3*j+2]=gpu::metal::Access::W;
        sizes[3*j]=0; sizes[3*j+1]=x_b; sizes[3*j+2]=4ULL*size_t(m.n_out[j])*size_t(rows);
    }
    dispatch("poly_quantized",source,kernel.c_str(),q,s,{gx,1,1},threads,{q.p,size_t(3*q.count),true,nullptr,modes,sizes,true});
}
}
namespace strata::poly {
using namespace metal_detail;
// The products' pipelines (every type, both tiles) made at load: about 3 ms from Metal's cache, 0.3 s the first time
// after an update.  Made on the way in the first request, poly_mul's two kernels a type kept LFM2.5 UD-IQ2_M's first
// prompt at 0.20-0.22 s in 8 of 8 starts, where the engine before them read it in 0.16-0.17 s in about half.
Mmq::Mmq() {
    static const auto source=quant_source();
    std::string error;
    for(int t=0;t<64;++t) if(quant_name(t))
        for(const char* tile:{"","_1"})
            gpu::metal::pipeline("poly_quantized",source.c_str(),(std::string("poly_mul_")+quant_name(t)+tile).c_str(),error);
    for(const char* k:{"poly_mul_q8_0_fast","poly_mul_q8_0_fast4",
                       "poly_mulr2_q8_0_fast_r2","poly_mulr2_q8_0_fast_r3","poly_mulr2_q8_0_fast_r4","poly_mulr2_q8_0_fast_r8","poly_mulr2_q8_0_mma256",
                       "poly_mul_q8_0_k4","poly_mulr2_q8_0_k4r4","poly_mulr2_q8_0_k4r8",
                       "poly_mulr2_q8_0_1r4","poly_mulr2_q8_0_1",
                       "poly_mul_q4_K_fast","poly_mul_q4_K_fast4",
                       "poly_mulr2_q4_K_fast_r2","poly_mulr2_q4_K_fast_r3","poly_mulr2_q4_K_fast_r4","poly_mulr2_q4_K_fast_r8","poly_mulr2_q4_K_mma256",
                       "poly_mulr2_q4_K_1r4","poly_mulr2_q4_K_1",
                       "poly_mul_q5_K_fast","poly_mul_q5_K_fast4",
                       "poly_mulr2_q5_K_fast_r2","poly_mulr2_q5_K_fast_r3","poly_mulr2_q5_K_fast_r4","poly_mulr2_q5_K_fast_r8","poly_mulr2_q5_K_mma256",
                       "poly_mulr2_q5_K_1r4","poly_mulr2_q5_K_1","poly_mulr2_q5_K_mma",
                       "poly_mul_q6_K_fast","poly_mul_q6_K_fast4",
                       "poly_mulr2_q6_K_fast_r2","poly_mulr2_q6_K_fast_r3","poly_mulr2_q6_K_fast_r4","poly_mulr2_q6_K_fast_r8","poly_mulr2_q6_K_mma256",
                       "poly_mulr2_q6_K_1r4","poly_mulr2_q6_K_1",
                       "poly_mmvq_ids_group",
                       "poly_mul_nvfp4_k1","poly_mul_q4_K_k1",
                       "poly_mul_iq2_s_k1","poly_mul_iq2_xs_k1","poly_mul_iq3_xxs_k1",
                       "poly_mul_nvfp4_k1g","poly_mul_q4_K_k1g",
                       "poly_mul_iq2_s_k1g","poly_mul_iq2_xs_k1g","poly_mul_iq3_xxs_k1g"})
        gpu::metal::pipeline("poly_quantized",source.c_str(),k,error);
}
Mmq::~Mmq() = default;
bool Mmq::fits(int t,int64_t rows,int64_t cols) {
    return kernels::native_mmvq_supported(t) && rows>0 && rows<=INT32_MAX && cols>0 && cols<=INT32_MAX && cols%block_values(t)==0;
}
// room for either form of the rows: q8_1, or fp16 on the matrix-unit path (mm_rows())
size_t Mmq::q8_bytes(int64_t rows,int64_t cols) {
    return std::max(kernels::native_q8_1_bytes(int(cols),int(rows)),size_t(rows)*size_t(cols)*2);
}
void Mmq::quantize(const float* x,const int32_t* ids,void* q,int,int64_t cols,int64_t ld,int64_t rows,void* s) {
    QArgs a;a.p[0]=x;a.p[1]=q;a.p[2]=ids;a.ni=int(cols);a.rows=int(rows);a.xstride=ld;
    if(mm_rows(cols)) {
        static const auto source=quant_source();
        const uint32_t threads=uint32_t(std::min<int64_t>(256,cols/4));
        if(__builtin_expect(gpu::metal::prof_level()>0,0))
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize,6ULL*uint64_t(cols)*rows,0});
        const gpu::metal::Access modes[3]={gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::R};
        const size_t x_b=ids?0ULL:(rows>1?4ULL*((size_t(rows-1)*size_t(ld))+size_t(cols)):4ULL*size_t(cols));
        const size_t sizes[3]={x_b,2ULL*size_t(cols)*size_t(rows),ids?4ULL*size_t(rows):0ULL};
        dispatch("poly_quantized",source,"poly_tohalf",a,s,{uint32_t((cols/4+threads-1)/threads),uint32_t(rows),1},threads,
                 {a.p,3,true,nullptr,modes,sizes});
        return;
    }
    if(__builtin_expect(gpu::metal::prof_level()>0,0))
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize,4ULL*uint64_t(cols)*rows+kernels::native_q8_1_bytes(int(cols),int(rows)),2ULL*uint64_t(cols)*rows});
    qrun("poly_quantize",a,s,{uint32_t(cols/32),uint32_t(rows),1});
}
bool Mmq::reads_by_index(int,int64_t cols) {
    static const bool on = std::getenv("STRATA_METAL_MM_INDEXED") && std::string(std::getenv("STRATA_METAL_MM_INDEXED")) == "1";
    return on && mm_rows(cols);
}
bool Mmq::int8(int,int64_t) { return false; }   // rows in q8_1 or fp16 here, never gemm_iq_i8_quantize's
void Mmq::mul(const void* w,int type,int64_t nr,int64_t nc,size_t stride,int n,const void* x,
              const int32_t* bounds,const int32_t* ids,int64_t total,int64_t max_rows,float* y,int64_t ld,void* s,
              const int32_t* from) {
    if(n<=0 || total<=0 || max_rows<=0) return;
    if(!fits(type,nr,nc)) throw std::invalid_argument("Metal MMQ shape");
    if(from && (!mm_rows(nc) || !bounds)) throw std::logic_error("Metal MMQ reads no rows by index");
    const size_t half_bytes=size_t(nr)*size_t(nc)*2;
    if(mm_rows(nc) && !bounds && !ids && ld==nr && total>=kDqRows && half_bytes<=kDqMax) {
        if(void* cur_dq=dq_store().ensure(half_bytes)) {
            MArgs m;m.p[0]=w;m.p[1]=cur_dq;m.row_bytes=quant::row_bytes(type,nc);m.ni=int(nc);m.no=int(nr);
            const uint64_t threads=uint64_t(nr)*uint64_t(nc/16);
            if(__builtin_expect(gpu::metal::prof_level()>0,0))
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize,uint64_t(m.row_bytes)*nr+2ULL*uint64_t(nr)*nc,0});
            const gpu::metal::Access modes[2]={gpu::metal::Access::R,gpu::metal::Access::W};
            const size_t sizes[2]={size_t(m.row_bytes)*size_t(nr),2ULL*size_t(nr)*size_t(nc)};
            dispatch("poly_mm",mm_source(),(std::string("poly_dq_")+quant_name(type)).c_str(),m,s,
                     {uint32_t((threads+255)/256),1,1},256,{m.p,2,true,nullptr,modes,sizes});
            mm_gemm(x,cur_dq,y,int(total),int(nr),int(nc),false,s);
            return;
        }
    }
    if(mm_rows(nc)) {   // TM rows of one matrix and TN outputs a threadgroup, the rows past a matrix's bounds idle
        MArgs m;m.p[0]=w;m.p[1]=x;m.p[2]=y;m.p[3]=ids;m.p[4]=bounds;m.p[5]=from;
        m.stride=stride;m.row_bytes=quant::row_bytes(type,nc);m.ld=uint64_t(ld);m.ni=int(nc);m.no=int(nr);m.total=int(total);
        const int64_t rows=bounds?max_rows:total;
        // matrices of 32 rows or fewer (most of Qwen3.6's 256 experts in a batch of 1,024 tokens) leave half of a
        // 64-row tile empty: the 32-row one.  The products are the same to the bit whatever the tile.
        MmTile t=mm_tile;
        if(rows<=32 && t.tm==64 && t.tn==64 && t.tk==64 && t.sg==4) t.tm=32;
        const std::string name=std::string(from?"poly_mm_idx_":"poly_mm_")+quant_name(type)+"_"+std::to_string(t.tm)+"_"+std::to_string(t.tn)+"_"+
                               std::to_string(t.tk)+"_"+std::to_string(t.sg);
        if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
            const auto st=moe_prof_stats(bounds,n,total,max_rows,from!=nullptr,s);
            const uint64_t b=uint64_t(m.row_bytes)*nr*st.act_exp+2ULL*st.act_rows*nc+4ULL*st.act_rows*nr;
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill,b,2ULL*st.act_rows*nr*nc});
        }
        const gpu::metal::Access modes[6]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                           gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R};
        const size_t x_b=from?0ULL:2ULL*size_t(total)*size_t(nc);
        const size_t y_b=(from || ids)?0ULL:(4ULL*((size_t(total-1)*size_t(ld))+size_t(nr)));
        const size_t sizes[6]={bounds?0ULL:size_t(m.row_bytes)*size_t(nr),x_b,y_b,
                               ids?(from?0ULL:4ULL*size_t(total)):0ULL,bounds?4ULL*size_t(n+1):0ULL,0ULL};
        dispatch("poly_mm",mm_source(),name.c_str(),m,s,
                 {uint32_t((nr+t.tn-1)/t.tn),uint32_t((rows+t.tm-1)/t.tm),uint32_t(bounds?n:1)},uint32_t(32*t.sg),
                 {m.p,6,true,nullptr,modes,sizes});
        return;
    }
    const bool opt=gpu::metal::optimize(), flat=opt && bounds && total<max_rows*n;
    QArgs a;a.p[0]=w;a.p[1]=x;a.p[2]=y;a.p[3]=ids;a.p[4]=bounds;a.ni=int(nc);a.no=int(nr);a.rows=int(total);a.count=n;
    a.xstride=kernels::native_q8_1_bytes(int(nc));a.ystride=ld;a.stride=stride;a.kind=flat?7:(opt?6:2);
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const auto st=moe_prof_stats(bounds,n,total,max_rows,false,s);
        const uint64_t b=uint64_t(quant::row_bytes(type,nc))*nr*st.act_exp+kernels::native_q8_1_bytes(int(nc),int(total))+4ULL*st.act_rows*nr;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,b,2ULL*st.act_rows*nr*nc});
    }
    qrun(std::string("poly_mul_")+quant_name(type),a,s,{uint32_t(nr),uint32_t(flat?total:(opt?max_rows:total)),uint32_t(flat?1:n)});
}
}
namespace strata::poly {
bool mm_rows_active(int64_t cols) { return metal_detail::mm_rows(cols); }
void swiglu_rows_quantize_q8_1(const float* gate_up, void* q, int n, int rows, void* s) {
    if (rows <= 0 || n <= 0) return;
    kernels::native_q8_1_bytes(n, rows);
    metal_detail::QArgs a;
    a.p[0] = gate_up; a.p[1] = q; a.ni = n; a.rows = rows; a.xstride = 2ULL * uint64_t(n); a.kind = 2;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0))
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize,
                                    8ULL * uint64_t(n) * rows + kernels::native_q8_1_bytes(n, rows),
                                    4ULL * uint64_t(n) * rows});
    metal_detail::qrun("poly_quantize", a, s, {uint32_t(n / 32), uint32_t(rows), 1});
}
}
