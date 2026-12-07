#include "strata/poly/kernels.hpp"
#include "launch.hpp"
#include <algorithm>
namespace strata::poly {
namespace {
struct Args {
    const void* p[10]{};
    int64_t pos=0;
    int dim=0,heads=0,kv=0,rows=0,window=0,ring=0,whole=0,stride=0,rot=0,sections=1,kind=0;
    float scale=0,eps=0;
};
static_assert(sizeof(Args)==144);
void run(const char* name,const Args& a,void* stream,gpu::metal::Grid groups,gpu::metal::Resources res={},uint32_t threads=32,size_t shared=0) {
    static const auto source=metal_detail::read_source(STRATA_POLY_ATTENTION_SOURCE);
    metal_detail::dispatch("poly_attention",source,name,a,stream,groups,threads,res,shared);
}
void store(const float* x,void* cache,void* scales,int n,int64_t pos,const long long* at,int rows,int ring,int kind,void* s) {
    if(n<=0 || rows<=0) return;
    if(kind && n%32) throw std::invalid_argument("Q8 KV rows must be a multiple of 32");
    Args a; a.p[0]=x;a.p[1]=cache;a.p[2]=scales;a.p[3]=at;a.dim=n;a.pos=pos;a.rows=rows;a.ring=ring;a.kind=kind;
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t out_b=kind?(uint64_t(n/32)*34ULL*rows):(2ULL*uint64_t(n)*rows);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::KvCopy,4ULL*uint64_t(n)*rows+out_b,0});
    }
    const gpu::metal::Access modes[4]={gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::W,gpu::metal::Access::R};
    const size_t sizes[4]={4ULL*size_t(n)*size_t(rows),0,0,at?16ULL*size_t(rows):0};
    run("poly_store",a,s,{uint32_t((uint64_t(n)*rows+31)/32),1,1},{a.p,4,true,nullptr,modes,sizes});
}
}
void head_norm_rope(const float* x,int stride,const float* w,float* y,int dim,int heads,int rot,float theta,
                    int64_t pos,int rows,float eps,void* s,const float* freq,const int32_t* axes,int sections,const long long* at) {
    if(dim<=0 || dim>1024 || rot<0 || rot>dim || rot%2 || sections<=0) throw std::invalid_argument("Metal head norm/rope shape");
    Args a; a.p[0]=x;a.p[1]=w;a.p[2]=y;a.p[3]=freq;a.p[4]=axes;a.p[5]=at;
    a.dim=dim;a.stride=stride;a.heads=heads;a.rot=rot;a.scale=theta;a.pos=pos;a.rows=rows;a.eps=eps;a.sections=sections;
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t elems=uint64_t(dim)*heads*rows;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,8ULL*elems,4ULL*elems});
    }
    const size_t row_floats=stride?size_t(stride):size_t(heads)*size_t(dim);
    const size_t x_b=rows>1?4ULL*((size_t(rows-1)*row_floats)+size_t(heads)*size_t(dim)):4ULL*size_t(heads)*size_t(dim);
    const size_t y_b=4ULL*size_t(rows)*size_t(heads)*size_t(dim);
    const gpu::metal::Access modes[6]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                       gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R};
    const size_t sizes[6]={x_b,4ULL*size_t(dim),y_b,0,0,at?16ULL*size_t(rows):0};
    run("poly_rope",a,s,{uint32_t(rows*heads),1,1},{a.p,6,true,nullptr,modes,sizes});
}
void store_f16(const float* x,uint16_t* cache,int n,int64_t pos,int rows,void* s) { store(x,cache,nullptr,n,pos,nullptr,rows,0,0,s); }
void store_f16_at(const float* x,uint16_t* cache,int n,const long long* at,int rows,int ring,void* s) { store(x,cache,nullptr,n,0,at,rows,ring,0,s); }
// The Metal kernels read a q8 cache's rows back to back (Kvq8::rs 0 or n); Qwen35 interleaves its layers on CUDA only.
void store_q8(const float* x,int8_t* codes,uint16_t* scales,int n,int64_t pos,int rows,void* s,size_t rs) {
    if(rs && rs!=size_t(n)) throw std::invalid_argument("Metal q8 cache rows are n codes apart");
    store(x,codes,scales,n,pos,nullptr,rows,0,1,s);
}
void store_q8_at(const float* x,int8_t* codes,uint16_t* scales,int n,const long long* at,int rows,int ring,void* s,size_t rs) {
    if(rs && rs!=size_t(n)) throw std::invalid_argument("Metal q8 cache rows are n codes apart");
    store(x,codes,scales,n,0,at,rows,ring,1,s);
}
void store_q4(const float* x,block_q4_0* out,int n,int64_t pos,int rows,void* s) {
    if(n<=0 || rows<=0) return;
    if(n%32) throw std::invalid_argument("Q4 KV rows must be a multiple of 32");
    Args a; a.p[0]=x;a.p[1]=out;a.dim=n;a.pos=pos;a.rows=rows;
    const size_t nb=size_t(n)/32;
    if(__builtin_expect(gpu::metal::prof_level()>0,0))
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::KvCopy,4ULL*uint64_t(n)*rows+18ULL*uint64_t(nb)*rows,0});
    const gpu::metal::Access modes[2]={gpu::metal::Access::R,gpu::metal::Access::W};
    const size_t sizes[2]={4ULL*size_t(n)*size_t(rows),0ULL};
    run("poly_store_q4",a,s,{uint32_t((nb*size_t(rows)+255)/256),1,1},{a.p,2,true,nullptr,modes,sizes},256);
}
void store_q4_at(const float* x,block_q4_0* out,int n,const long long* at,int rows,int ring,void* s) {
    if(n<=0 || rows<=0) return;
    if(n%32) throw std::invalid_argument("Q4 KV rows must be a multiple of 32");
    Args a; a.p[0]=x;a.p[1]=out;a.p[3]=at;a.dim=n;a.rows=rows;a.ring=ring;
    const size_t nb=size_t(n)/32;
    if(__builtin_expect(gpu::metal::prof_level()>0,0))
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::KvCopy,4ULL*uint64_t(n)*rows+18ULL*uint64_t(nb)*rows,0});
    const gpu::metal::Access modes[4]={gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::R,gpu::metal::Access::R};
    const size_t sizes[4]={4ULL*size_t(n)*size_t(rows),0ULL,0ULL,at?8ULL:0ULL};
    run("poly_store_q4",a,s,{uint32_t((nb*size_t(rows)+255)/256),1,1},{a.p,4,true,nullptr,modes,sizes},256);
}
void dequant_q4_to_q8(const block_q4_0* in,int8_t* codes,uint16_t* scales,int n,int rows,void* s,const long long* at) {
    if(n<=0 || rows<=0) return;
    if(n%32) throw std::invalid_argument("Q4 KV rows must be a multiple of 32");
    Args a; a.p[0]=in;a.p[1]=codes;a.p[2]=scales;a.p[3]=at;a.dim=n;a.rows=rows;
    const size_t nb=size_t(n)/32;
    if(__builtin_expect(gpu::metal::prof_level()>0,0))
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::KvCopy,18ULL*uint64_t(nb)*rows+uint64_t(n)*rows+2ULL*uint64_t(nb)*rows,0});
    const gpu::metal::Access modes[4]={gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::W,gpu::metal::Access::R};
    const size_t sizes[4]={0ULL,0ULL,0ULL,at?8ULL:0ULL};
    run("poly_dequant_q4_to_q8",a,s,{uint32_t((nb*size_t(rows)+255)/256),1,1},{a.p,4,true,nullptr,modes,sizes},256);
}
void merge_attn_piece(float* acc_out,float* acc_ml,const float* piece_out,const float* piece_ml,int rows,int heads,int dim,void* s) {
    if(rows<=0 || heads<=0 || dim<=0) return;
    Args a; a.p[0]=acc_out;a.p[1]=acc_ml;a.p[2]=piece_out;a.p[3]=piece_ml;a.dim=dim;a.heads=heads;a.rows=rows;
    const size_t row_cnt=size_t(rows)*size_t(heads);
    const gpu::metal::Access modes[4]={gpu::metal::Access::RW,gpu::metal::Access::RW,gpu::metal::Access::R,gpu::metal::Access::R};
    const size_t sizes[4]={4ULL*row_cnt*size_t(dim),8ULL*row_cnt,4ULL*row_cnt*size_t(dim),8ULL*row_cnt};
    const uint32_t th=uint32_t(std::clamp((dim+31)/32*32,32,256));
    run("poly_merge_attn_piece",a,s,{uint32_t(row_cnt),1,1},{a.p,4,true,nullptr,modes,sizes},th);
}
void attend(const float* q,const uint16_t* k,const uint16_t* v,int64_t pos,int rows,float*,int,float* out,
            int dim,int heads,int kv,float scale,void* s,int window,int ring,bool whole,const long long* at,int room,size_t,
            Kvq8 kq,Kvq8 vq,const float* sinks,size_t,float* ml_out) {
    if(dim<=0 || dim>1024 || dim%4 || kv<=0 || heads%kv) throw std::invalid_argument("Metal attention shape");
    if(ml_out) throw std::invalid_argument("Metal attention has no streamed pieces (--kv-resident)");
    if((kq.rs && kq.rs!=size_t(kv)*dim) || (vq.rs && vq.rs!=size_t(kv)*dim))
        throw std::invalid_argument("Metal q8 cache rows are kv_heads * dim codes apart");
    if(sinks) throw std::invalid_argument("Metal attention has no attention sinks (Flint)");
    if(rows<=0) return;
    Args a;a.p[0]=q;a.p[1]=k;a.p[2]=v;a.p[3]=out;a.p[4]=at;
    a.p[5]=kq.codes;a.p[6]=kq.scales;a.p[7]=vq.codes;a.p[8]=vq.scales;
    a.dim=dim;a.heads=heads;a.kv=kv;a.pos=pos;a.rows=rows;a.scale=scale;a.window=window;a.ring=ring;a.whole=whole;
    // The keys a token of the call reads: up to its own, within the window.  A recorded launch reads its position on
    // the card and serves the contexts up to `room` rows: it is sized for the middle of them.  Without splits, a SIMD
    // group to each 128 of them or more, up to 16 (512 threads) and 16 KiB of threadgroup memory for the merge (16
    // for a head of 256, 8 for 512, 4 for 1024).  A prompt batch's rows give the card threadgroups enough: one SIMD
    // group each.
    int64_t keys=at?std::max<int64_t>(room/2,rows):pos+rows;
    if(window>0) keys=std::min<int64_t>(keys,int64_t(window)+rows);
    // A token's keys among up to 32 threadgroups of 4 SIMD groups, about 16 keys a group, when there are 64 or
    // more: a SIMD group walks keys slowly (poly_attention), and a head and token was one threadgroup on a GPU of
    // 80 cores.  The runs meet in a scratch of its own (never freed: recorded launches keep its address).
    static void* scratch=nullptr;
    static bool tried=false;
    constexpr size_t kSplitFloats=size_t(4)<<20;
    int splits=1;
    if(rows<32 && keys>=64) {
        if(!tried) { tried=true; if(gpu::malloc_device_raw(&scratch,kSplitFloats*4)!=gpu::kSuccess) scratch=nullptr; }
        if(scratch) {
            splits=int(std::min<int64_t>((keys+127)/128,32));
            splits=int(std::min<size_t>(size_t(splits),kSplitFloats/(size_t(rows)*heads*(dim+2))));
        }
    }
    const int per=heads/kv,g_max=(dim<=128)?4:1;
    const char* kname=(dim<=128)?"poly_attention_128":((dim<=256)?"poly_attention_256":"poly_attention");
    const int nh_tile=std::min(per,g_max),n_gqa=(per+g_max-1)/g_max;
    int groups=1;
    if(splits>1) groups=4;
    else while(rows<32 && groups<16 && keys>=int64_t(groups)*256 && size_t(groups)*size_t(nh_tile)*2*(dim+2)*4<=16640) groups*=2;
    const size_t shared=(size_t(groups)*size_t(nh_tile)*(dim+2)*4+15)/16*16;
    if(splits>1) { a.stride=splits;a.p[9]=scratch; }
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t kv_bytes=kq.codes?(uint64_t(keys)*kv*(dim+dim/16)*2ULL):(4ULL*uint64_t(keys)*kv*dim);
        const uint64_t b=8ULL*uint64_t(rows)*heads*dim+kv_bytes;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention,b,4ULL*uint64_t(rows)*heads*uint64_t(keys)*dim});
    }
    const size_t q_b=4ULL*size_t(rows)*size_t(heads)*size_t(dim);
    const size_t at_b=at?16ULL*size_t(rows):0ULL;
    const size_t scr_b=splits>1?4ULL*size_t(splits)*size_t(rows)*size_t(heads)*size_t(dim+2):0ULL;
    if(splits>1) {
        const void* refs1[10]={q,k,v,nullptr,at,kq.codes,kq.scales,vq.codes,vq.scales,scratch};
        const gpu::metal::Access m1[10]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                          gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                          gpu::metal::Access::R,gpu::metal::Access::W};
        const size_t s1[10]={q_b,0,0,0,at_b,0,0,0,0,scr_b};
        run(kname,a,s,{uint32_t(kv*n_gqa),uint32_t(rows),uint32_t(splits)},
            {refs1,10,true,nullptr,m1,s1},uint32_t(32*groups),shared);
        const void* refs2[10]={nullptr,nullptr,nullptr,out,nullptr,nullptr,nullptr,nullptr,nullptr,scratch};
        const gpu::metal::Access m2[10]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                          gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                          gpu::metal::Access::R,gpu::metal::Access::R};
        const size_t s2[10]={0,0,0,q_b,0,0,0,0,0,scr_b};
        run("poly_attention_join",a,s,{uint32_t(heads),uint32_t(rows),1},{refs2,10,true,nullptr,m2,s2});
    } else {
        const gpu::metal::Access m1[9]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                         gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                         gpu::metal::Access::R};
        const size_t s1[9]={q_b,0,0,q_b,at_b,0,0,0,0};
        run(kname,a,s,{uint32_t(kv*n_gqa),uint32_t(rows),uint32_t(splits)},
            {a.p,9,true,nullptr,m1,s1},uint32_t(32*groups),shared);
    }
}
size_t attend_split_floats(int,int,int,int) { return 0; } // online softmax has no score workspace
void attend_batch(void*,const float* q,const uint16_t* k,const uint16_t* v,int64_t pos,int rows,float* score,
                  size_t score_n,float*,float* out,int dim,int heads,int kv,float scale,void* s,int window,int ring,
                  bool whole,Kvq8 kq,Kvq8 vq,uint16_t*,uint16_t*,size_t,const float* sinks,float* ml_out,
                  const AttnBias* bias) {
    if(ml_out) throw std::invalid_argument("Metal attention has no streamed pieces (--kv-resident)");
    if(bias) throw std::invalid_argument("Metal attention has no bias by distance (Inkling 2)");
    static const std::string source=metal_detail::read_source(STRATA_POLY_FLASH_SOURCE);
    static const bool ready=[] {
        std::string error;
        return gpu::metal::pipeline("poly_flash",source.c_str(),"poly_flash_g_64_1_0",error)!=nullptr;
    }();
    const bool flash=(dim==64 || dim==128 || dim==256) && !sinks && kv>0 && heads%kv==0 && gpu::metal::optimize() &&
                     ready && (!kq.codes || ((!kq.rs || kq.rs==size_t(kv)*dim) && (!vq.rs || vq.rs==size_t(kv)*dim)));
    if(!flash || rows<=0) {
        attend(q,k,v,pos,rows,score,rows,out,dim,heads,kv,scale,s,window,ring,whole,nullptr,0,score_n,kq,vq,sinks,0);
        return;
    }
    const int per=heads/kv;
    const int g_tile=(dim==256)?1:std::min(per,4),n_gqa=(per+g_tile-1)/g_tile;
    const bool is_q8=kq.codes!=nullptr;
    Args a;a.p[0]=q;a.p[1]=k;a.p[2]=v;a.p[3]=out;
    a.p[5]=kq.codes;a.p[6]=kq.scales;a.p[7]=vq.codes;a.p[8]=vq.scales;
    a.dim=dim;a.heads=heads;a.kv=kv;a.pos=pos;a.rows=rows;a.scale=scale;a.window=window;a.ring=ring;a.whole=whole;
    const int64_t first=window>0?std::max<int64_t>(0,pos-window+1):0;
    const int64_t keys=pos+rows-first;
    const std::string name="poly_flash_g_"+std::to_string(dim)+"_"+std::to_string(g_tile)+"_"+(is_q8?"1":"0");
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t kv_bytes=is_q8?(2ULL*uint64_t(keys)*kv*(dim+dim/16)):(4ULL*uint64_t(keys)*kv*dim);
        const uint64_t b=8ULL*uint64_t(rows)*heads*dim+kv_bytes;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention,b,4ULL*uint64_t(rows)*heads*uint64_t(keys)*dim});
    }
    const size_t q_b=4ULL*size_t(rows)*size_t(heads)*size_t(dim);
    const gpu::metal::Access mf[9]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                    gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                    gpu::metal::Access::R};
    const size_t sf[9]={q_b,0,0,q_b,0,0,0,0,0};
    metal_detail::dispatch("poly_flash",source,name.c_str(),a,s,{uint32_t(kv*n_gqa),uint32_t((rows+15)/16),1},
                           uint32_t(g_tile*32),{a.p,9,true,nullptr,mf,sf});
}
}
