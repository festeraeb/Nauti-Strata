#include "strata/poly/kernels.hpp"
#include "launch.hpp"
#include <cstdlib>
#include <string>
namespace strata::poly {
namespace {
void gdn_step_impl(float* qkv,float* alpha,float* beta,const float* dt,const float* a,float* state,const float* z,
                   const float* norm,float* out,int dim,int heads,int keys,int rows,float eps,void* s,
                   float* snap,size_t stride,unsigned snaps,bool sigmoid_gate) {
    if(dim<=0 || dim>256 || dim%32 || keys<=0 || heads%keys) throw std::invalid_argument("Metal GDN shape");
    if(rows<=0) return;
    struct Args { const void* p[10]; uint64_t stride; int dim,heads,keys,rows; float eps; unsigned snaps; }
        args{{qkv,alpha,beta,dt,a,state,z,norm,out,snap},stride,dim,heads,keys,rows,eps,snaps};
    static_assert(sizeof(Args)==112);
    static const auto source=metal_detail::read_source(STRATA_POLY_RECURRENT_SOURCE);
    static const std::string dev_name=[] {
        gpu::DeviceProp prop{};
        if(gpu::get_device_properties(&prop,0)==gpu::kSuccess) return std::string(prop.name);
        return std::string();
    }();
    static const char* scan_128=[] {
        if(const char* e=std::getenv("STRATA_METAL_POLY_GDN_TB")) {
            const int tb=std::atoi(e);
            if(tb==8) return "poly_gdn_scan_128_tb8";
            if(tb==4) return "poly_gdn_scan_128_tb4";
            if(tb==16) return "poly_gdn_scan_128";
        }
        if(dev_name=="Apple M5 Ultra") return "poly_gdn_scan_128_tb8";
        return "poly_gdn_scan_128";
    }();
    const size_t qkv_b=4ULL*size_t(rows)*size_t(2*keys+heads)*size_t(dim);
    const size_t gate_b=4ULL*size_t(rows)*size_t(heads);
    const size_t head_b=4ULL*size_t(heads);
    const size_t state_b=4ULL*size_t(heads)*size_t(dim)*size_t(dim);
    const size_t out_b=4ULL*size_t(rows)*size_t(heads)*size_t(dim);
    const size_t norm_b=4ULL*size_t(dim);
    auto run=[&](const char* kernel,uint32_t groups,uint32_t threads,const gpu::metal::Resources& res) {
        metal_detail::dispatch("poly_recurrent",source,kernel,args,s,{groups,1,1},threads,res);
    };
    const bool prof=__builtin_expect(gpu::metal::prof_level()>0,0);
    if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,4ULL*uint64_t(rows)*keys*dim*3ULL,4ULL*uint64_t(rows)*keys*dim});
    {
        const void* r[1]={qkv};
        const gpu::metal::Access m[1]={gpu::metal::Access::RW};
        const size_t sz[1]={qkv_b};
        run("poly_gdn_norm",rows*keys,32,{r,1,true,nullptr,m,sz});
    }
    if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,16ULL*uint64_t(rows)*heads,8ULL*uint64_t(rows)*heads});
    {
        const void* r[4]={alpha,beta,dt,a};
        const gpu::metal::Access m[4]={gpu::metal::Access::RW,gpu::metal::Access::RW,gpu::metal::Access::R,gpu::metal::Access::R};
        const size_t sz[4]={gate_b,gate_b,head_b,head_b};
        run("poly_gdn_gates",(rows*heads+31)/32,32,{r,4,true,nullptr,m,sz});
    }
    // a prompt batch: a lane to each state column and SIMD groups to its rows (poly_gdn_scan); a few rows: a SIMD
    // group to each column
    if(prof) {
        const uint64_t b=4ULL*(uint64_t(heads)*dim*dim*2ULL+uint64_t(rows)*(2ULL*keys*dim+2ULL*heads*dim));
        const uint64_t fl=6ULL*uint64_t(rows)*heads*dim*dim;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan,b,fl});
    }
    {
        const void* r[6]={qkv,alpha,beta,state,out,snap};
        const gpu::metal::Access m[6]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                       gpu::metal::Access::RW,gpu::metal::Access::W,gpu::metal::Access::W};
        const size_t sz[6]={qkv_b,gate_b,gate_b,state_b,out_b,0};
        const gpu::metal::Resources scan_res{r,snap?6u:5u,true,nullptr,m,sz};
        if(rows>=8 && dim==128) run(scan_128,heads*dim/32,128,scan_res);
        else if(rows>=8 && dim==64) run("poly_gdn_scan_64",heads*dim/32,64,scan_res);
        else run("poly_gdn_state",heads*dim,32,scan_res);
    }
    if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,12ULL*uint64_t(rows)*heads*dim,4ULL*uint64_t(rows)*heads*dim});
    {
        const void* r[3]={z,norm,out};
        const gpu::metal::Access m[3]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::RW};
        const size_t sz[3]={out_b,norm_b,out_b};
        run(sigmoid_gate?"poly_gdn_out_sigmoid":"poly_gdn_out",rows*heads,32,{r,3,true,nullptr,m,sz});
    }
}
}
void gdn_step(float* qkv,float* alpha,float* beta,const float* dt,const float* a,float* state,const float* z,
              const float* norm,float* out,int dim,int heads,int keys,int rows,float eps,void* s,
              float* snap,size_t stride,unsigned snaps) {
    gdn_step_impl(qkv,alpha,beta,dt,a,state,z,norm,out,dim,heads,keys,rows,eps,s,snap,stride,snaps,false);
}
void gdn_step_sigmoid(float* qkv,float* alpha,float* beta,const float* dt,const float* a,float* state,const float* z,
                      const float* norm,float* out,int dim,int heads,int keys,int rows,float eps,void* s,
                      float* snap,size_t stride,unsigned snaps) {
    gdn_step_impl(qkv,alpha,beta,dt,a,state,z,norm,out,dim,heads,keys,rows,eps,s,snap,stride,snaps,true);
}
void gdn_step_seqs_sigmoid(float* qkv,float* alpha,float* beta,const float* dt,const float* a,const SeqStates& seqs,
                           const float* z,const float* norm,float* out,int dim,int heads,int keys,int rows,
                           float eps,void* s) {
    if(seqs.n<1 || seqs.n>SeqStates::kMax) throw std::invalid_argument("gdn_step_seqs_sigmoid: 1 to 32 sequences");
    if(rows<=0) return;
    const size_t row_n=size_t(2*keys+heads)*size_t(dim),inner=size_t(heads)*size_t(dim);
    for(int k=0;k<seqs.n;++k) {
        const size_t f=size_t(seqs.first[k]);
        gdn_step_impl(qkv+f*row_n,alpha+f*size_t(heads),beta+f*size_t(heads),dt,a,seqs.state[k],z+f*inner,norm,
                      out+f*inner,dim,heads,keys,seqs.rows[k],eps,s,seqs.snap[k],0,seqs.snap[k]?1u:0u,true);
    }
}
}
