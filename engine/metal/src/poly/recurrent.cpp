#include "strata/poly/kernels.hpp"
#include "launch.hpp"
namespace strata::poly {
void gdn_step(float* qkv,float* alpha,float* beta,const float* dt,const float* a,float* state,const float* z,
              const float* norm,float* out,int dim,int heads,int keys,int rows,float eps,void* s,
              float* snap,size_t stride,unsigned snaps) {
    if(dim<=0 || dim>256 || dim%32 || keys<=0 || heads%keys) throw std::invalid_argument("Metal GDN shape");
    if(rows<=0) return;
    struct Args { const void* p[10]; uint64_t stride; int dim,heads,keys,rows; float eps; unsigned snaps; }
        args{{qkv,alpha,beta,dt,a,state,z,norm,out,snap},stride,dim,heads,keys,rows,eps,snaps};
    static_assert(sizeof(Args)==112);
    static const auto source=metal_detail::read_source(STRATA_POLY_RECURRENT_SOURCE);
    auto run=[&](const char* kernel,uint32_t groups,uint32_t threads=32) {
        metal_detail::dispatch("poly_recurrent",source,kernel,args,s,{groups,1,1},threads);
    };
    const bool prof=__builtin_expect(gpu::metal::prof_level()>0,0);
    if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,4ULL*uint64_t(rows)*keys*dim*3ULL,4ULL*uint64_t(rows)*keys*dim});
    run("poly_gdn_norm",rows*keys);
    if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,16ULL*uint64_t(rows)*heads,8ULL*uint64_t(rows)*heads});
    run("poly_gdn_gates",(rows*heads+31)/32);
    // a prompt batch: a lane to each state column and SIMD groups to its rows (poly_gdn_scan); a few rows: a SIMD
    // group to each column
    if(prof) {
        const uint64_t b=4ULL*(uint64_t(heads)*dim*dim*2ULL+uint64_t(rows)*(2ULL*keys*dim+2ULL*heads*dim));
        const uint64_t fl=6ULL*uint64_t(rows)*heads*dim*dim;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan,b,fl});
    }
    if(rows>=8 && dim==128) run("poly_gdn_scan_128",heads*dim/32,128);
    else if(rows>=8 && dim==64) run("poly_gdn_scan_64",heads*dim/32,64);
    else run("poly_gdn_state",heads*dim);
    if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,12ULL*uint64_t(rows)*heads*dim,4ULL*uint64_t(rows)*heads*dim});
    run("poly_gdn_out",rows*heads);
}
}
