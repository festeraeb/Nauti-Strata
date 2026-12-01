// attend_batch(): a prompt batch's attention on the matrix units (Metal 4's matmul2d).  Loads K and V directly
// from fp16 or q8_0 caches (with ring wrapping) into a reused threadgroup tile, grouping up to 4 GQA query heads
// per KV head for D=64/128 (G=1 for D=256).  Zero kv16 copy.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Args {   // attention.metal's
    device void* p[10]; long pos;
    int dim,heads,kv,rows,window,ring,whole,stride,rot,sections,kind;
    float scale,eps;
};
constant constexpr int QB=16,KC=32;

template<int D,bool IS_Q8>
inline void load_kv_tile(device const void* raw,device const void* codes,device const void* scales,
                         threadgroup half* kv,long c0,int nc,int nkv,int kh,int ring,uint tid,int nth) {
    constexpr int D4=D/4;
    for(int it=int(tid);it<KC*D4;it+=nth) {
        const int c=it/D4,d=(it%D4)*4;
        threadgroup half4* dst=reinterpret_cast<threadgroup half4*>(kv+it*4);
        if(c>=nc) { *dst=half4(0.0h); continue; }
        const long pos_k=c0+long(c);
        const long cell=ring>0?pos_k%ring:pos_k;
        const ulong at=(ulong(cell)*nkv+kh)*D+d;
        if(IS_Q8) {
            const float sc=float(static_cast<device const half*>(scales)[at>>5]);
            const char4 q4=*reinterpret_cast<device const char4*>(static_cast<device const char*>(codes)+at);
            *dst=half4(float4(q4)*sc);
        } else {
            *dst=*reinterpret_cast<device const half4*>(static_cast<device const half*>(raw)+at);
        }
    }
}

template<int D,int G,bool IS_Q8>
kernel void poly_flash_g(constant Args& a [[buffer(0)]],uint2 tg [[threadgroup_position_in_grid]],
                         ushort tid [[thread_index_in_threadgroup]],ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NTH=G*32;
    constexpr int RAW_BYTES=(KC*D*2)>(G*QB*KC*4)?(KC*D*2):(G*QB*KC*4);
    threadgroup half qs[G*QB*D];
    threadgroup uint32_t raw[RAW_BYTES/4];
    threadgroup half p[G*QB*KC];
    threadgroup float fac[G*QB],lsum[G*QB],mrun[G*QB];
    threadgroup half* kv=reinterpret_cast<threadgroup half*>(raw);
    threadgroup float* sp=reinterpret_cast<threadgroup float*>(raw);

    const int per=a.heads/a.kv,n_gqa=(per+G-1)/G;
    const int kh=int(tg.x)/n_gqa,gt=int(tg.x)%n_gqa,hp0=gt*G,nh_tile=min(G,per-hp0);
    const int t0=int(tg.y)*QB,n=min(QB,a.rows-t0);
    const bool active_sg=int(sg)<nh_tile;
    const int h_sg=kh*per+hp0+int(sg);
    const long start=a.pos,last=a.whole?start+a.rows-1:start+t0+n-1;
    const long first=a.window>0?max(0L,start+t0-a.window+1):0;

    device const float* q=static_cast<device const float*>(a.p[0]);
    for(int i=int(tid);i<G*QB*D;i+=NTH) {
        const int g_loc=i/(QB*D),rem=i%(QB*D),r=rem/D,d=rem%D;
        qs[i]=(g_loc<nh_tile && r<n)?half(q[(ulong(t0+r)*a.heads+(kh*per+hp0+g_loc))*D+d]):half(0.0h);
    }
    for(int i=int(tid);i<G*QB;i+=NTH) { mrun[i]=-INFINITY;lsum[i]=0.0f;fac[i]=0.0f; }

    constexpr auto dS=matmul2d_descriptor(QB,KC,32,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dO=matmul2d_descriptor(QB,64,32,false,false,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS,execution_simdgroup> opS;
    matmul2d<dO,execution_simdgroup> opO;

    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> tQ_sg(qs+int(sg)*QB*D,dextents<int32_t,2>(D,QB));
    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> tP_sg(p+int(sg)*QB*KC,dextents<int32_t,2>(KC,QB));
    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> tKV(kv,dextents<int32_t,2>(D,KC));

    auto tPh=tP_sg.template slice<32,QB>(0,0);
    auto rv0=tKV.template slice<64,32>(0,0);
    using PType=__tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>;
    using VType=__tensor_ops_detail::__remove_addrspace_t<decltype(rv0)>;
    auto acc=opO.template get_destination_cooperative_tensor<PType,VType,float>();
    auto tot0=opO.template get_destination_cooperative_tensor<PType,VType,float>();
    auto tot1=opO.template get_destination_cooperative_tensor<PType,VType,float>();
    auto tot2=opO.template get_destination_cooperative_tensor<PType,VType,float>();
    auto tot3=opO.template get_destination_cooperative_tensor<PType,VType,float>();
    for(uint16_t i=0;i<tot0.get_capacity();++i) if(tot0.is_valid_element(i)) tot0[i]=0.0f;
    if(D>=128) for(uint16_t i=0;i<tot1.get_capacity();++i) if(tot1.is_valid_element(i)) tot1[i]=0.0f;
    if(D>=256) {
        for(uint16_t i=0;i<tot2.get_capacity();++i) if(tot2.is_valid_element(i)) tot2[i]=0.0f;
        for(uint16_t i=0;i<tot3.get_capacity();++i) if(tot3.is_valid_element(i)) tot3[i]=0.0f;
    }

    auto tA0=tQ_sg.template slice<32,QB>(0,0);
    auto tB0=tKV.template slice<32,KC>(0,0);
    using AType=__tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>;
    using KType=__tensor_ops_detail::__remove_addrspace_t<decltype(tB0)>;
    auto s=opS.template get_destination_cooperative_tensor<AType,KType,float>();

    constexpr int TPR=32/QB,KPT=KC/TPR;
    const int r=int(lane)/TPR,j=int(lane)%TPR,k1=j*KPT;
    const long own=start+t0+r,lo=a.window>0?max(0L,own-a.window+1):0,hi=a.whole?start+a.rows-1:own;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for(long c0=first;c0<=last;c0+=KC) {
        const int nc=int(min(long(KC),last-c0+1));
        load_kv_tile<D,IS_Q8>(a.p[1],a.p[5],a.p[6],kv,c0,nc,a.kv,kh,a.ring,tid,NTH);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if(active_sg) {
            for(uint16_t i=0;i<s.get_capacity();++i) if(s.is_valid_element(i)) s[i]=0.0f;
            for(int k0=0;k0<D;k0+=32) {
                auto tA=tQ_sg.template slice<32,QB>(k0,0);
                auto tB=tKV.template slice<32,KC>(k0,0);
                opS.run(tA,tB,s);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if(active_sg) {
            tensor<threadgroup float,dextents<int32_t,2>,tensor_inline> tS(sp+int(sg)*QB*KC,dextents<int32_t,2>(KC,QB));
            s.store(tS);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const int sg_off=int(sg)*QB,sp_base=int(sg)*QB*KC+r*KC;
            int c1=0,c2=0;
            float m0=0.0f,m=0.0f;
            if(r<n) {
                c1=int(clamp(lo-c0,0L,long(nc)));c2=int(clamp(hi-c0+1,0L,long(nc)));
                m0=mrun[sg_off+r];m=m0;
                float vreg[KPT];
                for(int c=max(c1,k1);c<min(c2,k1+KPT);++c) {
                    const float v=sp[sp_base+c]*a.scale;
                    vreg[c-k1]=v;
                    m=max(m,v);
                }
                m=max(m,simd_shuffle_xor(m,1));
                for(int c=k1;c<k1+KPT;++c) {
                    const float e=c>=c1 && c<c2?exp(vreg[c-k1]-m):0.0f;
                    sp[sp_base+c]=e;
                    p[sp_base+c]=half(e);
                }
            } else {
                for(int c=k1;c<k1+KPT;++c) p[sp_base+c]=half(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if(j==0) {
                if(r<n) {
                    const float f=m==-INFINITY?1.0f:exp(m0-m);
                    float l=lsum[sg_off+r]*f;
                    for(int c=c1;c<c2;++c) l+=sp[sp_base+c];
                    mrun[sg_off+r]=m;lsum[sg_off+r]=l;fac[sg_off+r]=f;
                } else fac[sg_off+r]=0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        load_kv_tile<D,IS_Q8>(a.p[2],a.p[7],a.p[8],kv,c0,nc,a.kv,kh,a.ring,tid,NTH);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if(active_sg) {
            const int sg_off=int(sg)*QB;
            for(uint16_t i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) acc[i]=0.0f;
            auto rv_0=tKV.template slice<64,32>(0,0);
            opO.run(tPh,rv_0,acc);
            for(uint16_t i=0;i<acc.get_capacity();++i)
                if(acc.is_valid_element(i)) tot0[i]=fma(tot0[i],fac[sg_off+acc.get_multidimensional_index(i)[1]],acc[i]);
            if(D>=128) {
                for(uint16_t i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) acc[i]=0.0f;
                auto rv_1=tKV.template slice<64,32>(64,0);
                opO.run(tPh,rv_1,acc);
                for(uint16_t i=0;i<acc.get_capacity();++i)
                    if(acc.is_valid_element(i)) tot1[i]=fma(tot1[i],fac[sg_off+acc.get_multidimensional_index(i)[1]],acc[i]);
            }
            if(D>=256) {
                for(uint16_t i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) acc[i]=0.0f;
                auto rv_2=tKV.template slice<64,32>(128,0);
                opO.run(tPh,rv_2,acc);
                for(uint16_t i=0;i<acc.get_capacity();++i)
                    if(acc.is_valid_element(i)) tot2[i]=fma(tot2[i],fac[sg_off+acc.get_multidimensional_index(i)[1]],acc[i]);
                for(uint16_t i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) acc[i]=0.0f;
                auto rv_3=tKV.template slice<64,32>(192,0);
                opO.run(tPh,rv_3,acc);
                for(uint16_t i=0;i<acc.get_capacity();++i)
                    if(acc.is_valid_element(i)) tot3[i]=fma(tot3[i],fac[sg_off+acc.get_multidimensional_index(i)[1]],acc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if(!active_sg) return;
    device float* out=static_cast<device float*>(a.p[3]);
    const int sg_off=int(sg)*QB;
    for(uint16_t i=0;i<tot0.get_capacity();++i)
        if(tot0.is_valid_element(i)) {
            const auto ix=tot0.get_multidimensional_index(i);
            const int rr=ix[1];
            if(rr<n) out[(ulong(t0+rr)*a.heads+h_sg)*D+ix[0]]=tot0[i]/lsum[sg_off+rr];
        }
    if(D>=128) for(uint16_t i=0;i<tot1.get_capacity();++i)
        if(tot1.is_valid_element(i)) {
            const auto ix=tot1.get_multidimensional_index(i);
            const int rr=ix[1];
            if(rr<n) out[(ulong(t0+rr)*a.heads+h_sg)*D+64+ix[0]]=tot1[i]/lsum[sg_off+rr];
        }
    if(D>=256) {
        for(uint16_t i=0;i<tot2.get_capacity();++i)
            if(tot2.is_valid_element(i)) {
                const auto ix=tot2.get_multidimensional_index(i);
                const int rr=ix[1];
                if(rr<n) out[(ulong(t0+rr)*a.heads+h_sg)*D+128+ix[0]]=tot2[i]/lsum[sg_off+rr];
            }
        for(uint16_t i=0;i<tot3.get_capacity();++i)
            if(tot3.is_valid_element(i)) {
                const auto ix=tot3.get_multidimensional_index(i);
                const int rr=ix[1];
                if(rr<n) out[(ulong(t0+rr)*a.heads+h_sg)*D+192+ix[0]]=tot3[i]/lsum[sg_off+rr];
            }
    }
}

#define PFLASH(D,G,Q8) template [[host_name("poly_flash_g_" #D "_" #G "_" #Q8)]] kernel decltype(poly_flash_g<D,G,bool(Q8)>) poly_flash_g<D,G,bool(Q8)>;
#define PFLASH_D(D,G) PFLASH(D,G,0) PFLASH(D,G,1)
PFLASH_D(64,1) PFLASH_D(64,2) PFLASH_D(64,3) PFLASH_D(64,4)
PFLASH_D(128,1) PFLASH_D(128,2) PFLASH_D(128,3) PFLASH_D(128,4)
PFLASH_D(256,1)
