#include "test_utils.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "mmq.hpp"
#include "../src/poly/quantized.hpp"
#include "ggml.h"
#include "strata/gpu/metal.hpp"
#include <cstring>
#include <memory>
#include <tuple>
namespace k=strata::kernels;
namespace p=strata::poly;
// The rows' values as Mmq::mul() saw them: q8_1 decoded, or fp16 on the matrix-unit path
std::vector<float> mmq_rows(Buffer& q,const std::vector<float>& x,int ni,int rows){
    std::vector<float> v(x.size());
    if(p::metal_detail::mm_rows(ni)){for(size_t i=0;i<x.size();++i)v[i]=float(_Float16(x[i]));return v;}
    auto qb=q.read<unsigned char>(k::native_q8_1_bytes(ni,rows));
    for(size_t i=0;i<x.size();++i){_Float16 d;std::memcpy(&d,qb.data()+(i/32)*36,2);v[i]=float(d)*reinterpret_cast<int8_t*>(qb.data())[(i/32)*36+4+i%32];}
    return v;
}
int main(){
    int bad=0;g::Stream stream;ck(g::stream_create(&stream));
    const int ni=256,no=5,rows=3,matrices=2;auto wf=values(matrices*no*ni),x=values(rows*ni,.8f);std::vector<float> importance(ni,1);
    Buffer dx(x),q(p::Mmq::q8_bytes(rows,ni)),y(rows*no*4);k::native_quantize_q8_1(dx.as(),q.ptr,ni,rows,stream);ck(g::stream_synchronize(stream));
    auto qb=q.read<unsigned char>(k::native_q8_1_bytes(ni,rows));std::vector<float> xq(x.size());
    for(size_t i=0;i<x.size();++i){_Float16 d;std::memcpy(&d,qb.data()+(i/32)*36,2);xq[i]=float(d)*reinterpret_cast<int8_t*>(qb.data())[(i/32)*36+4+i%32];}
    // (optimized, matrix units): plain, the compact dispatch of poly_mul, and mm.metal where matmul2d compiles
    for(auto [optimized,units]:{std::pair{false,false},{true,false},{true,true}}) { g::metal::set_optimize(optimized);p::metal_detail::allow_mm_rows(units);
    for(int type:{2,3,6,7,8,10,11,12,13,14,16,17,18,19,20,21,22,23,29,39,42}){
        auto t=ggml_type(type);ggml_quantize_init(t);size_t size=k::native_mmvq_weight_bytes(type,ni,no);
        std::vector<unsigned char> weights(size*matrices);
        ggml_quantize_chunk(t,wf.data(),weights.data(),0,matrices*no,ni,importance.data());
        auto traits=ggml_get_type_traits(t);std::vector<float> dwf(wf.size());traits->to_float(weights.data(),dwf.data(),dwf.size());
        Buffer dw(weights.size());dw.put(weights.data(),weights.size());
        // the products of rows of `in` (the inputs' values as read) with matrices experts[r], into rows outputs[r]
        auto product=[&](const std::vector<float>& in,bool half_weights,const std::vector<int>& experts,const std::vector<int>& inputs,const std::vector<int>& outputs){
            std::vector<float> ref(rows*no);
            for(int r=0;r<rows;++r)for(int o=0;o<no;++o){double sum=0;for(int i=0;i<ni;++i){float w=dwf[(experts[r]*no+o)*ni+i];sum+=double(half_weights?float(_Float16(w)):w)*in[inputs[r]*ni+i];}ref[outputs[r]*no+o]=sum;}return ref;
        };
        auto reference=[&](const std::vector<int>& experts,const std::vector<int>& inputs,const std::vector<int>& outputs){return product(xq,false,experts,inputs,outputs);};
        k::native_mmvq(type,dw.ptr,q.ptr,y.as(),ni,no,rows,stream);ck(g::stream_synchronize(stream));
        bad+=compare(y.read(rows*no),reference({0,0,0},{0,1,2},{0,1,2}),ggml_type_name(t),1e-4f);
        std::vector<const void*> table={dw.ptr,static_cast<unsigned char*>(dw.ptr)+size};std::vector<int32_t> ids={1,0,1};
        Buffer tab(table.size()*sizeof(void*)),di(ids.size()*4);tab.put(table.data(),table.size()*sizeof(void*));di.put(ids.data(),ids.size()*4);
        k::MmvqIds selected{tab.as<const void*>(),di.as<int32_t>(),0,q.ptr,k::native_q8_1_bytes(ni),1,y.as(),no};
        k::native_mmvq_ids(type,selected,rows,ni,no,stream);ck(g::stream_synchronize(stream));
        bad+=compare(y.read(rows*no),reference({1,0,1},{0,1,2},{0,1,2}),"expert ids",1e-4f);
        k::MmvqSlots slots{};
        for(int r=0;r<rows;++r){slots.w[r]=table[ids[r]];slots.x[r]=static_cast<unsigned char*>(q.ptr)+r*k::native_q8_1_bytes(ni);slots.y[r]=y.as()+r*no;}
        k::native_mmvq_slots(type,slots,rows,ni,no,stream);ck(g::stream_synchronize(stream));
        bad+=compare(y.read(rows*no),reference({1,0,1},{0,1,2},{0,1,2}),"expert slots",1e-4f);
        std::vector<int32_t> gather={2,0,1},bounds={0,1,3},scatter={1,2,0};
        Buffer dg(12),db(12),ds(12);dg.put(gather.data(),12);db.put(bounds.data(),12);ds.put(scatter.data(),12);
        p::Mmq mmq;p::Mmq::quantize(dx.as(),dg.as<int32_t>(),q.ptr,type,ni,ni,rows,stream);
        mmq.mul(dw.ptr,type,no,ni,size,matrices,q.ptr,db.as<int32_t>(),ds.as<int32_t>(),rows,2,y.as(),no,stream);ck(g::stream_synchronize(stream));
        // the gathered rows as Mmq::quantize() left them, in gather order
        std::vector<float> gx(x.size());for(int r=0;r<rows;++r)std::memcpy(&gx[r*ni],&x[gather[r]*ni],ni*4);
        const bool units_used=p::metal_detail::mm_rows(ni);
        bad+=compare(y.read(rows*no),product(mmq_rows(q,gx,ni,rows),units_used,{0,1,1},{0,1,2},{1,2,0}),
                     units_used?"batch gather/scatter, matrix units":"batch gather/scatter",1e-4f);
        // Restore the input ordering for the next weight format.
        k::native_quantize_q8_1(dx.as(),q.ptr,ni,rows,stream);
    }
    }
    // Empty first expert and nonzero bounds: the untouched row and columns stay as they were, the global gather and
    // scatter indices hold, and the plain and compact poly_mul agree to the bit.
    for(int type:{12,13,14}) {
        const int ni2=512,no2=7,rows2=5,stride=11;
        auto w=values(2*no2*ni2), x2=values(rows2*ni2);std::vector<float> imp(ni2,1);
        auto ty=ggml_type(type);ggml_quantize_init(ty);
        size_t wb=k::native_mmvq_weight_bytes(type,ni2,no2);
        std::vector<unsigned char> packed(wb*2);ggml_quantize_chunk(ty,w.data(),packed.data(),0,2*no2,ni2,imp.data());
        std::vector<float> dwf(w.size());ggml_get_type_traits(ty)->to_float(packed.data(),dwf.data(),dwf.size());
        Buffer dw(packed.size()),dx2(x2),qx(p::Mmq::q8_bytes(rows2,ni2)),out(rows2*stride*4),bd(12),id(20);
        dw.put(packed.data(),packed.size());int32_t bounds[]={1,1,5},ids[]={3,4,2,1,0};bd.put(bounds,12);id.put(ids,20);
        std::vector<float> old;
        for(auto [optimized,units]:{std::pair{false,false},{true,false},{true,true}}) {
            g::metal::set_optimize(optimized);p::metal_detail::allow_mm_rows(units);
            p::Mmq::quantize(dx2.as(),nullptr,qx.ptr,type,ni2,ni2,rows2,stream);ck(g::memset_async(out.ptr,0,rows2*stride*4,stream));
            p::Mmq mmq;mmq.mul(dw.ptr,type,no2,ni2,wb,2,qx.ptr,bd.as<int32_t>(),id.as<int32_t>(),rows2,4,out.as(),stride,stream);
            ck(g::stream_synchronize(stream));auto got=out.read(rows2*stride);
            const bool units_used=p::metal_detail::mm_rows(ni2);
            auto in=mmq_rows(qx,x2,ni2,rows2);std::vector<float> ref(rows2*stride,0);
            for(int r=bounds[0];r<bounds[2];++r)for(int o=0;o<no2;++o){
                const int e=r<bounds[1]?0:1;double sum=0;
                for(int i=0;i<ni2;++i){float v=dwf[(e*no2+o)*ni2+i];sum+=double(units_used?float(_Float16(v)):v)*in[r*ni2+i];}
                ref[ids[r]*stride+o]=sum;
            }
            bad+=compare(got,ref,units_used?"compact empty/nonzero/stride, matrix units":"compact empty/nonzero/stride",1e-4f);
            if(!units_used){if(!optimized)old=got;else bad+=compare(got,old,"compact against plain",0);}
        }
    }
    // 70 rows for each of two matrices: 64-row tiles, the second one partly empty, and ids that scatter every row
    for(int type:{12,18,23}) {
        const int ni3=512,no3=100,rows3=140;
        auto w=values(2*no3*ni3,.5f),x3=values(rows3*ni3,.7f);std::vector<float> imp(ni3,1);
        auto ty=ggml_type(type);ggml_quantize_init(ty);
        size_t wb=k::native_mmvq_weight_bytes(type,ni3,no3);
        std::vector<unsigned char> packed(wb*2);ggml_quantize_chunk(ty,w.data(),packed.data(),0,2*no3,ni3,imp.data());
        std::vector<float> dwf(w.size());ggml_get_type_traits(ty)->to_float(packed.data(),dwf.data(),dwf.size());
        std::vector<int32_t> bounds={0,70,140},ids(rows3);for(int r=0;r<rows3;++r)ids[r]=(r*37)%rows3;
        Buffer dw(packed.size()),dx3(x3),qx(p::Mmq::q8_bytes(rows3,ni3)),out(rows3*no3*4),bd(12),id(rows3*4);
        dw.put(packed.data(),packed.size());bd.put(bounds.data(),12);id.put(ids.data(),rows3*4);
        for(bool units:{false,true}) {
            g::metal::set_optimize(true);p::metal_detail::allow_mm_rows(units);
            p::Mmq::quantize(dx3.as(),nullptr,qx.ptr,type,ni3,ni3,rows3,stream);
            p::Mmq mmq;mmq.mul(dw.ptr,type,no3,ni3,wb,2,qx.ptr,bd.as<int32_t>(),id.as<int32_t>(),rows3,70,out.as(),no3,stream);
            ck(g::stream_synchronize(stream));auto got=out.read(rows3*no3);
            const bool units_used=p::metal_detail::mm_rows(ni3);
            auto in=mmq_rows(qx,x3,ni3,rows3);std::vector<float> ref(rows3*no3);
            for(int r=0;r<rows3;++r)for(int o=0;o<no3;++o){
                const int e=r<70?0:1;double sum=0;
                for(int i=0;i<ni3;++i){float v=dwf[(e*no3+o)*ni3+i];sum+=double(units_used?float(_Float16(v)):v)*in[r*ni3+i];}
                ref[ids[r]*no3+o]=sum;
            }
            bad+=compare(got,ref,units_used?"70 rows a matrix, matrix units":"70 rows a matrix",1e-4f);
        }
    }
    // A dense call of 200 rows: on the matrix units the matrix goes to fp16 once (poly_dq) and poly_gemm multiplies;
    // 100 outputs, so the last tile of them is partly past the matrix
    for(int type:{2,3,6,7,8,10,11,12,13,14,16,17,18,19,20,21,22,23,29,39,42}) {
        const int ni4=512,no4=100,rows4=200;
        auto w=values(no4*ni4,.5f),x4=values(rows4*ni4,.7f);std::vector<float> imp(ni4,1);
        auto ty=ggml_type(type);ggml_quantize_init(ty);
        size_t wb=k::native_mmvq_weight_bytes(type,ni4,no4);
        std::vector<unsigned char> packed(wb);ggml_quantize_chunk(ty,w.data(),packed.data(),0,no4,ni4,imp.data());
        std::vector<float> dwf(w.size());ggml_get_type_traits(ty)->to_float(packed.data(),dwf.data(),dwf.size());
        Buffer dw(packed.size()),dx4(x4),qx(p::Mmq::q8_bytes(rows4,ni4)),out(rows4*no4*4);
        dw.put(packed.data(),packed.size());
        g::metal::set_optimize(true);p::metal_detail::allow_mm_rows(true);
        p::Mmq::quantize(dx4.as(),nullptr,qx.ptr,type,ni4,ni4,rows4,stream);
        p::Mmq mmq;mmq.mul(dw.ptr,type,no4,ni4,0,1,qx.ptr,nullptr,nullptr,rows4,rows4,out.as(),no4,stream);
        ck(g::stream_synchronize(stream));
        const bool units_used=p::metal_detail::mm_rows(ni4);
        auto in=mmq_rows(qx,x4,ni4,rows4);std::vector<float> ref(rows4*no4);
        for(int r=0;r<rows4;++r)for(int o=0;o<no4;++o){
            double sum=0;
            for(int i=0;i<ni4;++i){float v=dwf[o*ni4+i];sum+=double(units_used?float(_Float16(v)):v)*in[r*ni4+i];}
            ref[r*no4+o]=sum;
        }
        char label[64];std::snprintf(label,sizeof label,"%s dense 200 rows%s",ggml_type_name(ty),units_used?", matrix units":"");
        bad+=compare(out.read(rows4*no4),ref,label,1e-4f);
    }
    // gemm_f32 (a router's fp32 matrix) for a batch: 64 and 100 outputs
    for(int no5:{64,100}) {
        const int ni5=512,rows5=200;
        auto w=values(no5*ni5,.3f),x5=values(rows5*ni5,.9f);
        Buffer dw(w),dx5(x5),out(rows5*no5*4);
        g::metal::set_optimize(true);p::metal_detail::allow_mm_rows(true);
        void* blas=p::blas_create(stream);
        p::gemm_f32(blas,dw.as(),dx5.as(),out.as(),ni5,no5,no5,rows5);ck(g::stream_synchronize(stream));p::blas_destroy(blas);
        std::vector<float> ref(rows5*no5);
        for(int r=0;r<rows5;++r)for(int o=0;o<no5;++o){double sum=0;for(int i=0;i<ni5;++i)sum+=double(w[o*ni5+i])*x5[r*ni5+i];ref[r*no5+o]=sum;}
        char label[64];std::snprintf(label,sizeof label,"gemm_f32 %d outputs",no5);
        bad+=compare(out.read(rows5*no5),ref,label,1e-5f);
    }
    // gemm_bf16 across skinny-N (32, 96 -> 16x32x1, 16x64x2) and wide (256 -> 128x64x4) tiles
    for(int no6:{32,96,256}) {
        const int ni6=256,rows6=200;
        auto wf=values(no6*ni6,.3f),x6=values(rows6*ni6,.5f);
        std::vector<uint16_t> wbf(wf.size());
        auto to_bf=[](float f){ uint32_t u;std::memcpy(&u,&f,4);return uint16_t(u>>16); };
        auto from_bf=[](uint16_t b){ uint32_t u=uint32_t(b)<<16;float f;std::memcpy(&f,&u,4);return f; };
        for(size_t i=0;i<wf.size();++i) wbf[i]=to_bf(wf[i]);
        Buffer dw(wbf.size()*2),dx6(x6),xh(size_t(rows6)*ni6*2),out(size_t(rows6)*no6*4);
        dw.put(wbf.data(),wbf.size()*2);
        g::metal::set_optimize(true);p::metal_detail::allow_mm_rows(true);
        if(!p::gemm_bf16(dw.as<uint16_t>(),dx6.as(),nullptr,xh.ptr,size_t(rows6)*ni6*2,out.as(),ni6,no6,no6,rows6,stream)) {
            std::printf("gemm_bf16 %d outputs skipped (matrix units unavailable)\n",no6);
        } else {
            ck(g::stream_synchronize(stream));
            std::vector<float> ref(size_t(rows6)*no6);
            for(int r=0;r<rows6;++r)for(int o=0;o<no6;++o){
                double sum=0;
                for(int i=0;i<ni6;++i)sum+=double(from_bf(wbf[size_t(o)*ni6+i]))*double(float(_Float16(x6[size_t(r)*ni6+i])));
                ref[size_t(r)*no6+o]=float(sum);
            }
            char label[64];std::snprintf(label,sizeof label,"gemm_bf16 %d outputs",no6);
            bad+=compare(out.read(size_t(rows6)*no6),ref,label,1e-2f);
        }
    }
    // Fused half-output activations (situ_half_rows, swiglu_clamp_half_rows, geglu_half_rows)
    if(p::metal_detail::mm_rows(128)) {
        const int n=128,rows=4;
        auto gu=values(size_t(rows)*2*n,2.f);
        Buffer dgu(gu),oh(size_t(rows)*n*2);
        auto check_h=[&](const char* nm,const std::vector<float>& ref){
            auto got=oh.read<_Float16>(ref.size());
            std::vector<float> gf(ref.size());
            for(size_t i=0;i<ref.size();++i) gf[i]=float(got[i]);
            bad+=compare(gf,ref,nm,2e-3f);
        };
        if(p::situ_half_rows(dgu.as(),oh.ptr,n,rows,4.f,25.f,stream)) {
            ck(g::stream_synchronize(stream));
            std::vector<float> ref(rows*n);
            for(int r=0;r<rows;++r)for(int i=0;i<n;++i){
                float g0=gu[r*2*n+i],u0=gu[r*2*n+n+i];
                float h=4.f*std::tanh(g0/4.f)/(1.f+std::exp(-g0))*(25.f*std::tanh(u0/25.f));
                ref[r*n+i]=float(_Float16(h));
            }
            check_h("situ_half_rows",ref);
        }
        if(p::swiglu_clamp_half_rows(dgu.as(),oh.ptr,n,rows,7.f,stream)) {
            ck(g::stream_synchronize(stream));
            std::vector<float> ref(rows*n);
            for(int r=0;r<rows;++r)for(int i=0;i<n;++i){
                float g0=std::min(gu[r*2*n+i],7.f),u0=std::clamp(gu[r*2*n+n+i],-7.f,7.f);
                ref[r*n+i]=float(_Float16(g0/(1.f+std::exp(-g0))*u0));
            }
            check_h("swiglu_clamp_half_rows",ref);
        }
        if(p::geglu_half_rows(dgu.as(),oh.ptr,n,rows,stream)) {
            ck(g::stream_synchronize(stream));
            std::vector<float> ref(rows*n);
            for(int r=0;r<rows;++r)for(int i=0;i<n;++i){
                float g0=gu[r*2*n+i],u0=gu[r*2*n+n+i];
                ref[r*n+i]=float(_Float16(0.5f*g0*(1.f+std::tanh(0.7978845608028654f*g0*(1.f+0.044715f*g0*g0)))*u0));
            }
            check_h("geglu_half_rows",ref);
        }
    }
    // [P0-3] Indirect-index WaveHazardState RAW barrier regression:
    // indirect reads/writes beyond row `rows` (poly_tohalf, poly_quantize, poly_mm_idx `from`/`ids`)
    // must receive whole-buffer barriers after an upstream subrange write (axpy / Mmq::quantize).
    {
        g::metal::set_optimize(true);
        const int tni=256,tno=64,total_rows=8,sub_rows=2;
        auto t=GGML_TYPE_Q8_0; ggml_quantize_init(t);
        const size_t wbytes=k::native_mmvq_weight_bytes(t,tni,tno);
        auto twf=values(size_t(tno)*tni);
        std::vector<unsigned char> tweights(wbytes);
        std::vector<float> timp(tni,1.f);
        ggml_quantize_chunk(t,twf.data(),tweights.data(),0,tno,tni,timp.data());
        std::vector<float> tdwf(twf.size());
        ggml_get_type_traits(t)->to_float(tweights.data(),tdwf.data(),tdwf.size());
        Buffer tdw(wbytes); tdw.put(tweights.data(),wbytes);
        auto src_row=values(tni,1.5f);
        Buffer dsrc(src_row);
        std::vector<int32_t> g_ids={7,6},b_bounds={0,2},s_ids={7,5};
        Buffer dg(8),db(8),ds(8);
        dg.put(g_ids.data(),8); db.put(b_bounds.data(),8); ds.put(s_ids.data(),8);
        p::Mmq mmq;

        // (a) poly_tohalf (mm_rows=true) & poly_quantize (mm_rows=false) with ids={7,6}, rows=2
        for(bool use_half:{true,false}) {
            p::metal_detail::allow_mm_rows(use_half);
            Buffer dx_zero(size_t(total_rows)*tni*4), qout(size_t(sub_rows)*tni*4);
            std::vector<float> zbuf(size_t(total_rows)*tni,0.f);
            for(int rep=0;rep<4;++rep) {
                dx_zero.put(zbuf.data(),zbuf.size()*4);
                ck(g::begin_capture(stream));
                p::axpy(dsrc.as(),1.f,dx_zero.as()+7*tni,tni,false,stream);
                p::Mmq::quantize(dx_zero.as(),dg.as<int32_t>(),qout.ptr,t,tni,tni,sub_rows,stream);
                g::Graph gr=nullptr; ck(g::end_capture(stream,&gr));
                g::GraphExec ex=nullptr; ck(g::graph_instantiate(&ex,gr)); g::graph_destroy(gr);
                ck(g::graph_launch(ex,stream)); ck(g::stream_synchronize(stream));
                ck(g::graph_exec_destroy(ex));
                std::vector<float> got(tni),ref(tni);
                if(use_half) {
                    auto h=qout.read<_Float16>(tni);
                    for(int i=0;i<tni;++i){ got[i]=float(h[i]); ref[i]=float(_Float16(src_row[i])); }
                    bad+=compare(got,ref,"[P0-3] poly_tohalf indirect barrier",1e-4f);
                } else {
                    auto qb_raw=qout.read<unsigned char>(k::native_q8_1_bytes(tni,1));
                    for(int i=0;i<tni;++i){
                        _Float16 d; std::memcpy(&d,qb_raw.data()+(i/32)*36,2);
                        got[i]=float(d)*reinterpret_cast<int8_t*>(qb_raw.data())[(i/32)*36+4+i%32];
                        ref[i]=src_row[i];
                    }
                    bad+=compare(got,ref,"[P0-3] poly_quantize indirect barrier",2e-2f);
                }
            }
        }

        // (b) poly_mm_idx `from` RAW + `ids` scatter RAW barrier beyond row `sub_rows`
        p::metal_detail::allow_mm_rows(true);
        if(p::metal_detail::mm_rows(tni)) {
            Buffer qh(size_t(total_rows)*tni*2),ty(size_t(total_rows)*tno*4),out_chk(size_t(tno)*4);
            std::vector<uint16_t> z_h(size_t(total_rows)*tni,0);
            std::vector<float> z_y(size_t(total_rows)*tno,0.f);
            std::vector<float> ref_y(tno);
            for(int o=0;o<tno;++o){
                double sum=0;
                for(int i=0;i<tni;++i) sum+=double(float(_Float16(tdwf[size_t(o)*tni+i])))*double(float(_Float16(src_row[i])));
                ref_y[o]=float(sum);
            }
            for(int rep=0;rep<4;++rep) {
                qh.put(z_h.data(),z_h.size()*2);
                ty.put(z_y.data(),z_y.size()*4);
                ck(g::begin_capture(stream));
                p::Mmq::quantize(dsrc.as(),nullptr,qh.as<_Float16>()+7*tni,t,tni,tni,1,stream);
                mmq.mul(tdw.ptr,t,tno,tni,wbytes,1,qh.ptr,db.as<int32_t>(),ds.as<int32_t>(),
                        sub_rows,sub_rows,ty.as(),tno,stream,dg.as<int32_t>());
                p::axpy(ty.as()+7*tno,1.f,out_chk.as(),tno,false,stream);
                g::Graph gr=nullptr; ck(g::end_capture(stream,&gr));
                g::GraphExec ex=nullptr; ck(g::graph_instantiate(&ex,gr)); g::graph_destroy(gr);
                ck(g::graph_launch(ex,stream)); ck(g::stream_synchronize(stream));
                ck(g::graph_exec_destroy(ex));
                bad+=compare(out_chk.read(tno),ref_y,"[P0-3] poly_mm_idx from/ids barrier",1e-2f);
            }
        }
    }

    // [P1-6] DqStore GraphExec lifetime across dq_buf growth:
    // capture first Mmq::mul (allocates dq_buf1), grow dq_buf via a larger Mmq::mul,
    // then relaunch the first GraphExec and verify its dequantized weight pointer stays valid.
    p::metal_detail::allow_mm_rows(true);
    if(p::metal_detail::mm_rows(256)) {
        g::metal::set_optimize(true);
        const int r_dq=160,ni1=256,no1=64,ni2=512,no2=512;
        auto t=GGML_TYPE_Q8_0; ggml_quantize_init(t);
        std::vector<float> imp2(ni2,1.f);
        auto wf1=values(size_t(no1)*ni1,0.5f),x_f1=values(size_t(r_dq)*ni1,0.7f);
        auto wf2=values(size_t(no2)*ni2,0.3f),x_f2=values(size_t(r_dq)*ni2,0.4f);
        const size_t wb1=k::native_mmvq_weight_bytes(t,ni1,no1),wb2=k::native_mmvq_weight_bytes(t,ni2,no2);
        std::vector<unsigned char> w1(wb1),w2(wb2);
        ggml_quantize_chunk(t,wf1.data(),w1.data(),0,no1,ni1,imp2.data());
        ggml_quantize_chunk(t,wf2.data(),w2.data(),0,no2,ni2,imp2.data());
        std::vector<float> dwf1(wf1.size());
        ggml_get_type_traits(t)->to_float(w1.data(),dwf1.data(),dwf1.size());
        Buffer dw1(wb1),dw2(wb2),dx1(x_f1),dx2(x_f2),qh1(size_t(r_dq)*ni1*2),qh2(size_t(r_dq)*ni2*2),
               y1(size_t(r_dq)*no1*4),y2(size_t(r_dq)*no2*4);
        dw1.put(w1.data(),wb1); dw2.put(w2.data(),wb2);
        p::Mmq mmq;
        p::Mmq::quantize(dx1.as(),nullptr,qh1.ptr,t,ni1,ni1,r_dq,stream);
        p::Mmq::quantize(dx2.as(),nullptr,qh2.ptr,t,ni2,ni2,r_dq,stream);
        ck(g::stream_synchronize(stream));

        ck(g::begin_capture(stream));
        mmq.mul(dw1.ptr,t,no1,ni1,wb1,1,qh1.ptr,nullptr,nullptr,r_dq,r_dq,y1.as(),no1,stream);
        g::Graph gr=nullptr; ck(g::end_capture(stream,&gr));
        g::GraphExec ex=nullptr; ck(g::graph_instantiate(&ex,gr)); g::graph_destroy(gr);
        ck(g::graph_launch(ex,stream)); ck(g::stream_synchronize(stream));

        // Grow dq_buf from 64*256*2 (32 KiB) to 512*512*2 (512 KiB)
        mmq.mul(dw2.ptr,t,no2,ni2,wb2,1,qh2.ptr,nullptr,nullptr,r_dq,r_dq,y2.as(),no2,stream);
        ck(g::stream_synchronize(stream));

        // Zero y1 and relaunch the first GraphExec (must still read valid retired dq_buf1)
        std::vector<float> z1(size_t(r_dq)*no1,0.f); y1.put(z1.data(),z1.size()*4);
        ck(g::graph_launch(ex,stream)); ck(g::stream_synchronize(stream));
        ck(g::graph_exec_destroy(ex));

        std::vector<float> ref1(size_t(r_dq)*no1);
        for(int r=0;r<r_dq;++r)for(int o=0;o<no1;++o){
            double sum=0;
            for(int i=0;i<ni1;++i) sum+=double(float(_Float16(dwf1[size_t(o)*ni1+i])))*double(float(_Float16(x_f1[size_t(r)*ni1+i])));
            ref1[size_t(r)*no1+o]=float(sum);
        }
        bad+=compare(y1.read(size_t(r_dq)*no1),ref1,"[P1-6] DqStore GraphExec after growth",2e-2f);
    }

    // Grouped MoE indirect matvec (poly_mmvq_ids_group + poly_mul_*_k1g) across all 5 grouped types,
    // exercising group sizes 1, 3, and 9 (> 8 chunking) and both x_every = 1 and x_every = 8.
    {
        g::metal::set_optimize(true);
        const int gni = 512, gno = 256, n_exp = 6, gcount = 32;  // gno * gcount = 8192 -> triggers _k1g
        const int n_tok = 4;
        auto gwf = values(size_t(n_exp) * gno * gni, 0.5f);
        auto gx = values(size_t(gcount) * gni, 0.7f);
        std::vector<float> gimp(gni, 1.f);
        Buffer dgx(gx), gqx(k::native_q8_1_bytes(gni, gcount));
        k::native_quantize_q8_1(dgx.as(), gqx.ptr, gni, gcount, stream);
        ck(g::stream_synchronize(stream));
        // Duplicate pattern: expert 0 appears 9 times (> 8 chunk!), expert 2 appears 3 times, expert 4 appears 1 time, etc.
        std::vector<int32_t> gids = {
            0, 1, 0, 2, 0, 3, 0, 5,
            0, 2, 0, 1, 0, 4, 0, 5,
            0, 3, 2, 1, 3, 5, 1, 3,
            5, 1, 3, 5, 1, 3, 5, 1,
        };
        Buffer dgids(gcount * 4), dgrp(k::kMmvqIdsGroupBytes);
        dgids.put(gids.data(), gcount * 4);
        k::native_mmvq_ids_group(dgids.as<int32_t>(), gcount, dgrp.ptr, stream);

        for (int gtype : {12, 17, 18, 22, 40}) {  // q4_K, iq2_xs, iq3_xxs, iq2_s, nvfp4
            auto gt = ggml_type(gtype);
            ggml_quantize_init(gt);
            const size_t ebytes = k::native_mmvq_weight_bytes(gtype, gni, gno);
            std::vector<uint8_t> gpacked(ebytes * n_exp);
            ggml_quantize_chunk(gt, gwf.data(), gpacked.data(), 0, n_exp * gno, gni, gimp.data());
            Buffer dgw(gpacked.size());
            dgw.put(gpacked.data(), gpacked.size());
            std::vector<const void*> gtab(n_exp);
            for (int e = 0; e < n_exp; ++e) gtab[e] = static_cast<uint8_t*>(dgw.ptr) + size_t(e) * ebytes;
            Buffer dgtab(n_exp * sizeof(void*));
            dgtab.put(gtab.data(), n_exp * sizeof(void*));
            Buffer gy_ung(size_t(gcount) * gno * 4), gy_grp(size_t(gcount) * gno * 4);
            for (int every : {1, 8}) {
                k::MmvqIds a_ung{dgtab.as<const void*>(), dgids.as<int32_t>(), 0, gqx.ptr,
                                 k::native_q8_1_bytes(gni), every, gy_ung.as(), gno};
                k::MmvqIds a_grp = a_ung;
                a_grp.y = gy_grp.as();
                a_grp.group_buf = dgrp.ptr;
                a_grp.group_ready = true;
                k::native_mmvq_ids(gtype, a_ung, gcount, gni, gno, stream);
                k::native_mmvq_ids(gtype, a_grp, gcount, gni, gno, stream);
                ck(g::stream_synchronize(stream));
                char glbl[96];
                std::snprintf(glbl, sizeof(glbl), "native_mmvq_ids_group %s every=%d", ggml_type_name(gt), every);
                bad += compare(gy_grp.read(size_t(gcount) * gno), gy_ung.read(size_t(gcount) * gno), glbl, 1e-4f);
            }
        }
        (void) n_tok;
    }

    // Bit-exact simdgroup_half8x8 -> simdgroup_float8x8 MMA & float4 k4 multi-row kernels:
    // exercises k4 (no=256, ni=2048), _mmas (no=512, ni=2048), and _mma (no=2112, ni=256) across Q8_0, Q5_K, Q6_K.
    for (auto [sni, sno] : {std::pair{2048, 256}, std::pair{2048, 512}, std::pair{256, 2112}}) {
        g::metal::set_optimize(true);
        auto swf = values(size_t(sno) * sni, 0.4f);
        auto sx = values(size_t(8) * sni, 0.6f);
        std::vector<float> simp(sni, 1.f);
        Buffer dsx(sx), sqx(k::native_q8_1_bytes(sni, 8));
        k::native_quantize_q8_1(dsx.as(), sqx.ptr, sni, 8, stream);
        ck(g::stream_synchronize(stream));
        auto sqb = sqx.read<uint8_t>(k::native_q8_1_bytes(sni, 8));
        std::vector<float> sxq(sx.size());
        for (size_t i = 0; i < sx.size(); ++i) {
            _Float16 d;
            std::memcpy(&d, sqb.data() + (i / 32) * 36, 2);
            sxq[i] = float(d) * reinterpret_cast<int8_t*>(sqb.data())[(i / 32) * 36 + 4 + i % 32];
        }
        for (int stype : {8, 12, 13, 14}) {  // q8_0, q4_K, q5_K, q6_K
            auto st = ggml_type(stype);
            ggml_quantize_init(st);
            const size_t sb = k::native_mmvq_weight_bytes(stype, sni, sno);
            std::vector<uint8_t> spacked(sb);
            ggml_quantize_chunk(st, swf.data(), spacked.data(), 0, sno, sni, simp.data());
            std::vector<float> sdwf(swf.size());
            ggml_get_type_traits(st)->to_float(spacked.data(), sdwf.data(), sdwf.size());
            Buffer dsw(sb);
            dsw.put(spacked.data(), sb);
            for (int r : {1, 2, 4, 7, 8}) {
                Buffer sy(size_t(r) * sno * 4);
                k::native_mmvq(stype, dsw.ptr, sqx.ptr, sy.as(), sni, sno, r, stream);
                ck(g::stream_synchronize(stream));
                std::vector<float> sref(size_t(r) * sno);
                for (int t = 0; t < r; ++t) {
                    for (int o = 0; o < sno; ++o) {
                        double acc = 0.0;
                        for (int i = 0; i < sni; ++i) acc += double(sdwf[size_t(o) * sni + i]) * sxq[size_t(t) * sni + i];
                        sref[size_t(t) * sno + o] = float(acc);
                    }
                }
                char slbl[96];
                std::snprintf(slbl, sizeof(slbl), "mma/k4 mmvq %s %dx%d r=%d", ggml_type_name(st), sno, sni, r);
                bad += compare(sy.read(size_t(r) * sno), sref, slbl, 1e-3f);
            }
        }
    }

    // High-bandwidth Metal GEMV parity: unaligned tail outputs (no = 516, 2052, 2053, 63, 1),
    // rows = 1, 2, 4, 8, kind = 0 / 1 / 9, y_stride guard sentinels across Q5_K, Q6_K, Q4_K,
    // IQ2_XS, IQ2_S, and IQ3_XXS, plus Q8_0 k4/nr=4 grid-size NaN-sentinel regressions.
    {
        g::metal::set_optimize(true);
        p::metal_detail::allow_mm_rows(false);

        // (a) Dense kind=0 (rows=1,2,4,8) & kind=9 native_mmvq_many / native_mmvq_many_rows with unaligned tails
        for (int t : {12, 13, 14}) {
            auto gt = ggml_type(t);
            ggml_quantize_init(gt);
            const int tni = 512;
            std::vector<float> timp(tni, 1.0f);
            auto xs = values(size_t(8) * tni, 0.7f);
            Buffer dxs(xs), qxs(k::native_q8_1_bytes(tni, 8));
            k::native_quantize_q8_1(dxs.as(), qxs.ptr, tni, 8, stream);
            ck(g::stream_synchronize(stream));
            auto qb_raw = qxs.read<uint8_t>(k::native_q8_1_bytes(tni, 8));
            std::vector<float> xqf(xs.size());
            for (size_t i = 0; i < xs.size(); ++i) {
                _Float16 d; std::memcpy(&d, qb_raw.data() + (i / 32) * 36, 2);
                xqf[i] = float(d) * reinterpret_cast<int8_t*>(qb_raw.data())[(i / 32) * 36 + 4 + i % 32];
            }
            for (int tno : {1, 63, 516, 2052, 2053}) {
                auto wf = values(size_t(tno) * tni, 0.4f);
                const size_t wb = k::native_mmvq_weight_bytes(t, tni, tno);
                std::vector<uint8_t> packed(wb);
                ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, tno, tni, timp.data());
                std::vector<float> dwf(wf.size());
                ggml_get_type_traits(gt)->to_float(packed.data(), dwf.data(), dwf.size());
                Buffer dw(wb); dw.put(packed.data(), wb);
                for (int r : {1, 2, 4, 8}) {
                    Buffer dy(size_t(r) * tno * 4);
                    k::native_mmvq(t, dw.ptr, qxs.ptr, dy.as(), tni, tno, r, stream);
                    ck(g::stream_synchronize(stream));
                    std::vector<float> ref(size_t(r) * tno);
                    for (int rr = 0; rr < r; ++rr)
                        for (int o = 0; o < tno; ++o) {
                            double acc = 0.0;
                            for (int i = 0; i < tni; ++i) acc += double(dwf[size_t(o) * tni + i]) * xqf[size_t(rr) * tni + i];
                            ref[size_t(rr) * tno + o] = float(acc);
                        }
                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "fast tail %s %dx%d r=%d", ggml_type_name(gt), tno, tni, r);
                    bad += compare(dy.read(size_t(r) * tno), ref, lbl, 1e-3f);
                }
            }
            // kind=9 native_mmvq_many (r=1, bit-exact) & native_mmvq_many_rows (r=2,4,8) with unaligned n_out & distinct x
            const int mouts[4] = {2052, 516, 13, 7};
            const int xidx[4] = {0, 1, 0, 2};
            std::vector<std::unique_ptr<Buffer>> mw;
            for (int j = 0; j < 4; ++j) {
                auto wf = values(size_t(mouts[j]) * tni, 0.35f + 0.05f * j);
                const size_t wb = k::native_mmvq_weight_bytes(t, tni, mouts[j]);
                std::vector<uint8_t> packed(wb);
                ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, mouts[j], tni, timp.data());
                mw.push_back(std::make_unique<Buffer>(wb));
                mw.back()->put(packed.data(), wb);
            }
            Buffer qx3(k::native_q8_1_bytes(tni, 3 * 8));
            auto xs3 = values(size_t(3 * 8) * tni, 0.65f);
            Buffer dxs3(xs3);
            k::native_quantize_q8_1(dxs3.as(), qx3.ptr, tni, 3 * 8, stream);
            for (int r : {1, 2, 4, 8}) {
                k::NativeMmvqMany m{};
                m.count = 4;
                std::vector<std::unique_ptr<Buffer>> gy, ry;
                for (int j = 0; j < 4; ++j) {
                    gy.push_back(std::make_unique<Buffer>(size_t(r) * mouts[j] * 4));
                    ry.push_back(std::make_unique<Buffer>(size_t(r) * mouts[j] * 4));
                    m.w[j] = mw[j]->ptr;
                    m.x_q8_1[j] = static_cast<uint8_t*>(qx3.ptr) + size_t(xidx[j]) * k::native_q8_1_bytes(tni, 8);
                    m.y[j] = gy.back()->as();
                    m.n_out[j] = mouts[j];
                    k::native_mmvq(t, m.w[j], m.x_q8_1[j], ry.back()->as(), tni, mouts[j], r, stream);
                }
                if (r == 1) k::native_mmvq_many(t, m, tni, stream);
                else {
                    if (!k::native_mmvq_many_rows_fits(t, m, tni, r)) { ++bad; continue; }
                    k::native_mmvq_many_rows(t, m, tni, r, stream);
                }
                ck(g::stream_synchronize(stream));
                for (int j = 0; j < 4; ++j) {
                    auto got = gy[j]->read(size_t(r) * mouts[j]);
                    auto want = ry[j]->read(size_t(r) * mouts[j]);
                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "fast many %s r=%d m%d(%d)", ggml_type_name(gt), r, j, mouts[j]);
                    bad += compare(got, want, lbl, r == 1 ? 0.0f : 1e-4f);
                }
            }
        }

        // (b) MoE kind=1 (_k1 & _k1g) on unaligned tails (no=516, no=2052) with duplicate experts and y_stride guard columns
        for (auto [mni, mno, mcnt] : {std::tuple{512, 516, 8}, std::tuple{512, 2052, 4}}) {
            const int n_exp = 3;
            const int y_pad = 7;
            const size_t ystride = size_t(mno + y_pad);
            auto mwf = values(size_t(n_exp) * mno * mni, 0.45f);
            auto mx = values(size_t(mcnt) * mni, 0.7f);
            std::vector<float> mimp(mni, 1.0f);
            Buffer dmx(mx), mqx(k::native_q8_1_bytes(mni, mcnt));
            k::native_quantize_q8_1(dmx.as(), mqx.ptr, mni, mcnt, stream);
            ck(g::stream_synchronize(stream));
            auto mqb = mqx.read<uint8_t>(k::native_q8_1_bytes(mni, mcnt));
            std::vector<float> mxq(mx.size());
            for (size_t i = 0; i < mx.size(); ++i) {
                _Float16 d; std::memcpy(&d, mqb.data() + (i / 32) * 36, 2);
                mxq[i] = float(d) * reinterpret_cast<int8_t*>(mqb.data())[(i / 32) * 36 + 4 + i % 32];
            }
            std::vector<int32_t> mids = mcnt == 8 ? std::vector<int32_t>{0, 2, 1, 2, 0, 2, 1, 1}
                                                  : std::vector<int32_t>{0, 1, 2, 0};
            Buffer dmids(mcnt * 4), dmgrp(k::kMmvqIdsGroupBytes);
            dmids.put(mids.data(), mcnt * 4);
            k::native_mmvq_ids_group(dmids.as<int32_t>(), mcnt, dmgrp.ptr, stream);
            constexpr float kGuard = 777.5f;
            std::vector<float> poison(size_t(mcnt) * ystride, kGuard);

            for (int t : {12, 17, 18, 22}) {  // q4_K, iq2_xs, iq3_xxs, iq2_s
                auto gt = ggml_type(t);
                ggml_quantize_init(gt);
                const size_t eb = k::native_mmvq_weight_bytes(t, mni, mno);
                std::vector<uint8_t> packed(eb * n_exp);
                ggml_quantize_chunk(gt, mwf.data(), packed.data(), 0, n_exp * mno, mni, mimp.data());
                std::vector<float> dwf(mwf.size());
                ggml_get_type_traits(gt)->to_float(packed.data(), dwf.data(), dwf.size());
                Buffer dmw(packed.size()); dmw.put(packed.data(), packed.size());
                std::vector<const void*> tab(n_exp);
                for (int e = 0; e < n_exp; ++e) tab[e] = static_cast<uint8_t*>(dmw.ptr) + size_t(e) * eb;
                Buffer dtab(n_exp * sizeof(void*)); dtab.put(tab.data(), n_exp * sizeof(void*));
                std::vector<float> ref(size_t(mcnt) * ystride, kGuard);
                for (int r = 0; r < mcnt; ++r) {
                    for (int o = 0; o < mno; ++o) {
                        double acc = 0.0;
                        for (int i = 0; i < mni; ++i)
                            acc += double(dwf[(size_t(mids[r]) * mno + o) * mni + i]) * mxq[size_t(r) * mni + i];
                        ref[size_t(r) * ystride + o] = float(acc);
                    }
                }
                Buffer dy(size_t(mcnt) * ystride * 4);
                for (bool grp : {false, true}) {
                    dy.put(poison.data(), poison.size() * 4);
                    k::MmvqIds a{dtab.as<const void*>(), dmids.as<int32_t>(), 0, mqx.ptr,
                                 k::native_q8_1_bytes(mni), 1, dy.as(), ystride};
                    if (grp) { a.group_buf = dmgrp.ptr; a.group_ready = true; }
                    k::native_mmvq_ids(t, a, mcnt, mni, mno, stream);
                    ck(g::stream_synchronize(stream));
                    auto got = dy.read(size_t(mcnt) * ystride);
                    int oob = 0;
                    for (int r = 0; r < mcnt; ++r)
                        for (int p = 0; p < y_pad; ++p)
                            if (got[size_t(r) * ystride + mno + p] != kGuard) ++oob;
                    if (oob) { std::printf("FAIL: %s %s no=%d wrote %d OOB guard floats\n", ggml_type_name(gt), grp ? "k1g" : "k1", mno, oob); bad += oob; }
                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "moe tail %s %s no=%d c=%d", ggml_type_name(gt), grp ? "k1g" : "k1", mno, mcnt);
                    bad += compare(got, ref, lbl, 1e-3f);
                }
            }
        }

        // (c) Q8_0 rows=1 regression for nr=4 vs poly_mul_q8_0_k4 grid-size gating (ni=2048,
        // no in {1024, 2048, 3072, 4096} for kind=0 and {512,512}, {1024,1024}, {2048,2048} for kind=9):
        // pre-fills destinations with NaN so any unwritten output element fails immediately.
        {
            const int qni = 2048, qno_max = 4096;
            auto qt = GGML_TYPE_Q8_0;
            ggml_quantize_init(qt);
            std::vector<float> qimp(qni, 1.0f);
            auto qx = values(size_t(2) * qni, 0.65f);
            Buffer dqx(qx), qq(k::native_q8_1_bytes(qni, 2));
            k::native_quantize_q8_1(dqx.as(), qq.ptr, qni, 2, stream);
            ck(g::stream_synchronize(stream));
            auto qqb = qq.read<uint8_t>(k::native_q8_1_bytes(qni, 2));
            std::vector<float> qxq(qx.size());
            for (size_t i = 0; i < qx.size(); ++i) {
                _Float16 d; std::memcpy(&d, qqb.data() + (i / 32) * 36, 2);
                qxq[i] = float(d) * reinterpret_cast<int8_t*>(qqb.data())[(i / 32) * 36 + 4 + i % 32];
            }
            auto qwf = values(size_t(qno_max) * qni, 0.35f);
            const size_t qwb_max = k::native_mmvq_weight_bytes(GGML_TYPE_Q8_0, qni, qno_max);
            const size_t qrow_bytes = qwb_max / size_t(qno_max);
            std::vector<uint8_t> qpacked(qwb_max);
            ggml_quantize_chunk(qt, qwf.data(), qpacked.data(), 0, qno_max, qni, qimp.data());
            std::vector<float> qdwf(qwf.size());
            ggml_get_type_traits(qt)->to_float(qpacked.data(), qdwf.data(), qdwf.size());
            Buffer dqw(qwb_max);
            dqw.put(qpacked.data(), qwb_max);

            auto cpu_ref = [&](int row_off, int n_out, int x_row) {
                std::vector<float> ref(static_cast<size_t>(n_out));
                for (int o = 0; o < n_out; ++o) {
                    double acc = 0.0;
                    for (int i = 0; i < qni; ++i)
                        acc += double(qdwf[size_t(row_off + o) * qni + i]) * qxq[size_t(x_row) * qni + i];
                    ref[size_t(o)] = float(acc);
                }
                return ref;
            };

            for (int qno : {1024, 2048, 3072, 4096}) {
                std::vector<float> nan_fill(size_t(qno), NAN);
                Buffer dy(size_t(qno) * 4);
                dy.put(nan_fill.data(), nan_fill.size() * 4);
                k::native_mmvq(GGML_TYPE_Q8_0, dqw.ptr, qq.ptr, dy.as(), qni, qno, 1, stream);
                ck(g::stream_synchronize(stream));
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "q8_0 nr4/k4 kind=0 %dx%d r=1", qno, qni);
                bad += compare(dy.read(size_t(qno)), cpu_ref(0, qno, 0), lbl, 1e-3f);
            }

            const size_t x_row_bytes = k::native_q8_1_bytes(qni, 1);
            for (auto [n0, n1] : {std::pair{512, 512}, std::pair{1024, 1024}, std::pair{2048, 2048}}) {
                std::vector<float> nan0(size_t(n0), NAN), nan1(size_t(n1), NAN);
                Buffer dy0(size_t(n0) * 4), dy1(size_t(n1) * 4);
                dy0.put(nan0.data(), nan0.size() * 4);
                dy1.put(nan1.data(), nan1.size() * 4);
                k::NativeMmvqMany m{};
                m.count = 2;
                m.w[0] = dqw.ptr;
                m.w[1] = static_cast<uint8_t*>(dqw.ptr) + size_t(n0) * qrow_bytes;
                m.x_q8_1[0] = qq.ptr;
                m.x_q8_1[1] = static_cast<uint8_t*>(qq.ptr) + x_row_bytes;
                m.y[0] = dy0.as();
                m.y[1] = dy1.as();
                m.n_out[0] = n0;
                m.n_out[1] = n1;
                k::native_mmvq_many(GGML_TYPE_Q8_0, m, qni, stream);
                ck(g::stream_synchronize(stream));
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "q8_0 nr4/k4 kind=9 {%d,%d}x%d m0", n0, n1, qni);
                bad += compare(dy0.read(size_t(n0)), cpu_ref(0, n0, 0), lbl, 1e-3f);
                std::snprintf(lbl, sizeof(lbl), "q8_0 nr4/k4 kind=9 {%d,%d}x%d m1", n0, n1, qni);
                bad += compare(dy1.read(size_t(n1)), cpu_ref(n0, n1, 1), lbl, 1e-3f);
            }
        }
        // (d) BW2 multi-row & odd-tail parity for Q6_K/Q5_K/Q4_K/Q8_0:
        // Covers rows in {1,2,3,4,5,8} and non-multiple-of-4/8/16/64 no in {1,3,17,255,257,1025,2051}
        // (exercising both fast_r2/r3/r4/r8 and mma256 with NaN-initialized output + OOB guard floats),
        // plus Q8_0 ni=288 (multiple of 32, non-multiple of 256) and native_mmvq_many_rows with total>=2048.
        {
            const int bni = 512, bno_max = 2051, kPad = 64;
            const float kGuard = -123456.75f;
            auto bx = values(size_t(8) * bni, 0.7f);
            Buffer dbx(bx), bq(k::native_q8_1_bytes(bni, 8));
            k::native_quantize_q8_1(dbx.as(), bq.ptr, bni, 8, stream);
            ck(g::stream_synchronize(stream));
            auto bqb = bq.read<uint8_t>(k::native_q8_1_bytes(bni, 8));
            std::vector<float> bxq(bx.size());
            for (size_t i = 0; i < bx.size(); ++i) {
                _Float16 d; std::memcpy(&d, bqb.data() + (i / 32) * 36, 2);
                bxq[i] = float(d) * reinterpret_cast<int8_t*>(bqb.data())[(i / 32) * 36 + 4 + i % 32];
            }
            auto bwf = values(size_t(bno_max) * bni, 0.4f);
            std::vector<float> bimp(bni, 1.0f);

            for (int t : {14, 13, 12, 8}) {
                auto gt = ggml_type(t);
                ggml_quantize_init(gt);
                const size_t wb = k::native_mmvq_weight_bytes(t, bni, bno_max);
                const size_t rb = wb / size_t(bno_max);
                std::vector<uint8_t> packed(wb);
                ggml_quantize_chunk(gt, bwf.data(), packed.data(), 0, bno_max, bni, bimp.data());
                std::vector<float> dwf(bwf.size());
                ggml_get_type_traits(gt)->to_float(packed.data(), dwf.data(), dwf.size());
                Buffer dw(wb);
                dw.put(packed.data(), wb);

                // Precompute full [8, bno_max] CPU reference once per type
                std::vector<float> ref_all(size_t(8) * bno_max);
                for (int r = 0; r < 8; ++r) {
                    for (int o = 0; o < bno_max; ++o) {
                        double acc = 0.0;
                        for (int i = 0; i < bni; ++i)
                            acc += double(dwf[size_t(o) * bni + i]) * bxq[size_t(r) * bni + i];
                        ref_all[size_t(r) * bno_max + o] = float(acc);
                    }
                }

                for (int no : {1, 3, 17, 255, 257, 1025, 2051}) {
                    for (int rows : {1, 2, 3, 4, 5, 8}) {
                        const size_t out_n = size_t(rows) * no;
                        std::vector<float> init(out_n + kPad, NAN);
                        for (int p = 0; p < kPad; ++p) init[out_n + p] = kGuard;
                        Buffer dy(init.size() * 4);
                        dy.put(init.data(), init.size() * 4);
                        k::native_mmvq(t, dw.ptr, bq.ptr, dy.as(), bni, no, rows, stream);
                        ck(g::stream_synchronize(stream));
                        auto got_full = dy.read(init.size());
                        int oob = 0;
                        for (int p = 0; p < kPad; ++p) if (got_full[out_n + p] != kGuard) ++oob;
                        if (oob) { std::printf("FAIL: bw2 %s no=%d r=%d wrote %d OOB guard floats\n", ggml_type_name(gt), no, rows, oob); bad += oob; }
                        std::vector<float> got(got_full.begin(), got_full.begin() + ptrdiff_t(out_n));
                        std::vector<float> ref(out_n);
                        for (int r = 0; r < rows; ++r)
                            std::copy_n(ref_all.data() + size_t(r) * bno_max, no, ref.data() + size_t(r) * no);
                        char lbl[96];
                        std::snprintf(lbl, sizeof(lbl), "bw2 %s no=%d r=%d", ggml_type_name(gt), no, rows);
                        bad += compare(got, ref, lbl, 1e-3f);
                    }
                }

                // native_mmvq_many_rows with total >= 2048 (mma256 + kind=9 odd tails: {1025, 1026})
                for (int rows : {2, 3, 4, 5, 8}) {
                    const int n0 = 1025, n1 = 1026;
                    std::vector<float> i0(size_t(rows) * n0 + kPad, NAN), i1(size_t(rows) * n1 + kPad, NAN);
                    for (int p = 0; p < kPad; ++p) { i0[size_t(rows) * n0 + p] = kGuard; i1[size_t(rows) * n1 + p] = kGuard; }
                    Buffer dy0(i0.size() * 4), dy1(i1.size() * 4);
                    dy0.put(i0.data(), i0.size() * 4); dy1.put(i1.data(), i1.size() * 4);
                    k::NativeMmvqMany m{};
                    m.count = 2;
                    m.w[0] = dw.ptr; m.w[1] = static_cast<uint8_t*>(dw.ptr) + size_t(n0) * rb;
                    m.x_q8_1[0] = bq.ptr; m.x_q8_1[1] = bq.ptr;
                    m.y[0] = dy0.as(); m.y[1] = dy1.as();
                    m.n_out[0] = n0; m.n_out[1] = n1;
                    k::native_mmvq_many_rows(t, m, bni, rows, stream);
                    ck(g::stream_synchronize(stream));
                    auto g0 = dy0.read(i0.size()), g1 = dy1.read(i1.size());
                    for (int p = 0; p < kPad; ++p) {
                        if (g0[size_t(rows) * n0 + p] != kGuard || g1[size_t(rows) * n1 + p] != kGuard) ++bad;
                    }
                    std::vector<float> r0(size_t(rows) * n0), r1(size_t(rows) * n1);
                    for (int r = 0; r < rows; ++r) {
                        std::copy_n(ref_all.data() + size_t(r) * bno_max, n0, r0.data() + size_t(r) * n0);
                        std::copy_n(ref_all.data() + size_t(r) * bno_max + n0, n1, r1.data() + size_t(r) * n1);
                    }
                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "bw2 many_rows %s {1025,1026} r=%d m0", ggml_type_name(gt), rows);
                    bad += compare(std::vector<float>(g0.begin(), g0.begin() + ptrdiff_t(size_t(rows) * n0)), r0, lbl, 1e-3f);
                    std::snprintf(lbl, sizeof(lbl), "bw2 many_rows %s {1025,1026} r=%d m1", ggml_type_name(gt), rows);
                    bad += compare(std::vector<float>(g1.begin(), g1.begin() + ptrdiff_t(size_t(rows) * n1)), r1, lbl, 1e-3f);
                }
            }

            // Q8_0 with ni=288 (multiple of 32, NOT multiple of 256)
            {
                const int qni = 288, qno_max = 2051;
                ggml_quantize_init(GGML_TYPE_Q8_0);
                auto qx = values(size_t(8) * qni, 0.7f);
                Buffer dqx(qx), qq(k::native_q8_1_bytes(qni, 8));
                k::native_quantize_q8_1(dqx.as(), qq.ptr, qni, 8, stream);
                ck(g::stream_synchronize(stream));
                auto qqb = qq.read<uint8_t>(k::native_q8_1_bytes(qni, 8));
                std::vector<float> qxq(qx.size());
                for (size_t i = 0; i < qx.size(); ++i) {
                    _Float16 d; std::memcpy(&d, qqb.data() + (i / 32) * 36, 2);
                    qxq[i] = float(d) * reinterpret_cast<int8_t*>(qqb.data())[(i / 32) * 36 + 4 + i % 32];
                }
                auto qwf = values(size_t(qno_max) * qni, 0.4f);
                std::vector<float> qimp(qni, 1.0f);
                const size_t wb = k::native_mmvq_weight_bytes(GGML_TYPE_Q8_0, qni, qno_max);
                std::vector<uint8_t> packed(wb);
                ggml_quantize_chunk(GGML_TYPE_Q8_0, qwf.data(), packed.data(), 0, qno_max, qni, qimp.data());
                std::vector<float> dwf(qwf.size());
                ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(packed.data(), dwf.data(), dwf.size());
                Buffer dw(wb); dw.put(packed.data(), wb);
                for (int no : {1, 3, 2051}) {
                    for (int rows : {1, 2, 3, 4, 5, 8}) {
                        std::vector<float> init(size_t(rows) * no, NAN);
                        Buffer dy(init.size() * 4); dy.put(init.data(), init.size() * 4);
                        k::native_mmvq(GGML_TYPE_Q8_0, dw.ptr, qq.ptr, dy.as(), qni, no, rows, stream);
                        ck(g::stream_synchronize(stream));
                        std::vector<float> ref(size_t(rows) * no);
                        for (int r = 0; r < rows; ++r) for (int o = 0; o < no; ++o) {
                            double acc = 0.0;
                            for (int i = 0; i < qni; ++i) acc += double(dwf[size_t(o) * qni + i]) * qxq[size_t(r) * qni + i];
                            ref[size_t(r) * no + o] = float(acc);
                        }
                        char lbl[96];
                        std::snprintf(lbl, sizeof(lbl), "bw2 q8_0 ni=288 no=%d r=%d", no, rows);
                        bad += compare(dy.read(ref.size()), ref, lbl, 1e-3f);
                    }
                }
            }
        }
    }

    p::metal_detail::allow_mm_rows(true);
    ck(g::stream_synchronize(stream));ck(g::stream_destroy(stream));ggml_quantize_free();return bad?1:0;
}
