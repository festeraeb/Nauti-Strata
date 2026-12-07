#include <metal_stdlib>
using namespace metal;
struct Args {
    device void* p[10]; long pos;
    int dim,heads,kv,rows,window,ring,whole,stride,rot,sections,kind;
    float scale,eps;
};
kernel void poly_store(constant Args& a [[buffer(0)]],uint i [[thread_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    if(i>=uint(a.dim)*a.rows) return;
    long pos=(a.p[3]?*static_cast<device long*>(a.p[3]):a.pos)+i/a.dim;
    if(a.ring) pos%=a.ring;
    ulong j=ulong(pos)*a.dim+i%a.dim;
    float x=static_cast<device float*>(a.p[0])[i];
    if(!a.kind) static_cast<device half*>(a.p[1])[j]=half(x);
    else {
        float d=simd_max(abs(x))/127.0f;
        static_cast<device char*>(a.p[1])[j]=char(d?round(x/d):0);
        if(!lane) static_cast<device half*>(a.p[2])[j/32]=half(d);
    }
}
kernel void poly_store_q4(constant Args& a [[buffer(0)]],uint gb [[thread_position_in_grid]]) {
    const int nb=a.dim/32;
    if(int(gb)>=nb*a.rows) return;
    const int trow=int(gb)/nb,blk=int(gb)%nb;
    long row=(a.p[3]?*static_cast<device const long*>(a.p[3]):a.pos)+trow;
    if(a.ring>0) row%=a.ring;
    device const float* xr=static_cast<device const float*>(a.p[0])+ulong(trow)*a.dim+blk*32;
    float amax=0.0f,mval=0.0f;
    for(int j=0;j<32;++j) {
        const float v=xr[j],av=abs(v);
        if(av>amax || (av==amax && v>mval)) { amax=av; mval=v; }
    }
    const float d=mval/-8.0f,id=d!=0.0f?1.0f/d:0.0f;
    device uchar* dst=static_cast<device uchar*>(a.p[1])+(ulong(row)*nb+blk)*18;
    *reinterpret_cast<device half*>(dst)=half(d);
    for(int j=0;j<16;++j) {
        const int q0=int(trunc(xr[j]*id+8.5f)),q1=int(trunc(xr[j+16]*id+8.5f));
        dst[2+j]=uchar(clamp(q0,0,15)|(clamp(q1,0,15)<<4));
    }
}
kernel void poly_dequant_q4_to_q8(constant Args& a [[buffer(0)]],uint gb [[thread_position_in_grid]]) {
    const int nb=a.dim/32;
    if(int(gb)>=nb*a.rows) return;
    const int trow=int(gb)/nb,blk=int(gb)%nb;
    const long row=a.p[3]?(*static_cast<device const long*>(a.p[3])+trow):long(trow);
    device const uchar* b=static_cast<device const uchar*>(a.p[0])+(ulong(row)*nb+blk)*18;
    static_cast<device half*>(a.p[2])[ulong(row)*nb+blk]=*reinterpret_cast<device const half*>(b);
    device char* cr=static_cast<device char*>(a.p[1])+ulong(row)*a.dim+blk*32;
    for(int j=0;j<16;++j) {
        const uchar byte=b[2+j];
        cr[j]=char(int(byte&0x0Fu)-8);
        cr[j+16]=char(int(byte>>4)-8);
    }
}
kernel void poly_merge_attn_piece(constant Args& a [[buffer(0)]],uint row [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],uint nt [[threads_per_threadgroup]]) {
    device float* acc_out=static_cast<device float*>(a.p[0]);
    device float* acc_ml=static_cast<device float*>(a.p[1]);
    device const float* piece_out=static_cast<device const float*>(a.p[2]);
    device const float* piece_ml=static_cast<device const float*>(a.p[3]);
    const float m0=acc_ml[2*ulong(row)+0],s0=acc_ml[2*ulong(row)+1];
    const float m1=piece_ml[2*ulong(row)+0],s1=piece_ml[2*ulong(row)+1];
    if(s1<=0.0f || m1==-INFINITY) return;
    threadgroup_barrier(mem_flags::mem_device);
    if(s0<=0.0f || m0==-INFINITY) {
        for(int i=int(tid);i<a.dim;i+=int(nt)) acc_out[ulong(row)*a.dim+i]=piece_out[ulong(row)*a.dim+i];
        if(tid==0) { acc_ml[2*ulong(row)+0]=m1; acc_ml[2*ulong(row)+1]=s1; }
        return;
    }
    const float mx=max(m0,m1),w0=s0*exp(m0-mx),w1=s1*exp(m1-mx),s=w0+w1;
    for(int i=int(tid);i<a.dim;i+=int(nt))
        acc_out[ulong(row)*a.dim+i]=s>0.0f?(w0*acc_out[ulong(row)*a.dim+i]+w1*piece_out[ulong(row)*a.dim+i])/s:0.0f;
    if(tid==0) { acc_ml[2*ulong(row)+0]=mx; acc_ml[2*ulong(row)+1]=s; }
}
kernel void poly_rope(constant Args& a [[buffer(0)]],uint head [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    device const float* x=static_cast<device float*>(a.p[0])+ulong(head)*a.stride;
    device const float* w=static_cast<device float*>(a.p[1]);
    device float* y=static_cast<device float*>(a.p[2])+ulong(head)*a.dim;
    float values[32]; float sum=0;
    for(int i=lane;i<a.dim;i+=32) { float v=x[i];sum+=v*v; }
    float inv=rsqrt(simd_sum(sum)/a.dim+a.eps);
    int token=head/a.heads,half_rot=a.rot/2;
    long own=(a.p[5]?*static_cast<device long*>(a.p[5]):a.pos)+token;
    for(int i=lane;i<a.dim;i+=32) {
        float value=x[i]*inv*(w?w[i]:1.0f);
        if(i<a.rot) {
            int j=i%half_rot;
            float position=a.p[4]?float(static_cast<device int*>(a.p[4])[token*3+(j%a.sections)%3]):float(own);
            float theta=position*pow(a.scale,float(j));
            if(a.p[3]) theta/=static_cast<device float*>(a.p[3])[j];
            float x0=x[j]*inv*(w?w[j]:1.0f),x1=x[j+half_rot]*inv*(w?w[j+half_rot]:1.0f);
            value=i<half_rot?x0*cos(theta)-x1*sin(theta):x0*sin(theta)+x1*cos(theta);
        }
        values[i/32]=value;
    }
    threadgroup_barrier(mem_flags::mem_device); // x and y may alias
    for(int i=lane;i<a.dim;i+=32) y[i]=values[i/32];
}
inline float cache_value(device void* raw,device void* codes,device void* scales,ulong at) {
    return codes?float(static_cast<device char*>(codes)[at])*float(static_cast<device half*>(scales)[at/32]):float(static_cast<device half*>(raw)[at]);
}
// One threadgroup per (kv head * gqa_tile, token, split), grouping up to G_MAX query heads in VGPRs so K and V are
// read & dequantized once across G_MAX query heads.
template<int PER,int G_MAX>
kernel void poly_attention(constant Args& a [[buffer(0)]],threadgroup float* part [[threadgroup(0)]],
                           uint3 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],uint groups [[simdgroups_per_threadgroup]]) {
    const int per_kv=a.heads/a.kv,n_gqa=(per_kv+G_MAX-1)/G_MAX;
    const int kh=int(group.x)/n_gqa,gt=int(group.x)%n_gqa,hp0=gt*G_MAX,nh_tile=min(G_MAX,per_kv-hp0);
    const int t=int(group.y);
    const ulong head0=ulong(t)*a.heads+ulong(kh*per_kv+hp0);
    long start=a.p[4]?*static_cast<device long*>(a.p[4]):a.pos,own=start+t;
    long lo=a.window>0?max(0L,own-a.window+1):0,hi=a.whole?start+a.rows-1:own;
    const int splits=max(a.stride,1);
    if(splits>1) {
        const long span=max((hi-lo+splits)/splits,32L),first=lo+long(group.z)*span;
        hi=min(hi,first+span-1);lo=first;
        if(lo>hi) {
            if(sg==0 && lane==0) {
                for(int hp=0;hp<nh_tile;++hp) {
                    device float* run=static_cast<device float*>(a.p[9])+((head0+hp)*splits+group.z)*(a.dim+2);
                    run[0]=-INFINITY;run[1]=0.0f;
                }
            }
            return;
        }
    }
    const long per=splits>1?8:128;
    const uint used=uint(clamp((hi-lo+per)/per,1L,long(groups)));
    if(used==1 && sg) return;
    const bool is_q8=(a.p[5]!=nullptr);
    device const half* k16=static_cast<device const half*>(a.p[1]);
    device const half* v16=static_cast<device const half*>(a.p[2]);
    device const char* kc=static_cast<device const char*>(a.p[5]);
    device const half* ks=static_cast<device const half*>(a.p[6]);
    device const char* vc=static_cast<device const char*>(a.p[7]);
    device const half* vs=static_cast<device const half*>(a.p[8]);
    if(G_MAX==1) {
        float acc[PER],query[PER];
        float maximum=-INFINITY,denom=0.0f;
        device const float* q=static_cast<device float*>(a.p[0])+head0*a.dim;
        for(int d=lane;d<a.dim;d+=32) { query[d/32]=q[d]; acc[d/32]=0.0f; }
        for(long p=lo+long(sg);sg<used && p<=hi;p+=long(used)) {
            const ulong offset=(ulong(a.ring?p%a.ring:p)*a.kv+kh)*a.dim;
            float dot=0.0f;
            if(is_q8) {
                for(int d=lane;d<a.dim;d+=32) {
                    const ulong at=offset+d;
                    dot=fma(query[d/32],float(kc[at])*float(ks[at>>5]),dot);
                }
            } else {
                for(int d=lane;d<a.dim;d+=32) dot=fma(query[d/32],float(k16[offset+d]),dot);
            }
            dot=simd_sum(dot)*a.scale;
            const float next=max(maximum,dot);
            const float kp=exp(maximum-next),wt=exp(dot-next);
            denom=denom*kp+wt;maximum=next;
            if(is_q8) {
                for(int d=lane;d<a.dim;d+=32) {
                    const ulong at=offset+d;
                    acc[d/32]=fma(wt,float(vc[at])*float(vs[at>>5]),acc[d/32]*kp);
                }
            } else {
                for(int d=lane;d<a.dim;d+=32) acc[d/32]=fma(wt,float(v16[offset+d]),acc[d/32]*kp);
            }
        }
        if(used==1) {
            if(splits>1) {
                device float* run=static_cast<device float*>(a.p[9])+(head0*splits+group.z)*(a.dim+2);
                if(!lane) { run[0]=maximum;run[1]=denom; }
                for(int d=lane;d<a.dim;d+=32) run[2+d]=acc[d/32];
            } else {
                device float* out=static_cast<device float*>(a.p[3])+head0*a.dim;
                const float inv_d=1.0f/denom;
                for(int d=lane;d<a.dim;d+=32) out[d]=acc[d/32]*inv_d;
            }
            return;
        }
        threadgroup float* m=part;
        threadgroup float* l=part+used;
        threadgroup float* v=part+2*used;
        if(sg<used) {
            if(lane==0) { m[sg]=maximum;l[sg]=denom; }
            for(int d=lane;d<a.dim;d+=32) v[ulong(sg)*a.dim+d]=acc[d/32];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(sg==0) {
            float top=-INFINITY,total=0.0f;
            float w[16];
            for(uint g=0;g<used;++g) top=max(top,m[g]);
            for(uint g=0;g<used;++g) { w[g]=exp(m[g]-top); total+=l[g]*w[g]; }
            device float* run=splits>1?static_cast<device float*>(a.p[9])+(head0*splits+group.z)*(a.dim+2):nullptr;
            device float* out=static_cast<device float*>(a.p[3])+head0*a.dim;
            if(run && !lane) { run[0]=top;run[1]=total; }
            const float inv_t=1.0f/total;
            for(int d=lane;d<a.dim;d+=32) {
                float sum=0.0f;
                for(uint g=0;g<used;++g) sum=fma(v[ulong(g)*a.dim+d],w[g],sum);
                if(run) run[2+d]=sum;
                else out[d]=sum*inv_t;
            }
        }
        return;
    }
    float acc[G_MAX][PER],query[G_MAX][PER],maximum[G_MAX],denom[G_MAX];
    for(int hp=0;hp<G_MAX;++hp) {
        maximum[hp]=-INFINITY;denom[hp]=0.0f;
        for(int k=0;k<PER;++k) acc[hp][k]=0.0f;
        if(hp<nh_tile) {
            device const float* q=static_cast<device float*>(a.p[0])+(head0+hp)*a.dim;
            for(int d=lane;d<a.dim;d+=32) query[hp][d/32]=q[d];
        } else {
            for(int k=0;k<PER;++k) query[hp][k]=0.0f;
        }
    }
    for(long p=lo+long(sg);sg<used && p<=hi;p+=long(used)) {
        ulong offset=(ulong(a.ring?p%a.ring:p)*a.kv+kh)*a.dim;
        float kv_reg[PER];
        if(is_q8) {
            for(int d=lane;d<a.dim;d+=32) { const ulong at=offset+d; kv_reg[d/32]=float(kc[at])*float(ks[at>>5]); }
        } else {
            for(int d=lane;d<a.dim;d+=32) kv_reg[d/32]=float(k16[offset+d]);
        }
        float keep[G_MAX],weight[G_MAX];
        for(int hp=0;hp<nh_tile;++hp) {
            float dot=0;
            for(int d=lane;d<a.dim;d+=32) dot=fma(query[hp][d/32],kv_reg[d/32],dot);
            dot=simd_sum(dot)*a.scale;
            float next=max(maximum[hp],dot);
            keep[hp]=exp(maximum[hp]-next);weight[hp]=exp(dot-next);
            denom[hp]=denom[hp]*keep[hp]+weight[hp];maximum[hp]=next;
        }
        if(is_q8) {
            for(int d=lane;d<a.dim;d+=32) { const ulong at=offset+d; kv_reg[d/32]=float(vc[at])*float(vs[at>>5]); }
        } else {
            for(int d=lane;d<a.dim;d+=32) kv_reg[d/32]=float(v16[offset+d]);
        }
        for(int hp=0;hp<nh_tile;++hp) {
            const float kp=keep[hp],wt=weight[hp];
            for(int d=lane;d<a.dim;d+=32) acc[hp][d/32]=fma(wt,kv_reg[d/32],acc[hp][d/32]*kp);
        }
    }
    if(used==1) {
        for(int hp=0;hp<nh_tile;++hp) {
            if(splits>1) {
                device float* run=static_cast<device float*>(a.p[9])+((head0+hp)*splits+group.z)*(a.dim+2);
                if(!lane) { run[0]=maximum[hp];run[1]=denom[hp]; }
                for(int d=lane;d<a.dim;d+=32) run[2+d]=acc[hp][d/32];
            } else {
                device float* out=static_cast<device float*>(a.p[3])+(head0+hp)*a.dim;
                for(int d=lane;d<a.dim;d+=32) out[d]=acc[hp][d/32]/denom[hp];
            }
        }
        return;
    }
    threadgroup float* m=part;
    threadgroup float* l=part+nh_tile*used;
    threadgroup float* v=part+2*nh_tile*used;
    if(sg<used) {
        for(int hp=0;hp<nh_tile;++hp) {
            if(lane==0) { m[ulong(hp)*used+sg]=maximum[hp];l[ulong(hp)*used+sg]=denom[hp]; }
            for(int d=lane;d<a.dim;d+=32) v[(ulong(hp)*used+sg)*a.dim+d]=acc[hp][d/32];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(int hp=int(sg);hp<nh_tile;hp+=int(groups)) {
        float top=-INFINITY,total=0;
        for(uint g=0;g<used;++g) top=max(top,m[ulong(hp)*used+g]);
        for(uint g=0;g<used;++g) total+=l[ulong(hp)*used+g]*exp(m[ulong(hp)*used+g]-top);
        device float* run=splits>1?static_cast<device float*>(a.p[9])+((head0+hp)*splits+group.z)*(a.dim+2):nullptr;
        device float* out=static_cast<device float*>(a.p[3])+(head0+hp)*a.dim;
        if(run && !lane) { run[0]=top;run[1]=total; }
        for(int d=lane;d<a.dim;d+=32) {
            float sum=0;
            for(uint g=0;g<used;++g) sum+=v[(ulong(hp)*used+g)*a.dim+d]*exp(m[ulong(hp)*used+g]-top);
            if(run) run[2+d]=sum;
            else out[d]=sum/total;
        }
    }
}
// The splits' runs of a head and token (poly_attention with stride splits) into its output; an empty run has a
// maximum of -infinity and adds nothing.  grid (heads, rows), 32 threads.
kernel void poly_attention_join(constant Args& a [[buffer(0)]],uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const int h=group.x,t=group.y,splits=a.stride,n=a.dim+2;
    device const float* run=static_cast<device float*>(a.p[9])+(ulong(t)*a.heads+h)*splits*n;
    device float* out=static_cast<device float*>(a.p[3])+(ulong(t)*a.heads+h)*a.dim;
    float top=-INFINITY,total=0;
    float w[32];
    for(int s=0;s<splits;++s) top=max(top,run[s*n]);
    for(int s=0;s<splits;++s) {
        const float den=run[s*n+1];
        const float ws=den>0?exp(run[s*n]-top):0.0f;
        w[s]=ws;
        total+=den*ws;
    }
    const float inv_total=1.0f/total;
    for(int d=lane;d<a.dim;d+=32) {
        float sum=0;
        for(int s=0;s<splits;++s) if(w[s]!=0.0f) sum+=run[s*n+2+d]*w[s];
        out[d]=sum*inv_total;
    }
}
template [[host_name("poly_attention")]] kernel decltype(poly_attention<32,1>) poly_attention<32,1>;
template [[host_name("poly_attention_128")]] kernel decltype(poly_attention<4,4>) poly_attention<4,4>;
template [[host_name("poly_attention_256")]] kernel decltype(poly_attention<8,1>) poly_attention<8,1>;
