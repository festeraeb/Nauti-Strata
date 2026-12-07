// dequant.metal (the block decoders, after the quant header) is prepended by quantized.cpp.
struct QArgs {
    device void* p[24]; ulong stride,xstride,ystride,offset;
    int ni,no,rows,count,every,kind;
};
kernel void poly_quantize(constant QArgs& a [[buffer(0)]],uint2 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]],uint2 shape [[threads_per_threadgroup]]) {
    int row=a.p[2]?static_cast<device int*>(a.p[2])[group.y]:int(group.y);
    const ulong base=ulong(row)*a.xstride+group.x*32+lane;
    float v=static_cast<device float*>(a.p[0])[base];
    if(a.kind==1) {float u=static_cast<device float*>(a.p[3])[base];v=v/(1+exp(-v))*u;}
    else if(a.kind==2) {float u=static_cast<device float*>(a.p[0])[base+ulong(a.ni)];v=v/(1+exp(-v))*u;}
    float d=simd_max(abs(v))/127.0f,sum=v;
    for(uint k=16;k;k>>=1) sum+=simd_shuffle_xor(sum,k);
    device uchar* dst=static_cast<device uchar*>(a.p[1])+(ulong(group.y)*(a.ni/32)+group.x)*36;
    reinterpret_cast<device char*>(dst+4)[lane]=char(d?round(v/d):0);
    if(!lane) { reinterpret_cast<device half*>(dst)[0]=half(d);reinterpret_cast<device half*>(dst)[1]=half(sum); }
}
// Mmq::quantize() on the matrix-unit path (mm.metal): the rows in fp16, row i from row ids[i] of x; four values a
// thread (a row is whole 64-value steps), a threadgroup row of them to each row
kernel void poly_tohalf(constant QArgs& a [[buffer(0)]],uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],uint2 shape [[threads_per_threadgroup]]) {
    const uint k=(tg.x*shape.x+tid)*4,row=tg.y;
    if(k>=uint(a.ni)) return;
    const int from=a.p[2]?static_cast<device int*>(a.p[2])[row]:int(row);
    device const float* x=static_cast<device float*>(a.p[0])+ulong(from)*a.xstride+k;
    const float4 v=a.xstride%4?float4(x[0],x[1],x[2],x[3]):*reinterpret_cast<device const float4*>(x);
    *reinterpret_cast<device half4*>(static_cast<device half*>(a.p[1])+ulong(row)*a.ni+k)=half4(v);
}
// Sum over the 16-value piece il of a block of its weights times xv (the row's values there; xs their sum, where the
// dot asks for it with kSum): from the block decoder, or with a dot of the type's own (dot_<type>)
template<typename Block,void Deq(device const Block*,short,thread float4x4&)>
struct DeqDot {
    enum { kSum=0 };
    static float run(device const Block* b,short il,thread const float* xv,float) {
        float4x4 d; Deq(b,il,d);
        float s=0;
        for(int j=0;j<16;++j) s+=d[j/4][j%4]*xv[j];
        return s;
    }
};
// The types' own dots: the decoders' values with their scales (and minimums, against xs) out of the sum, and wider
// loads.  The same values as dequant.metal's decoders, summed in another order.
struct dot_q8_0 {
    enum { kSum=0 };
    static float run(device const block_q8_0* b,short il,thread const float* xv,float) {
        device const ushort* q=reinterpret_cast<device const ushort*>(b->qs+16*il);   // 2-byte aligned (34-byte blocks)
        float s=0;
        for(int j=0;j<8;++j) {
            const ushort v=q[j];
            s+=float(as_type<char>(uchar(v&255)))*xv[2*j]+float(as_type<char>(uchar(v>>8)))*xv[2*j+1];
        }
        return float(b->d)*s;
    }
};
struct dot_q2_0 {   // 2-bit codes, the lowest first, minus 1
    enum { kSum=1 };
    static float run(device const block_q2_0* b,short il,thread const float* xv,float xs) {
        device const ushort* q=reinterpret_cast<device const ushort*>(b->qs+4*il);
        const uint v=uint(q[0])|(uint(q[1])<<16);
        float s=0;
        for(int j=0;j<16;++j) s+=float((v>>(2*j))&3)*xv[j];
        return float(b->d)*(s-xs);
    }
};
struct dot_nvfp4 {
    enum { kSum=0 };
    static float run(device const block_nvfp4* b,short il,thread const float* xv,float) {
        device const uint* q=reinterpret_cast<device const uint*>(b->qs+8*il);
        const uint lo=q[0],hi=q[1];
        float s=0;
        for(int j=0;j<4;++j)
            s+=kvalues_nvfp4_f[(lo>>(8*j))&15]*xv[j]+kvalues_nvfp4_f[(hi>>(8*j))&15]*xv[4+j]+
               kvalues_nvfp4_f[(lo>>(8*j+4))&15]*xv[8+j]+kvalues_nvfp4_f[(hi>>(8*j+4))&15]*xv[12+j];
        return nvfp4_scale(b->d[il])*s;
    }
};
struct dot_q4_K {
    enum { kSum=1 };
    static float run(device const block_q4_K* b,short il,thread const float* xv,float xs) {
        const uchar2 sc=get_scale_min_k4_just2((il/4)*2,(il&3)/2,b->scales);
        device const uint* q=reinterpret_cast<device const uint*>(b->qs+(il/4)*32+16*(il&1));   // 144-byte blocks
        const uint sh=(il&2)?4:0;
        float s=0;
        for(int i=0;i<4;++i) {
            const float4 c=float4(as_type<uchar4>((q[i]>>sh)&0x0F0F0F0Fu));
            s+=dot(c,float4(xv[4*i+0],xv[4*i+1],xv[4*i+2],xv[4*i+3]));
        }
        return float(b->d)*float(sc[0])*s-float(b->dmin)*float(sc[1])*xs;
    }
};
struct dot_q6_K {   // dequantize_q6_K's 6-bit codes, four a word, minus 32
    enum { kSum=1 };
    static float run(device const block_q6_K* b,short il,thread const float* xv,float xs) {
        device const ushort* ql=reinterpret_cast<device const ushort*>(b->ql)+32*(il/8)+16*((il/2)&1)+8*(il&1);
        device const ushort* qh=reinterpret_cast<device const ushort*>(b->qh)+16*(il/8)+8*(il&1);
        const float sc=reinterpret_cast<device const int8_t*>(b->scales)[(il%2)+2*(il/2)];
        const short k=(il/2)&3;
        const uint mask1=k>1?(k>2?0xC0C0C0C0u:0x30303030u):(k>0?0x0C0C0C0Cu:0x03030303u),mask2=k>1?0xF0F0F0F0u:0x0F0F0F0Fu;
        const uint shr_h=k>2?2:0,shl_h=k>1?0:(k>0?2:4),shr_l=k>1?4:0;
        float s=0;
        for(int i=0;i<4;++i) {
            const uint low=(uint(ql[2*i])|(uint(ql[2*i+1])<<16))&mask2,high=(uint(qh[2*i])|(uint(qh[2*i+1])<<16))&mask1;
            const uchar4 c=as_type<uchar4>(((high<<shl_h)>>shr_h)|(low>>shr_l));
            s+=float(c[0])*xv[4*i]+float(c[1])*xv[4*i+1]+float(c[2])*xv[4*i+2]+float(c[3])*xv[4*i+3];
        }
        return float(b->d)*sc*(s-32*xs);
    }
};
// eight grid bytes (two words) times xv with the signs' bits flipping xv's (vectorized float4 dot)
static inline float signed_grid8_v4(uint2 g,uint signs,float4 x0,float4 x1) {
    const float4 g0=float4(as_type<uchar4>(g.x));
    const float4 g1=float4(as_type<uchar4>(g.y));
    const bool4 s0=(uint4(signs)&uint4(1u,2u,4u,8u))!=0u;
    const bool4 s1=(uint4(signs)&uint4(16u,32u,64u,128u))!=0u;
    return dot(g0,select(x0,-x0,s0))+dot(g1,select(x1,-x1,s1));
}
static inline float signed_grid8(uint2 g,uint signs,thread const float* xv) {
    return signed_grid8_v4(g,signs,float4(xv[0],xv[1],xv[2],xv[3]),float4(xv[4],xv[5],xv[6],xv[7]));
}
struct dot_iq2_s {
    enum { kSum=0 };
    static float run(device const block_iq2_s* b,short il,thread const float* xv,float) {
        const int ib32=il/2,h=il%2;
        device const uint8_t* qs=b->qs+4*ib32+2*h;
        device const uint8_t* signs=qs+QK_K/8;
        const uint8_t qh=b->qh[ib32]>>4*h;
        const float dl=float(b->d)*(0.5f+((b->scales[ib32]>>4*h)&0xf))*0.25f;
        const uint2 g1=as_type<uint2>(iq2s_grid[qs[0]|((qh<<8)&0x300)]),g2=as_type<uint2>(iq2s_grid[qs[1]|((qh<<6)&0x300)]);
        return dl*(signed_grid8(g1,signs[0],xv)+signed_grid8(g2,signs[1],xv+8));
    }
};
struct dot_iq2_xxs {
    enum { kSum=0 };
    static float run(device const block_iq2_xxs* b,short il,thread const float* xv,float) {
        const int ib32=il/2,h=il%2;
        device const uint16_t* q2=b->qs+4*ib32;
        const uint aux_g=uint(q2[0])|(uint(q2[1])<<16),aux_s=uint(q2[2])|(uint(q2[3])<<16);
        const float dl=float(b->d)*(0.5f+(aux_s>>28))*0.25f;
        const uint2 g1=as_type<uint2>(iq2xxs_grid[(aux_g>>(16*h))&255]),g2=as_type<uint2>(iq2xxs_grid[(aux_g>>(16*h+8))&255]);
        return dl*(signed_grid8(g1,ksigns_iq2xs[(aux_s>>(14*h))&127],xv)+signed_grid8(g2,ksigns_iq2xs[(aux_s>>(14*h+7))&127],xv+8));
    }
};
struct dot_q5_K {   // uint4 loads, exact match to dequantize_q5_K without float4x4 copy
    enum { kSum=1 };
    static float run(device const block_q5_K* b,short il,thread const float* xv,float xs) {
        const short is=(il/4)*2, il3=il&3;
        const uchar ul=uchar(1<<(il/2));
        const uchar2 sc=get_scale_min_k4_just2(is,il3/2,b->scales);
        const float dl=(il3<2?float(b->d):float(b->d)/16.f)*float(sc[0]);
        const float ml=float(b->dmin)*float(sc[1]);
        const uint4 qv=uint4(*reinterpret_cast<device const packed_uint4*>(b->qs+32*(il/4)+16*(il&1)));
        const uint4 qhv=uint4(*reinterpret_cast<device const packed_uint4*>(b->qh+16*(il&1)));
        const uint qs[4]={qv.x,qv.y,qv.z,qv.w};
        const uint hs[4]={qhv.x,qhv.y,qhv.z,qhv.w};
        const ushort mask=il3<2?0x0F:0xF0;
        const float qh_val=il3<2?16.f:256.f;
        float s=0;
        for(int j=0;j<4;++j) {
            const uchar4 qb=as_type<uchar4>(qs[j]);
            const uchar4 hb=as_type<uchar4>(hs[j]);
            s+=(float(qb[0]&mask)+(hb[0]&ul?qh_val:0.f))*xv[4*j+0]
              +(float(qb[1]&mask)+(hb[1]&ul?qh_val:0.f))*xv[4*j+1]
              +(float(qb[2]&mask)+(hb[2]&ul?qh_val:0.f))*xv[4*j+2]
              +(float(qb[3]&mask)+(hb[3]&ul?qh_val:0.f))*xv[4*j+3];
        }
        return dl*s-ml*xs;
    }
};
struct dot_iq2_xs {
    enum { kSum=0 };
    static float run(device const block_iq2_xs* b,short il,thread const float* xv,float) {
        const int ib32=il/2,h=il%2;
        device const uint16_t* q2=b->qs+4*ib32+2*h;
        const float dl=float(b->d)*(0.5f+((b->scales[ib32]>>4*h)&0xf))*0.25f;
        const uint2 g1=as_type<uint2>(iq2xs_grid[q2[0]&511]),g2=as_type<uint2>(iq2xs_grid[q2[1]&511]);
        return dl*(signed_grid8(g1,ksigns_iq2xs[q2[0]>>9],xv)+signed_grid8(g2,ksigns_iq2xs[q2[1]>>9],xv+8));
    }
};
struct dot_iq3_xxs {
    enum { kSum=0 };
    static float run(device const block_iq3_xxs* b,short il,thread const float* xv,float) {
        const int ib32=il/2,h=il%2;
        device const uint8_t* q3=b->qs+8*ib32+4*h;
        device const uint16_t* gas=reinterpret_cast<device const uint16_t*>(b->qs+QK_K/4)+2*ib32;
        const uint aux32=uint(gas[0])|(uint(gas[1])<<16);
        const float dl=float(b->d)*(0.5f+(aux32>>28))*0.5f;
        const uint2 g1=uint2(iq3xxs_grid[q3[0]],iq3xxs_grid[q3[1]]);
        const uint2 g2=uint2(iq3xxs_grid[q3[2]],iq3xxs_grid[q3[3]]);
        const uint s1=ksigns_iq2xs[(aux32>>(14*h))&127];
        const uint s2=ksigns_iq2xs[(aux32>>(14*h+7))&127];
        return dl*(signed_grid8(g1,s1,xv)+signed_grid8(g2,s2,xv+8));
    }
};
struct dot_iq1_s {   // dl (grid + 1) + ml: dl (the grid's sum) + (dl + ml) xs
    enum { kSum=1 };
    static float run(device const block_iq1_s* b,short il,thread const float* xv,float xs) {
        const int ib32=il/2,h=il%2;
        device const uint8_t* qs=b->qs+4*ib32+2*h;
        const uint16_t qh=b->qh[ib32];
        const float dl=float(b->d)*(2*((qh>>12)&7)+1);
        const float ml=dl*(qh&0x8000?-1-IQ1S_DELTA:-1+IQ1S_DELTA);
        const uint16_t hh=qh>>6*h;
        const uint2 g1=as_type<uint2>(iq1s_grid[qs[0]|((hh<<8)&0x700)]),g2=as_type<uint2>(iq1s_grid[qs[1]|((hh<<5)&0x700)]);
        const char4 c0=as_type<char4>(g1.x),c1=as_type<char4>(g1.y),c2=as_type<char4>(g2.x),c3=as_type<char4>(g2.y);
        float s=0;
        for(int j=0;j<4;++j) s+=float(c0[j])*xv[j]+float(c1[j])*xv[4+j]+float(c2[j])*xv[8+j]+float(c3[j])*xv[12+j];
        return dl*s+(dl+ml)*xs;
    }
};
// A threadgroup is a SIMD group of NR outputs, the rows' values read once for them: 4 where a launch has 8,192 outputs
// or more (qrun() in quantized.cpp), else 1 (poly_mul_<type>_1).  Its 32 lanes take 16 values at a time, 512 apart.
template<typename Block,int QK,void Deq(device const Block*,short,thread float4x4&),typename Dot,int NR>
kernel void poly_mul(constant QArgs& a [[buffer(0)]],uint3 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
    uint row=group.y,gx=group.x,mj=0; ulong yrow=row;
    int no=a.no;
    device const uchar* w=static_cast<device uchar*>(a.p[0]);
    device float* out_y=static_cast<device float*>(a.p[2]);
    if(a.kind==9) {   // native_mmvq_many: matrix j's outputs, NR a group, after the groups of the ones before it
        constant uint* outputs=reinterpret_cast<constant uint*>(&a.stride);   // n_out[j], 32 bits each (quantized.cpp)
        while(mj+1<uint(a.count) && gx>=(outputs[mj]+NR-1)/NR) gx-=(outputs[mj++]+NR-1)/NR;
        w=static_cast<device const uchar*>(a.p[3*mj]);
        out_y=static_cast<device float*>(a.p[3*mj+2]);
        no=int(outputs[mj]);
        yrow=0;
    }
    else if(a.kind==1) { w=static_cast<device const uchar* device const*>(a.p[0])[static_cast<device int*>(a.p[3])[row]]+a.offset; }
    else if(a.kind==2 || a.kind==6) {
        if(a.kind==6 && a.p[4]) row+=static_cast<device int*>(a.p[4])[group.z];
        if(row>=uint(a.rows)) return;
        yrow=row;
        if(a.p[4]) { device const int* bounds=static_cast<device int*>(a.p[4]); if(row<uint(bounds[group.z]) || row>=uint(bounds[group.z+1])) return; }
        w+=ulong(group.z)*a.stride;
        if(a.p[3]) yrow=static_cast<device int*>(a.p[3])[row];
    }
    else if(a.kind==7) {
        device const int* bounds=static_cast<device int*>(a.p[4]);
        if(row<uint(bounds[0]) || row>=uint(bounds[a.count])) return;
        uint lo=0,hi=uint(a.count);
        while(lo+1<hi) {
            uint mid=(lo+hi)>>1;
            if(row<uint(bounds[mid])) hi=mid;
            else lo=mid;
        }
        w+=ulong(lo)*a.stride;
        if(a.p[3]) yrow=static_cast<device int*>(a.p[3])[row];
    }
    else if(a.kind==8) {
        w=static_cast<device const uchar*>(a.p[3*row]);
        out_y=static_cast<device float*>(a.p[3*row+2]);
        yrow=0;
    }
    ulong xrow=row;
    if(a.kind==4 || a.kind==5){
        if(group.z>=uint(*static_cast<device int*>(a.p[5])))return;
        device int* bounds=static_cast<device int*>(a.p[4]);
        if(row<uint(bounds[group.z]) || row>=uint(bounds[group.z+1]))return;
        w=static_cast<device const uchar* device const*>(a.p[0])[group.z]+a.offset;
        if(a.kind==4)xrow=static_cast<device int*>(a.p[3])[row];
        else yrow=static_cast<device int*>(a.p[3])[row];
    }
    device const uchar* x=a.kind==8 || a.kind==9
        ? static_cast<device const uchar*>(a.p[3*(a.kind==8?row:mj)+1])
        : static_cast<device uchar*>(a.p[1])+ulong(xrow/a.every)*a.xstride;
    // fewer in the last group; one a constant, so its loops are straight code (counted at run time, dense matrices
    // were 3-15% slower than before the 4)
    const int o0=int(gx)*NR,nr=NR==1?1:min(NR,no-o0);
    const ulong per=a.ni/QK;
    device const Block* weights=reinterpret_cast<device const Block*>(w)+ulong(o0)*per;
    float acc[NR]={};
    for(int start=lane*16;start<a.ni;start+=32*16) {
        float xv[16];
        // a q8_1 block: its scale, then 32 codes (4-byte aligned: 36-byte blocks)
        device const uchar* block=x+(start/32)*36;
        const float d=float(*reinterpret_cast<device const half*>(block));
        device const char4* q=reinterpret_cast<device const char4*>(block+4+start%32);
        for(int j=0;j<4;++j) { const float4 v=d*float4(q[j]); xv[4*j]=v[0];xv[4*j+1]=v[1];xv[4*j+2]=v[2];xv[4*j+3]=v[3]; }
        float xs=0;
        if(Dot::kSum) for(int j=0;j<16;++j) xs+=xv[j];
        for(int r=0;r<nr;++r) {
            device const Block* b=weights+r*per+start/QK;
            const short il=short((start%QK)/16);
            acc[r]+=Dot::run(b,il,xv,xs);
        }
    }
    for(int r=0;r<nr;++r) {
        const float sum=simd_sum(acc[r]);
        if(!lane) out_y[yrow*a.ystride+o0+r]=sum;
    }
}
// native_mmvq() of 2 to 8 rows (kind 0: the rows' Q8_1 blocks xstride apart, outputs ystride apart): a SIMD group
// takes NR outputs for every row, so a weight block is read once for all of them where poly_mul reads it once a row.
// Each row's sum is the one poly_mul gives it alone: the same values in the same order, the same simd_sum.
template<typename Block,int QK,void Deq(device const Block*,short,thread float4x4&),typename Dot,int NR>
kernel void poly_mulr(constant QArgs& a [[buffer(0)]],uint3 group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]]) {
    const int no=a.no,rows=a.rows;
    const int o0=int(group.x)*NR,nr=NR==1?1:min(NR,no-o0);
    const ulong per=a.ni/QK;
    device const Block* weights=reinterpret_cast<device const Block*>(static_cast<device uchar*>(a.p[0]))+ulong(o0)*per;
    device const uchar* x0=static_cast<device uchar*>(a.p[1]);
    device float* out_y=static_cast<device float*>(a.p[2]);
    float acc[8][NR]={};
    for(int start=lane*16;start<a.ni;start+=32*16) {
        const short il=short((start%QK)/16);
        for(int t=0;t<8;++t) {
            if(t>=rows) break;
            float xv[16];
            device const uchar* block=x0+ulong(t)*a.xstride+(start/32)*36;
            const float d=float(*reinterpret_cast<device const half*>(block));
            device const char4* q=reinterpret_cast<device const char4*>(block+4+start%32);
            for(int j=0;j<4;++j) { const float4 v=d*float4(q[j]); xv[4*j]=v[0];xv[4*j+1]=v[1];xv[4*j+2]=v[2];xv[4*j+3]=v[3]; }
            float xs=0;
            if(Dot::kSum) for(int j=0;j<16;++j) xs+=xv[j];
            for(int r=0;r<nr;++r) acc[t][r]+=Dot::run(weights+r*per+start/QK,il,xv,xs);
        }
    }
    for(int t=0;t<8;++t) {
        if(t>=rows) break;
        for(int r=0;r<nr;++r) {
            const float sum=simd_sum(acc[t][r]);
            if(!lane) out_y[ulong(t)*a.ystride+o0+r]=sum;
        }
    }
}
// A dot split in two for poly_mulr2: the block's piece decoded once (w, k), then applied to each row's values with the
// very expressions of the type's dot, so each row's sum keeps its bits.
template<typename Block,void Deq(device const Block*,short,thread float4x4&)>
struct SplitDeq {   // DeqDot's
    enum { kSum=0 };
    static void decode(device const Block* b,short il,thread float* w,thread float& k) {
        float4x4 d; Deq(b,il,d);
        for(int j=0;j<16;++j) w[j]=d[j/4][j%4];
        k=1;
    }
    static float apply(thread const float* w,float,thread const float* xv,float) {
        float s=0;
        for(int j=0;j<16;++j) s+=w[j]*xv[j];
        return s;
    }
};
struct split_q8_0 {   // dot_q8_0's
    enum { kSum=0 };
    static void decode(device const block_q8_0* b,short il,thread float* w,thread float& k) {
        device const ushort* q=reinterpret_cast<device const ushort*>(b->qs+16*il);
        for(int j=0;j<8;++j) {
            const ushort v=q[j];
            w[2*j]=float(as_type<char>(uchar(v&255)));
            w[2*j+1]=float(as_type<char>(uchar(v>>8)));
        }
        k=float(b->d);
    }
    static float apply(thread const float* w,float k,thread const float* xv,float) {
        float s=0;
        for(int j=0;j<8;++j) s+=w[2*j]*xv[2*j]+w[2*j+1]*xv[2*j+1];
        return k*s;
    }
};
struct split_q6_K {   // dot_q6_K's
    enum { kSum=1 };
    static void decode(device const block_q6_K* b,short il,thread float* w,thread float& k) {
        device const ushort* ql=reinterpret_cast<device const ushort*>(b->ql)+32*(il/8)+16*((il/2)&1)+8*(il&1);
        device const ushort* qh=reinterpret_cast<device const ushort*>(b->qh)+16*(il/8)+8*(il&1);
        const float sc=reinterpret_cast<device const int8_t*>(b->scales)[(il%2)+2*(il/2)];
        const short kk=(il/2)&3;
        const uint mask1=kk>1?(kk>2?0xC0C0C0C0u:0x30303030u):(kk>0?0x0C0C0C0Cu:0x03030303u),mask2=kk>1?0xF0F0F0F0u:0x0F0F0F0Fu;
        const uint shr_h=kk>2?2:0,shl_h=kk>1?0:(kk>0?2:4),shr_l=kk>1?4:0;
        for(int i=0;i<4;++i) {
            const uint low=(uint(ql[2*i])|(uint(ql[2*i+1])<<16))&mask2,high=(uint(qh[2*i])|(uint(qh[2*i+1])<<16))&mask1;
            const uchar4 c=as_type<uchar4>(((high<<shl_h)>>shr_h)|(low>>shr_l));
            for(int j=0;j<4;++j) w[4*i+j]=float(c[j]);
        }
        k=float(b->d)*sc;
    }
    static float apply(thread const float* w,float k,thread const float* xv,float xs) {
        float s=0;
        for(int i=0;i<4;++i) s+=w[4*i]*xv[4*i]+w[4*i+1]*xv[4*i+1]+w[4*i+2]*xv[4*i+2]+w[4*i+3]*xv[4*i+3];
        return k*(s-32*xs);
    }
};
// poly_mulr with each weight piece decoded once for all the rows (Split: the type's dot in two), where poly_mulr decodes
// it again for every row.  The same sums, bit for bit.  kind==9: native_mmvq_many_rows() (up to 8 matrices in one launch).
template<typename Block,int QK,typename Split,int NR,int MAXR>
kernel void poly_mulr2(constant QArgs& a [[buffer(0)]],uint3 group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]) {
    uint gx=group.x,mj=0;
    int no=a.no;
    const int rows=a.rows;
    device const uchar* w0=static_cast<device uchar*>(a.p[0]);
    device const uchar* x0=static_cast<device uchar*>(a.p[1]);
    device float* out_y=static_cast<device float*>(a.p[2]);
    ulong xstride=a.xstride,ystride=a.ystride;
    if(a.kind==9) {
        constant uint* outputs=reinterpret_cast<constant uint*>(&a.stride);
        while(mj+1<uint(a.count) && gx>=(outputs[mj]+NR-1)/NR) gx-=(outputs[mj++]+NR-1)/NR;
        w0=static_cast<device const uchar*>(a.p[3*mj]);
        x0=static_cast<device const uchar*>(a.p[3*mj+1]);
        out_y=static_cast<device float*>(a.p[3*mj+2]);
        no=int(outputs[mj]);
        xstride=ulong(a.ni/32)*36;
        ystride=ulong(no);
    }
    const int o0=int(gx)*NR,nr=NR==1?1:min(NR,no-o0);
    const ulong per=a.ni/QK;
    device const Block* weights=reinterpret_cast<device const Block*>(w0)+ulong(o0)*per;
    float acc[MAXR][NR]={};
    for(int start=lane*16;start<a.ni;start+=32*16) {
        const short il=short((start%QK)/16);
        float w[NR][16],k[NR];
        for(int r=0;r<nr;++r) Split::decode(weights+r*per+start/QK,il,w[r],k[r]);
        for(int t=0;t<MAXR;++t) {
            if(t>=rows) break;
            float xv[16];
            device const uchar* block=x0+ulong(t)*xstride+(start/32)*36;
            const float d=float(*reinterpret_cast<device const half*>(block));
            device const char4* q=reinterpret_cast<device const char4*>(block+4+start%32);
            for(int j=0;j<4;++j) { const float4 v=d*float4(q[j]); xv[4*j]=v[0];xv[4*j+1]=v[1];xv[4*j+2]=v[2];xv[4*j+3]=v[3]; }
            float xs=0;
            if(Split::kSum) for(int j=0;j<16;++j) xs+=xv[j];
            for(int r=0;r<nr;++r) acc[t][r]+=Split::apply(w[r],k[r],xv,xs);
        }
    }
    for(int t=0;t<MAXR;++t) {
        if(t>=rows) break;
        for(int r=0;r<nr;++r) {
            const float sum=simd_sum(acc[t][r]);
            if(!lane) out_y[ulong(t)*ystride+o0+r]=sum;
        }
    }
}
struct split_nvfp4 {   // dot_nvfp4's
    enum { kSum=0 };
    static void decode(device const block_nvfp4* b,short il,thread float* w,thread float& k) {
        device const uint* q=reinterpret_cast<device const uint*>(b->qs+8*il);
        const uint lo=q[0],hi=q[1];
        for(int j=0;j<4;++j) {
            w[4*j]=kvalues_nvfp4_f[(lo>>(8*j))&15];
            w[4*j+1]=kvalues_nvfp4_f[(hi>>(8*j))&15];
            w[4*j+2]=kvalues_nvfp4_f[(lo>>(8*j+4))&15];
            w[4*j+3]=kvalues_nvfp4_f[(hi>>(8*j+4))&15];
        }
        k=nvfp4_scale(b->d[il]);
    }
    static float apply(thread const float* w,float k,thread const float* xv,float) {
        float s=0;
        for(int j=0;j<4;++j) s+=w[4*j]*xv[j]+w[4*j+1]*xv[4+j]+w[4*j+2]*xv[8+j]+w[4*j+3]*xv[12+j];
        return k*s;
    }
};
#define MULR2_(name,QK,SPLIT,NR,MAXR,SUFFIX) template [[host_name("poly_mulr2_" #name SUFFIX)]] kernel decltype(poly_mulr2<block_##name,QK,SPLIT,NR,MAXR>) poly_mulr2<block_##name,QK,SPLIT,NR,MAXR>;
#define MULR2(name,QK,SPLIT) MULR2_(name,QK,SPLIT,4,8,"") MULR2_(name,QK,SPLIT,1,8,"_1")
MULR2_(q8_0,32,split_q8_0,4,8,"")
// Threadgroup-staged LUT helpers for IQ2_XS (8 KiB + 128 B), IQ2_S (8 KiB), and IQ3_XXS (2 KiB + 128 B).
struct lut_none {
    enum { kHasLut=0 };
    struct Storage { uint dummy; };
    static inline void load(threadgroup Storage&, uint, uint) {}
};
struct lut_iq2_xs {
    enum { kHasLut=1 };
    struct Storage { short4 grid_lo[512]; short4 grid_hi[512]; uchar signs[128]; };
    static inline void load(threadgroup Storage& s, uint tid, uint nthreads) {
        for (uint i = tid; i < 512u; i += nthreads) {
            const uint2 g = as_type<uint2>(iq2xs_grid[i]);
            s.grid_lo[i] = short4(as_type<uchar4>(g.x));
            s.grid_hi[i] = short4(as_type<uchar4>(g.y));
        }
        for (uint i = tid; i < 128u; i += nthreads) s.signs[i] = ksigns_iq2xs[i];
    }
};
struct lut_iq2_s {
    enum { kHasLut=1 };
    struct Storage { uint2 grid[1024]; };
    static inline void load(threadgroup Storage& s, uint tid, uint nthreads) {
        for (uint i = tid; i < 1024u; i += nthreads) s.grid[i] = as_type<uint2>(iq2s_grid[i]);
    }
};
struct lut_iq3_xxs {
    enum { kHasLut=1 };
    struct Storage { short4 grid[256]; uchar signs[128]; };
    static inline void load(threadgroup Storage& s, uint tid, uint nthreads) {
        for (uint i = tid; i < 256u; i += nthreads) s.grid[i] = short4(as_type<uchar4>(iq3xxs_grid[i]));
        for (uint i = tid; i < 128u; i += nthreads) s.signs[i] = ksigns_iq2xs[i];
    }
};
// Exact 16-bit integer dot for 16 signed-grid elements against Q8_1 int8 codes:
// max |x| <= 128 and max grid byte <= 62 (iq2_xs/iq2_s: 43, iq3_xxs: 62), so 4 products per lane <= 31,744 <= 32,767.
static inline int signed_grid16_i16(uint2 g1, uint2 g2, uint s1, uint s2,
                                    thread const short4* qv, thread const short4* nqv) {
    const bool4 b0 = (ushort4(s1) & ushort4(1u, 2u, 4u, 8u)) != 0u;
    const bool4 b1 = (ushort4(s1) & ushort4(16u, 32u, 64u, 128u)) != 0u;
    const bool4 b2 = (ushort4(s2) & ushort4(1u, 2u, 4u, 8u)) != 0u;
    const bool4 b3 = (ushort4(s2) & ushort4(16u, 32u, 64u, 128u)) != 0u;
    const short4 p = select(qv[0], nqv[0], b0) * short4(as_type<uchar4>(g1.x))
                   + select(qv[1], nqv[1], b1) * short4(as_type<uchar4>(g1.y))
                   + select(qv[2], nqv[2], b2) * short4(as_type<uchar4>(g2.x))
                   + select(qv[3], nqv[3], b3) * short4(as_type<uchar4>(g2.y));
    return (int(p.x) + int(p.y)) + (int(p.z) + int(p.w));
}
static inline int signed_grid16_s4_i16(short4 g0, short4 g1, short4 g2, short4 g3, uint s1, uint s2,
                                       thread const short4* qv, thread const short4* nqv) {
    const bool4 b0 = (ushort4(s1) & ushort4(1u, 2u, 4u, 8u)) != 0u;
    const bool4 b1 = (ushort4(s1) & ushort4(16u, 32u, 64u, 128u)) != 0u;
    const bool4 b2 = (ushort4(s2) & ushort4(1u, 2u, 4u, 8u)) != 0u;
    const bool4 b3 = (ushort4(s2) & ushort4(16u, 32u, 64u, 128u)) != 0u;
    const short4 p = select(qv[0], nqv[0], b0) * g0 + select(qv[1], nqv[1], b1) * g1
                   + select(qv[2], nqv[2], b2) * g2 + select(qv[3], nqv[3], b3) * g3;
    return (int(p.x) + int(p.y)) + (int(p.z) + int(p.w));
}
struct dot_nvfp4_tg {
    enum { kSum=0 };
    static inline float run(device const block_nvfp4* b, short il, float dx, thread const short4* qv,
                            thread const short4*, short, threadgroup const lut_none::Storage&) {
        device const uint* q=reinterpret_cast<device const uint*>(b->qs+8*il);
        const uint lo=q[0], hi=q[1];
        const float4 w0=float4(kvalues_nvfp4_f[(lo>>0)&15],kvalues_nvfp4_f[(lo>>8)&15],kvalues_nvfp4_f[(lo>>16)&15],kvalues_nvfp4_f[(lo>>24)&15]);
        const float4 w1=float4(kvalues_nvfp4_f[(hi>>0)&15],kvalues_nvfp4_f[(hi>>8)&15],kvalues_nvfp4_f[(hi>>16)&15],kvalues_nvfp4_f[(hi>>24)&15]);
        const float4 w2=float4(kvalues_nvfp4_f[(lo>>4)&15],kvalues_nvfp4_f[(lo>>12)&15],kvalues_nvfp4_f[(lo>>20)&15],kvalues_nvfp4_f[(lo>>28)&15]);
        const float4 w3=float4(kvalues_nvfp4_f[(hi>>4)&15],kvalues_nvfp4_f[(hi>>12)&15],kvalues_nvfp4_f[(hi>>20)&15],kvalues_nvfp4_f[(hi>>28)&15]);
        return nvfp4_scale(b->d[il])*(dot(w0,dx*float4(qv[0]))+dot(w1,dx*float4(qv[1]))+dot(w2,dx*float4(qv[2]))+dot(w3,dx*float4(qv[3])));
    }
};
struct dot_q4_K_tg {
    enum { kSum=1 };
    static inline float run(device const block_q4_K* b, short il, float dx, thread const short4* qv,
                            thread const short4*, short xsum, threadgroup const lut_none::Storage&) {
        const uchar2 sc=get_scale_min_k4_just2((il/4)*2,(il&3)/2,b->scales);
        device const uint* q=reinterpret_cast<device const uint*>(b->qs+(il/4)*32+16*(il&1));
        const uint sh=(il&2)?4:0;
        const short4 p=short4(as_type<uchar4>((q[0]>>sh)&0x0F0F0F0Fu))*qv[0]
                      +short4(as_type<uchar4>((q[1]>>sh)&0x0F0F0F0Fu))*qv[1]
                      +short4(as_type<uchar4>((q[2]>>sh)&0x0F0F0F0Fu))*qv[2]
                      +short4(as_type<uchar4>((q[3]>>sh)&0x0F0F0F0Fu))*qv[3];
        const short s=(p.x+p.y)+(p.z+p.w);
        return dx*fma(float(b->d)*float(sc[0]),float(s),-float(b->dmin)*float(sc[1])*float(xsum));
    }
};
struct dot_iq2_s_tg {
    enum { kSum=0 };
    static inline float run(device const block_iq2_s* b, short il, float dx, thread const short4* qv,
                            thread const short4* nqv, short, threadgroup const lut_iq2_s::Storage& lut) {
        const int ib32=il>>1, h=il&1;
        device const uint8_t* qs=b->qs+4*ib32+2*h;
        device const uint8_t* signs=qs+QK_K/8;
        const uint qh=uint(b->qh[ib32])>>(4*h);
        const float dl=float(b->d)*(0.5f+float((b->scales[ib32]>>(4*h))&0xf))*0.25f;
        const uint2 g1=lut.grid[uint(qs[0])|((qh<<8u)&0x300u)];
        const uint2 g2=lut.grid[uint(qs[1])|((qh<<6u)&0x300u)];
        return (dl*dx)*float(signed_grid16_i16(g1,g2,signs[0],signs[1],qv,nqv));
    }
};
struct dot_iq2_xs_tg {
    enum { kSum=0 };
    static inline float run(device const block_iq2_xs* b, short il, float dx, thread const short4* qv,
                            thread const short4* nqv, short, threadgroup const lut_iq2_xs::Storage& lut) {
        const int ib32=il>>1, h=il&1;
        device const uint16_t* q2=b->qs+4*ib32+2*h;
        const uint v0=q2[0], v1=q2[1];
        const uint idx0=v0&511u, idx1=v1&511u;
        const float dl=float(b->d)*(0.5f+float((b->scales[ib32]>>(4*h))&0xf))*0.25f;
        return (dl*dx)*float(signed_grid16_s4_i16(lut.grid_lo[idx0],lut.grid_hi[idx0],lut.grid_lo[idx1],lut.grid_hi[idx1],
                                                  lut.signs[v0>>9u],lut.signs[v1>>9u],qv,nqv));
    }
};
struct dot_iq3_xxs_tg {
    enum { kSum=0 };
    static inline float run(device const block_iq3_xxs* b, short il, float dx, thread const short4* qv,
                            thread const short4* nqv, short, threadgroup const lut_iq3_xxs::Storage& lut) {
        const int ib32=il>>1, h=il&1;
        device const uint8_t* q3=b->qs+8*ib32+4*h;
        device const uint16_t* gas=reinterpret_cast<device const uint16_t*>(b->qs+QK_K/4)+2*ib32;
        const uint aux32=uint(gas[0])|(uint(gas[1])<<16u);
        const float dl=float(b->d)*(0.5f+float(aux32>>28u))*0.5f;
        const uint s1=lut.signs[(aux32>>(14*h))&127u];
        const uint s2=lut.signs[(aux32>>(14*h+7))&127u];
        return (dl*dx)*float(signed_grid16_s4_i16(lut.grid[q3[0]],lut.grid[q3[1]],lut.grid[q3[2]],lut.grid[q3[3]],s1,s2,qv,nqv));
    }
};
// Dedicated low-register MoE indirect matvec (kind 1): multi-SIMDgroup with optional threadgroup LUT staging
// for iq2_s, iq2_xs, iq3_xxs, q4_K, and nvfp4 routed experts.
template<typename Block,int QK,typename Lut,typename DotTg,int NSG,int NR>
kernel void poly_mul_k1(constant QArgs& a [[buffer(0)]],uint3 group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const uint warp=tid>>5u, lane=tid&31u;
    const uint row=group.y;
    const int eid=static_cast<device int*>(a.p[3])[row];
    device float* out_y=static_cast<device float*>(a.p[2]);
    const int o0=(int(group.x)*NSG+int(warp))*NR;
    threadgroup typename Lut::Storage lut;
    if(Lut::kHasLut) {
        Lut::load(lut,tid,uint(NSG*32));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(o0>=a.no) return;
    device const uchar* w=static_cast<device const uchar* device const*>(a.p[0])[eid]+a.offset;
    device const uchar* x=static_cast<device uchar*>(a.p[1])+ulong(row/a.every)*a.xstride;
    const ulong per=ulong(a.ni/QK);
    device const Block* w_base=reinterpret_cast<device const Block*>(w);
    device const Block* w_row[NR];
    for(int r=0;r<NR;++r) w_row[r]=w_base+ulong(min(o0+r,a.no-1))*per;
    float acc[NR];
    for(int r=0;r<NR;++r) acc[r]=0.0f;
    for(int start=int(lane)*16;start<a.ni;start+=32*16) {
        device const uchar* block=x+ulong(start>>5)*36ul;
        const float dx=float(*reinterpret_cast<device const half*>(block));
        device const char4* q=reinterpret_cast<device const char4*>(block+4+(start&16));
        short4 qv[4], nqv[4];
        qv[0]=short4(q[0]); qv[1]=short4(q[1]); qv[2]=short4(q[2]); qv[3]=short4(q[3]);
        if(Lut::kHasLut) { nqv[0]=-qv[0]; nqv[1]=-qv[1]; nqv[2]=-qv[2]; nqv[3]=-qv[3]; }
        short xsum=0;
        if(DotTg::kSum) {
            const short4 s=(qv[0]+qv[1])+(qv[2]+qv[3]);
            xsum=(s.x+s.y)+(s.z+s.w);
        }
        const short il=short((start%QK)>>4);
        const int sb=start/QK;
        for(int r=0;r<NR;++r) acc[r]+=DotTg::run(w_row[r]+sb,il,dx,qv,nqv,xsum,lut);
    }
    for(int r=0;r<NR;++r) {
        const float sum=simd_sum(acc[r]);
        if(lane==0u && o0+r<a.no) out_y[ulong(row)*a.ystride+o0+r]=sum;
    }
}
#define MULK1(name,QK,LUT,NSG,NR) template [[host_name("poly_mul_" #name "_k1")]] kernel decltype(poly_mul_k1<block_##name,QK,LUT,dot_##name##_tg,NSG,NR>) poly_mul_k1<block_##name,QK,LUT,dot_##name##_tg,NSG,NR>;
MULK1(nvfp4,64,lut_none,1,4) MULK1(q4_K,256,lut_none,4,4)
MULK1(iq2_s,256,lut_iq2_s,8,8) MULK1(iq2_xs,256,lut_iq2_xs,8,8) MULK1(iq3_xxs,256,lut_iq3_xxs,8,8)

// GPU expert deduplication table (776 B <= kMmvqIdsGroupBytes = 1024 B) for multi-token verify (MTP & DFlash2).
struct MmvqIdsGroup {
    int n_groups;
    int expert_id[64];
    int start[65];
    int member[64];
};
kernel void poly_mmvq_ids_group(constant QArgs& a [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int s_ids[64];
    threadgroup int s_gid[64];
    threadgroup int s_cnt[64];
    threadgroup int s_pos[64];
    threadgroup int s_sg[2];
    const int count = a.rows;
    const uint sg = tid >> 5u, lane = tid & 31u;
    device const int* ids = static_cast<device const int*>(a.p[0]);
    device MmvqIdsGroup* g = static_cast<device MmvqIdsGroup*>(a.p[1]);

    const int my_id = (int(tid) < count) ? ids[tid] : -1;
    s_ids[tid] = my_id;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int first_idx = int(tid), rank = 0, gsize = 0;
    if (int(tid) < count) {
        for (int j = 0; j < count; ++j) {
            if (s_ids[j] == my_id) {
                if (j < int(tid)) {
                    if (first_idx == int(tid)) first_idx = j;
                    ++rank;
                } else {
                    ++gsize;
                }
            }
        }
    }
    const int is_rep = (int(tid) < count && first_idx == int(tid)) ? 1 : 0;
    const int rep_pre = simd_prefix_exclusive_sum(is_rep);
    const int rep_tot = simd_sum(is_rep);
    if (lane == 0u) s_sg[sg] = rep_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int ng = s_sg[0] + s_sg[1];
    if (is_rep) {
        const int my_g = (sg ? s_sg[0] : 0) + rep_pre;
        s_gid[tid] = my_g;
        s_cnt[my_g] = gsize;
        g->expert_id[my_g] = my_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int c0 = (int(tid) < ng) ? s_cnt[tid] : 0;
    const int p0 = simd_prefix_exclusive_sum(c0);
    const int tot0 = simd_sum(c0);
    if (lane == 0u) s_sg[sg] = tot0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(tid) < ng) {
        const int base_off = (sg ? s_sg[0] : 0) + p0;
        s_pos[tid] = base_off;
        g->start[tid] = base_off;
    }
    if (tid == 0u) {
        g->n_groups = ng;
        g->start[ng] = count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(tid) < count) {
        const int my_g = s_gid[first_idx];
        g->member[s_pos[my_g] + rank] = int(tid);
    }
}

static inline void decode_signed_grid8(uint2 g, uint signs, thread float4& r0, thread float4& r1) {
    const float4 g0 = float4(as_type<uchar4>(g.x));
    const float4 g1 = float4(as_type<uchar4>(g.y));
    const bool4 s0 = bool4((signs&1u)!=0u,(signs&2u)!=0u,(signs&4u)!=0u,(signs&8u)!=0u);
    const bool4 s1 = bool4((signs&16u)!=0u,(signs&32u)!=0u,(signs&64u)!=0u,(signs&128u)!=0u);
    r0 = select(g0,-g0,s0);
    r1 = select(g1,-g1,s1);
}
struct grp_split_nvfp4 {
    enum { kSum=0 };
    static void decode(device const block_nvfp4* b, short il, thread float4* w, thread float& k, thread float& m,
                       threadgroup const lut_none::Storage&) {
        device const uint* q=reinterpret_cast<device const uint*>(b->qs+8*il);
        const uint lo=q[0],hi=q[1];
        w[0]=float4(kvalues_nvfp4_f[(lo>>0)&15],kvalues_nvfp4_f[(lo>>8)&15],kvalues_nvfp4_f[(lo>>16)&15],kvalues_nvfp4_f[(lo>>24)&15]);
        w[1]=float4(kvalues_nvfp4_f[(hi>>0)&15],kvalues_nvfp4_f[(hi>>8)&15],kvalues_nvfp4_f[(hi>>16)&15],kvalues_nvfp4_f[(hi>>24)&15]);
        w[2]=float4(kvalues_nvfp4_f[(lo>>4)&15],kvalues_nvfp4_f[(lo>>12)&15],kvalues_nvfp4_f[(lo>>20)&15],kvalues_nvfp4_f[(lo>>28)&15]);
        w[3]=float4(kvalues_nvfp4_f[(hi>>4)&15],kvalues_nvfp4_f[(hi>>12)&15],kvalues_nvfp4_f[(hi>>20)&15],kvalues_nvfp4_f[(hi>>28)&15]);
        k = nvfp4_scale(b->d[il]);
        m = 0.0f;
    }
    static float apply(thread const float4* w, float k, float, float dx, device const char4* q) {
        const float s = dot(w[0],float4(q[0]))+dot(w[1],float4(q[1]))+dot(w[2],float4(q[2]))+dot(w[3],float4(q[3]));
        return (k*dx)*s;
    }
};
struct grp_split_q4_K {
    enum { kSum=1 };
    static void decode(device const block_q4_K* b, short il, thread float4* w, thread float& k, thread float& m,
                       threadgroup const lut_none::Storage&) {
        const uchar2 sc = get_scale_min_k4_just2((il/4)*2,(il&3)/2,b->scales);
        device const uint* q = reinterpret_cast<device const uint*>(b->qs+(il/4)*32+16*(il&1));
        const uint sh = (il&2)?4:0;
        for (int i = 0; i < 4; ++i) w[i] = float4(as_type<uchar4>((q[i]>>sh)&0x0F0F0F0Fu));
        k = float(b->d)*float(sc[0]);
        m = float(b->dmin)*float(sc[1]);
    }
    static float apply(thread const float4* w, float k, float m, float dx, device const char4* q) {
        const float4 x0=float4(q[0]), x1=float4(q[1]), x2=float4(q[2]), x3=float4(q[3]);
        const float s = dot(w[0],x0)+dot(w[1],x1)+dot(w[2],x2)+dot(w[3],x3);
        const float4 xsum = (x0+x1)+(x2+x3);
        const float xs = (xsum[0]+xsum[1])+(xsum[2]+xsum[3]);
        return dx*fma(k,s,-m*xs);
    }
};
struct grp_split_iq2_s {
    enum { kSum=0 };
    static void decode(device const block_iq2_s* b, short il, thread float4* w, thread float& k, thread float& m,
                       threadgroup const lut_iq2_s::Storage& lut) {
        const int ib32=il>>1, h=il&1;
        device const uint8_t* qs=b->qs+4*ib32+2*h;
        device const uint8_t* signs=qs+QK_K/8;
        const uint qh=uint(b->qh[ib32])>>(4*h);
        k = float(b->d)*(0.5f+float((b->scales[ib32]>>(4*h))&0xf))*0.25f;
        m = 0.0f;
        const uint2 g1=lut.grid[uint(qs[0])|((qh<<8u)&0x300u)];
        const uint2 g2=lut.grid[uint(qs[1])|((qh<<6u)&0x300u)];
        decode_signed_grid8(g1, signs[0], w[0], w[1]);
        decode_signed_grid8(g2, signs[1], w[2], w[3]);
    }
    static float apply(thread const float4* w, float k, float, float dx, device const char4* q) {
        const float s = dot(w[0],float4(q[0]))+dot(w[1],float4(q[1]))+dot(w[2],float4(q[2]))+dot(w[3],float4(q[3]));
        return (k*dx)*s;
    }
};
struct grp_split_iq2_xs {
    enum { kSum=0 };
    static void decode(device const block_iq2_xs* b, short il, thread float4* w, thread float& k, thread float& m,
                       threadgroup const lut_iq2_xs::Storage& lut) {
        const int ib32=il>>1, h=il&1;
        device const uint16_t* q2=b->qs+4*ib32+2*h;
        const uint v0=q2[0], v1=q2[1];
        const uint idx0=v0&511u, idx1=v1&511u;
        const uint s1=lut.signs[v0>>9u], s2=lut.signs[v1>>9u];
        k = float(b->d)*(0.5f+float((b->scales[ib32]>>(4*h))&0xf))*0.25f;
        m = 0.0f;
        const float4 g0=float4(lut.grid_lo[idx0]), g1=float4(lut.grid_hi[idx0]);
        const float4 g2=float4(lut.grid_lo[idx1]), g3=float4(lut.grid_hi[idx1]);
        w[0]=select(g0,-g0,(ushort4(s1)&ushort4(1u,2u,4u,8u))!=0u);
        w[1]=select(g1,-g1,(ushort4(s1)&ushort4(16u,32u,64u,128u))!=0u);
        w[2]=select(g2,-g2,(ushort4(s2)&ushort4(1u,2u,4u,8u))!=0u);
        w[3]=select(g3,-g3,(ushort4(s2)&ushort4(16u,32u,64u,128u))!=0u);
    }
    static float apply(thread const float4* w, float k, float, float dx, device const char4* q) {
        const float s = dot(w[0],float4(q[0]))+dot(w[1],float4(q[1]))+dot(w[2],float4(q[2]))+dot(w[3],float4(q[3]));
        return (k*dx)*s;
    }
};
struct grp_split_iq3_xxs {
    enum { kSum=0 };
    static void decode(device const block_iq3_xxs* b, short il, thread float4* w, thread float& k, thread float& m,
                       threadgroup const lut_iq3_xxs::Storage& lut) {
        const int ib32=il>>1, h=il&1;
        device const uint8_t* q3=b->qs+8*ib32+4*h;
        device const uint16_t* gas=reinterpret_cast<device const uint16_t*>(b->qs+QK_K/4)+2*ib32;
        const uint aux32=uint(gas[0])|(uint(gas[1])<<16u);
        k = float(b->d)*(0.5f+float(aux32>>28u))*0.5f;
        m = 0.0f;
        const uint s1=lut.signs[(aux32>>(14*h))&127u], s2=lut.signs[(aux32>>(14*h+7))&127u];
        const float4 g0=float4(lut.grid[q3[0]]), g1=float4(lut.grid[q3[1]]);
        const float4 g2=float4(lut.grid[q3[2]]), g3=float4(lut.grid[q3[3]]);
        w[0]=select(g0,-g0,(ushort4(s1)&ushort4(1u,2u,4u,8u))!=0u);
        w[1]=select(g1,-g1,(ushort4(s1)&ushort4(16u,32u,64u,128u))!=0u);
        w[2]=select(g2,-g2,(ushort4(s2)&ushort4(1u,2u,4u,8u))!=0u);
        w[3]=select(g3,-g3,(ushort4(s2)&ushort4(16u,32u,64u,128u))!=0u);
    }
    static float apply(thread const float4* w, float k, float, float dx, device const char4* q) {
        const float s = dot(w[0],float4(q[0]))+dot(w[1],float4(q[1]))+dot(w[2],float4(q[2]))+dot(w[3],float4(q[3]));
        return (k*dx)*s;
    }
};
// Grouped MoE indirect matvec (kind 1): reads each unique expert weight ONCE across all duplicate tokens,
// with multi-SIMDgroup execution and threadgroup-staged LUTs for IQ2_XS / IQ2_S / IQ3_XXS.
template<typename Block,int QK,typename Lut,typename DotTg,typename Split,int NSG,int NR>
kernel void poly_mul_k1g(constant QArgs& a [[buffer(0)]],uint3 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    const uint warp=tid>>5u, lane=tid&31u;
    device const MmvqIdsGroup* grp=static_cast<device const MmvqIdsGroup*>(a.p[4]);
    const int g=int(group.y);
    if(g>=grp->n_groups) return;
    const int eid=grp->expert_id[g];
    const int s0=grp->start[g], s1=grp->start[g+1];
    device float* out_y=static_cast<device float*>(a.p[2]);
    const int o0=(int(group.x)*NSG+int(warp))*NR;
    threadgroup typename Lut::Storage lut;
    if(Lut::kHasLut) {
        Lut::load(lut,tid,uint(NSG*32));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(o0>=a.no) return;
    device const uchar* w=static_cast<device const uchar* device const*>(a.p[0])[eid]+a.offset;
    device const uchar* xbase=static_cast<device const uchar*>(a.p[1]);
    const ulong per=ulong(a.ni/QK);
    device const Block* w_base=reinterpret_cast<device const Block*>(w);

    if(s1-s0==1) {
        const uint row=uint(grp->member[s0]);
        device const uchar* x=xbase+ulong(row/a.every)*a.xstride;
        device const Block* w_row[NR];
        for(int r=0;r<NR;++r) w_row[r]=w_base+ulong(min(o0+r,a.no-1))*per;
        float acc[NR];
        for(int r=0;r<NR;++r) acc[r]=0.0f;
        for(int start=int(lane)*16;start<a.ni;start+=32*16) {
            device const uchar* block=x+ulong(start>>5)*36ul;
            const float dx=float(*reinterpret_cast<device const half*>(block));
            device const char4* q=reinterpret_cast<device const char4*>(block+4+(start&16));
            short4 qv[4], nqv[4];
            qv[0]=short4(q[0]); qv[1]=short4(q[1]); qv[2]=short4(q[2]); qv[3]=short4(q[3]);
            if(Lut::kHasLut) { nqv[0]=-qv[0]; nqv[1]=-qv[1]; nqv[2]=-qv[2]; nqv[3]=-qv[3]; }
            short xsum=0;
            if(DotTg::kSum) {
                const short4 s=(qv[0]+qv[1])+(qv[2]+qv[3]);
                xsum=(s.x+s.y)+(s.z+s.w);
            }
            const short il=short((start%QK)>>4);
            const int sb=start/QK;
            for(int r=0;r<NR;++r) acc[r]+=DotTg::run(w_row[r]+sb,il,dx,qv,nqv,xsum,lut);
        }
        for(int r=0;r<NR;++r) {
            const float sum=simd_sum(acc[r]);
            if(lane==0u && o0+r<a.no) out_y[ulong(row)*a.ystride+o0+r]=sum;
        }
        return;
    }

    device const Block* weights=w_base+ulong(o0)*per;
    for(int c0=s0;c0<s1;c0+=8) {
        const int m=min(8,s1-c0);
        int slots[8];
        ulong xoffs[8];
        for(int c=0;c<8;++c) {
            if(c>=m) break;
            slots[c]=grp->member[c0+c];
            xoffs[c]=ulong(uint(slots[c])/uint(a.every))*a.xstride;
        }
        for(int r=0;r<NR;++r) {
            if(o0+r>=a.no) break;
            float acc[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            device const Block* wr=weights+ulong(r)*per;
            for(int start=int(lane)*16;start<a.ni;start+=32*16) {
                const short il=short((start%QK)>>4);
                float4 w4[4]; float kw=0.f, mw=0.f;
                Split::decode(wr+(start/QK),il,w4,kw,mw,lut);
                for(int c=0;c<8;++c) {
                    if(c>=m) break;
                    device const uchar* block=xbase+xoffs[c]+ulong(start>>5)*36ul;
                    const float dx=float(*reinterpret_cast<device const half*>(block));
                    device const char4* q=reinterpret_cast<device const char4*>(block+4+(start&16));
                    acc[c]+=Split::apply(w4,kw,mw,dx,q);
                }
            }
            for(int c=0;c<8;++c) {
                if(c>=m) break;
                const float sum=simd_sum(acc[c]);
                if(lane==0u) out_y[ulong(slots[c])*a.ystride+o0+r]=sum;
            }
        }
    }
}
#define MULK1G(name,QK,LUT,NSG,NR) template [[host_name("poly_mul_" #name "_k1g")]] kernel decltype(poly_mul_k1g<block_##name,QK,LUT,dot_##name##_tg,grp_split_##name,NSG,NR>) poly_mul_k1g<block_##name,QK,LUT,dot_##name##_tg,grp_split_##name,NSG,NR>;
MULK1G(nvfp4,64,lut_none,1,4) MULK1G(q4_K,256,lut_none,4,4)
MULK1G(iq2_s,256,lut_iq2_s,8,8) MULK1G(iq2_xs,256,lut_iq2_xs,8,8) MULK1G(iq3_xxs,256,lut_iq3_xxs,8,8)
MULR2_(q6_K,256,split_q6_K,4,8,"")
MULR2(nvfp4,64,split_nvfp4)
#define MUL_(name,QK,DOT,NR,SUFFIX) template [[host_name("poly_mul_" #name SUFFIX)]] kernel decltype(poly_mul<block_##name,QK,dequantize_##name<float4x4>,DOT,NR>) poly_mul<block_##name,QK,dequantize_##name<float4x4>,DOT,NR>; \
    template [[host_name("poly_mulr_" #name SUFFIX)]] kernel decltype(poly_mulr<block_##name,QK,dequantize_##name<float4x4>,DOT,NR>) poly_mulr<block_##name,QK,dequantize_##name<float4x4>,DOT,NR>;
#define MUL(name,QK) MUL_(name,QK,dot_##name,4,"") MUL_(name,QK,dot_##name,1,"_1")
#define DEQDOT(name,QK) typedef DeqDot<block_##name,dequantize_##name<float4x4>> dot_##name;
#define MV_TYPES(M) M(q4_0,32) M(q4_1,32) M(q5_0,32) M(q5_1,32) M(q8_0,32) M(q2_0,64) M(mxfp4,32) M(nvfp4,64) \
    M(q2_K,256) M(q3_K,256) M(q4_K,256) M(q5_K,256) M(q6_K,256) M(iq2_xxs,256) M(iq2_xs,256) M(iq3_xxs,256) M(iq1_s,256) \
    M(iq4_nl,32) M(iq3_s,256) M(iq2_s,256) M(iq4_xs,256) M(iq1_m,256)
#define MV_TYPES_DEQ(M) M(q4_0,32) M(q4_1,32) M(q5_0,32) M(q5_1,32) M(mxfp4,32) M(q2_K,256) M(q3_K,256) \
    M(iq4_nl,32) M(iq3_s,256) M(iq4_xs,256) M(iq1_m,256)
MV_TYPES_DEQ(DEQDOT)
MV_TYPES(MUL)
#define DEQSPLIT(name,QK) typedef SplitDeq<block_##name,dequantize_##name<float4x4>> split_##name; MULR2(name,QK,split_##name)
MV_TYPES_DEQ(DEQSPLIT)
DEQSPLIT(iq2_xs,256) DEQSPLIT(iq3_xxs,256)
// High-occupancy 4-SIMD-group (128 threads/TG) Q8_0 matvec with float4 FMA for small n_out (< 512) and large n_in (>= 2048).
static inline float4 load_q8_float4(device const ushort* wq) {
    const char2 c0=as_type<char2>(wq[0]), c1=as_type<char2>(wq[1]);
    return float4(float(c0.x),float(c0.y),float(c1.x),float(c1.y));
}
kernel void poly_mul_q8_0_k4(constant QArgs& a [[buffer(0)]],uint3 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[4];
    const uint warp=tid>>5u, lane=tid&31u;
    uint gx=group.x, mj=0;
    device const uchar* w=static_cast<device const uchar*>(a.p[0]);
    device const uchar* x=static_cast<device const uchar*>(a.p[1]);
    device float* out_y=static_cast<device float*>(a.p[2]);
    if(a.kind==9) {
        constant uint* outputs=reinterpret_cast<constant uint*>(&a.stride);
        while(mj+1<uint(a.count) && gx>=outputs[mj]) gx-=outputs[mj++];
        w=static_cast<device const uchar*>(a.p[3*mj]);
        x=static_cast<device const uchar*>(a.p[3*mj+1]);
        out_y=static_cast<device float*>(a.p[3*mj+2]);
    }
    const ulong per=ulong(a.ni>>5);
    device const block_q8_0* row_w=reinterpret_cast<device const block_q8_0*>(w)+ulong(gx)*per;
    float acc=0.0f;
    for(int start=int(tid)*16; start<a.ni; start+=128*16) {
        device const uchar* xb=x+ulong(start>>5)*36ul;
        const float dx=float(*reinterpret_cast<device const half*>(xb));
        device const char4* xq=reinterpret_cast<device const char4*>(xb+4+(start&16));
        device const block_q8_0* wb=row_w+(start>>5);
        device const ushort* wq=reinterpret_cast<device const ushort*>(wb->qs+(start&16));
        const float s=dot(load_q8_float4(wq+0),float4(xq[0]))+dot(load_q8_float4(wq+2),float4(xq[1]))+
                      dot(load_q8_float4(wq+4),float4(xq[2]))+dot(load_q8_float4(wq+6),float4(xq[3]));
        acc=fma(float(wb->d)*dx,s,acc);
    }
    const float ws=simd_sum(acc);
    if(lane==0u) partial[warp]=ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0u) out_y[gx]=(partial[0]+partial[1])+(partial[2]+partial[3]);
}
template<int MAXR>
kernel void poly_mulr2_q8_0_k4_t(constant QArgs& a [[buffer(0)]],uint3 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[MAXR][4];
    const uint warp=tid>>5u, lane=tid&31u;
    uint gx=group.x, mj=0;
    int no=a.no;
    const int rows=a.rows;
    device const uchar* w0=static_cast<device const uchar*>(a.p[0]);
    device const uchar* x0=static_cast<device const uchar*>(a.p[1]);
    device float* out_y=static_cast<device float*>(a.p[2]);
    ulong xstride=a.xstride, ystride=a.ystride;
    if(a.kind==9) {
        constant uint* outputs=reinterpret_cast<constant uint*>(&a.stride);
        while(mj+1<uint(a.count) && gx>=outputs[mj]) gx-=outputs[mj++];
        w0=static_cast<device const uchar*>(a.p[3*mj]);
        x0=static_cast<device const uchar*>(a.p[3*mj+1]);
        out_y=static_cast<device float*>(a.p[3*mj+2]);
        no=int(outputs[mj]);
        xstride=ulong(a.ni>>5)*36ul;
        ystride=ulong(no);
    }
    const ulong per=ulong(a.ni>>5);
    device const block_q8_0* row_w=reinterpret_cast<device const block_q8_0*>(w0)+ulong(gx)*per;
    float acc[MAXR];
    for(int t=0;t<MAXR;++t) acc[t]=0.0f;
    for(int start=int(tid)*16; start<a.ni; start+=128*16) {
        device const block_q8_0* wb=row_w+(start>>5);
        device const ushort* wq=reinterpret_cast<device const ushort*>(wb->qs+(start&16));
        const float4 w0v=load_q8_float4(wq+0), w1v=load_q8_float4(wq+2),
                     w2v=load_q8_float4(wq+4), w3v=load_q8_float4(wq+6);
        const float dw=float(wb->d);
        for(int t=0;t<MAXR;++t) {
            if(t>=rows) break;
            device const uchar* xb=x0+ulong(t)*xstride+ulong(start>>5)*36ul;
            const float dx=float(*reinterpret_cast<device const half*>(xb));
            device const char4* xq=reinterpret_cast<device const char4*>(xb+4+(start&16));
            const float s=dot(w0v,float4(xq[0]))+dot(w1v,float4(xq[1]))+
                          dot(w2v,float4(xq[2]))+dot(w3v,float4(xq[3]));
            acc[t]=fma(dw*dx,s,acc[t]);
        }
    }
    for(int t=0;t<MAXR;++t) {
        if(t>=rows) break;
        const float ws=simd_sum(acc[t]);
        if(lane==0u) partial[t][warp]=ws;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<uint(rows)) out_y[ulong(tid)*ystride+gx]=(partial[tid][0]+partial[tid][1])+(partial[tid][2]+partial[tid][3]);
}
template [[host_name("poly_mulr2_q8_0_k4r4")]] kernel decltype(poly_mulr2_q8_0_k4_t<4>) poly_mulr2_q8_0_k4_t<4>;
template [[host_name("poly_mulr2_q8_0_k4r8")]] kernel decltype(poly_mulr2_q8_0_k4_t<8>) poly_mulr2_q8_0_k4_t<8>;

// Bit-exact 64-K tiled simdgroup_half8x8 -> simdgroup_float8x8 hardware MMA for Q5_K (rows=5..8, n_out>=2048):
// Q5_K weight integers (0..31) and Q8_1 input integers (-127..127) are 100% exact in FP16; MMA accumulates in FP32.
static inline half mma_q5_el(uchar qs, uchar qh, uint q_sh, uchar ul) {
    return half(int((qs >> q_sh) & 0x0Fu) + ((qh & ul) ? 16 : 0));
}

kernel void poly_mulr2_q5_K_mma(constant QArgs& a [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half  sx[8][64];
    threadgroup float sdx[2][8];
    threadgroup float sqs[2][8];

    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    const int rows = a.rows;
    const int nb = a.ni >> 5;
    uint rt = group.x * 4u + sg;
    uint mj = 0;
    int no = a.no;
    device const uchar* w0 = static_cast<device const uchar*>(a.p[0]);
    device const uchar* x_shared = static_cast<device const uchar*>(a.p[1]);
    device float* out_y = static_cast<device float*>(a.p[2]);
    ulong xstride = a.xstride, ystride = a.ystride;
    if (a.kind == 9) {
        constant uint* outputs = reinterpret_cast<constant uint*>(&a.stride);
        uint rrow = rt * 8u;
        while (mj + 1 < uint(a.count) && rrow >= outputs[mj]) rrow -= outputs[mj++];
        rt = rrow >> 3u;
        w0 = static_cast<device const uchar*>(a.p[3 * mj]);
        out_y = static_cast<device float*>(a.p[3 * mj + 2]);
        no = int(outputs[mj]);
        xstride = ulong(nb) * 36ul;
        ystride = ulong(no);
    }
    const int row = int(rt * 8u + fm);
    const int r_safe = min(row, no - 1);
    const bool valid_sg = int(rt * 8u) < no;

    float acc0 = 0.0f, acc1 = 0.0f;
    device const block_q5_K* rw5k = reinterpret_cast<device const block_q5_K*>(w0) + ulong(r_safe) * ulong(nb >> 3);

    for (int b0 = 0; b0 < nb; b0 += 2) {
        for (int sub = 0; sub < 2; ++sub) {
            const int b = b0 + sub;
            for (uint pass = 0; pass < 2u; ++pass) {
                const uint t = sg + pass * 4u;
                if (int(t) < rows) {
                    device const uchar* xb = x_shared + ulong(t) * xstride + ulong(b) * 36ul;
                    if (lane == 0u) sdx[sub][t] = float(*reinterpret_cast<device const half*>(xb));
                    const char qv = reinterpret_cast<device const char*>(xb + 4)[lane];
                    sx[t][sub * 32u + lane] = half(qv);
                    const float qs = simd_sum(float(qv));
                    if (lane == 0u) sqs[sub][t] = qs;
                } else {
                    sx[t][sub * 32u + lane] = half(0);
                    if (lane == 0u) { sdx[sub][t] = 0.0f; sqs[sub][t] = 0.0f; }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_sg) {
            for (int sub = 0; sub < 2; ++sub) {
                const int b = b0 + sub;
                const uint kbase = uint(sub) * 32u;
                simdgroup_half8x8 B0, B1, B2, B3;
                simdgroup_load(B0, &sx[0][kbase + 0u],  64, ulong2(0, 0), true);
                simdgroup_load(B1, &sx[0][kbase + 8u],  64, ulong2(0, 0), true);
                simdgroup_load(B2, &sx[0][kbase + 16u], 64, ulong2(0, 0), true);
                simdgroup_load(B3, &sx[0][kbase + 24u], 64, ulong2(0, 0), true);
                device const block_q5_K* blk = rw5k + (b >> 3);
                const uint ib32 = uint(b & 7);
                const short is = short((ib32 >> 1u) * 2u), hi_nib = short(ib32 & 1u);
                const uchar2 sc = get_scale_min_k4_just2(is, hi_nib, blk->scales);
                const float dl = float(blk->d) * float(sc[0]), ml = float(blk->dmin) * float(sc[1]);
                const uchar ul = uchar(1u << ib32);
                const uint q_sh = hi_nib ? 4u : 0u;
                device const uchar* qs_p = blk->qs + 32u * (ib32 >> 1u);
                device const uchar* qh_p = blk->qh;
                const uchar2 l0 = as_type<uchar2>(*reinterpret_cast<device const ushort*>(qs_p + fn));
                const uchar2 h0 = as_type<uchar2>(*reinterpret_cast<device const ushort*>(qh_p + fn));
                const uchar2 l1 = as_type<uchar2>(*reinterpret_cast<device const ushort*>(qs_p + 8u + fn));
                const uchar2 h1 = as_type<uchar2>(*reinterpret_cast<device const ushort*>(qh_p + 8u + fn));
                const uchar2 l2 = as_type<uchar2>(*reinterpret_cast<device const ushort*>(qs_p + 16u + fn));
                const uchar2 h2 = as_type<uchar2>(*reinterpret_cast<device const ushort*>(qh_p + 16u + fn));
                const uchar2 l3 = as_type<uchar2>(*reinterpret_cast<device const ushort*>(qs_p + 24u + fn));
                const uchar2 h3 = as_type<uchar2>(*reinterpret_cast<device const ushort*>(qh_p + 24u + fn));
                simdgroup_half8x8 A0, A1, A2, A3;
                A0.thread_elements()[0] = mma_q5_el(l0.x, h0.x, q_sh, ul);
                A0.thread_elements()[1] = mma_q5_el(l0.y, h0.y, q_sh, ul);
                A1.thread_elements()[0] = mma_q5_el(l1.x, h1.x, q_sh, ul);
                A1.thread_elements()[1] = mma_q5_el(l1.y, h1.y, q_sh, ul);
                A2.thread_elements()[0] = mma_q5_el(l2.x, h2.x, q_sh, ul);
                A2.thread_elements()[1] = mma_q5_el(l2.y, h2.y, q_sh, ul);
                A3.thread_elements()[0] = mma_q5_el(l3.x, h3.x, q_sh, ul);
                A3.thread_elements()[1] = mma_q5_el(l3.y, h3.y, q_sh, ul);
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(C, A0, B0, C);
                simdgroup_multiply_accumulate(C, A1, B1, C);
                simdgroup_multiply_accumulate(C, A2, B2, C);
                simdgroup_multiply_accumulate(C, A3, B3, C);
                acc0 = fma(sdx[sub][fn],      fma(dl, C.thread_elements()[0], -ml * sqs[sub][fn]),      acc0);
                acc1 = fma(sdx[sub][fn + 1u], fma(dl, C.thread_elements()[1], -ml * sqs[sub][fn + 1u]), acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < no) {
        if (int(fn) < rows)      out_y[ulong(fn) * ystride + row] = acc0;
        if (int(fn + 1u) < rows) out_y[ulong(fn + 1u) * ystride + row] = acc1;
    }
}

static inline bool map_fast_group(constant QArgs& a, uint gsg, uint nr,
                                  thread device const uchar*& w0, thread device const uchar*& x0,
                                  thread device float*& out_y, thread int& no, thread int& o0,
                                  thread ulong& xstride, thread ulong& ystride) {
    if (a.kind == 9) {
        constant uint* outputs = reinterpret_cast<constant uint*>(&a.stride);
        uint mj = 0;
        while (mj < uint(a.count)) {
            const uint nsg_j = (outputs[mj] + nr - 1u) / nr;
            if (gsg < nsg_j) break;
            gsg -= nsg_j;
            ++mj;
        }
        if (mj >= uint(a.count)) return false;
        w0 = static_cast<device const uchar*>(a.p[3 * mj]);
        x0 = static_cast<device const uchar*>(a.p[3 * mj + 1]);
        out_y = static_cast<device float*>(a.p[3 * mj + 2]);
        no = int(outputs[mj]);
        o0 = int(gsg * nr);
        xstride = ulong(a.ni >> 5) * 36ul;
        ystride = ulong(no);
        return true;
    }
    w0 = static_cast<device const uchar*>(a.p[0]);
    x0 = static_cast<device const uchar*>(a.p[1]);
    out_y = static_cast<device float*>(a.p[2]);
    no = a.no;
    o0 = int(gsg * nr);
    xstride = a.xstride;
    ystride = a.ystride;
    return o0 < no;
}

static inline void set_sg_h2(thread simdgroup_half8x8& m, half2 h) {
    m.thread_elements()[0] = h.x;
    m.thread_elements()[1] = h.y;
}

// 256-K superblock-tiled lossless simdgroup_half8x8 -> simdgroup_float8x8 MMA for Q4_K (rows=2..8).
// Uses char4 -> half2 bit-permuted sx fill (16 sub-blocks/iter across 4 SGs!) and NT output tiles of 8 rows/SG
// so B loads, sdx/ssx loads, and barriers are amortized across NT*8*NSG output rows!
template<int NSG, int NT>
kernel void poly_mulr2_q4_K_mma256_t(constant QArgs& a [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half  sx[8][264];
    threadgroup float sdx[8][8];
    threadgroup float ssx[8][8];

    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint q_lane_off = fn * 4u; // fn in {0,2,4,6} -> byte offset {0,8,16,24}
    const uint sub_in_sg = lane >> 3u;
    const uint k4 = lane & 7u;
    const uint perm_base = ((k4 & 1u) << 4u) | (k4 & 6u);

    const int rows = a.rows;
    const int nb = a.ni >> 8;
    device const uchar* x_shared = static_cast<device const uchar*>(a.p[1]);
    const ulong xstride = (a.kind == 9) ? ulong(a.ni >> 5) * 36ul : a.xstride;

    device const uchar* w0 = nullptr;
    device const uchar* x_tmp = nullptr;
    device float* out_y = nullptr;
    int no = 0, o0 = 0;
    ulong xst_tmp = 0, ystride = 0;
    const bool valid_sg = map_fast_group(a, group.x * uint(NSG) + sg, uint(NT * 8), w0, x_tmp, out_y, no, o0, xst_tmp, ystride);

    device const block_q4_K* w_row[NT];
#pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt) {
        const int r_safe = valid_sg ? min(o0 + nt * 8 + int(fm), no - 1) : 0;
        w_row[nt] = valid_sg ? (reinterpret_cast<device const block_q4_K*>(w0) + ulong(r_safe) * ulong(nb)) : nullptr;
    }

    for (uint t = uint(rows); t < 8u; ++t) {
        for (uint k = tid; k < 256u; k += uint(NSG * 32)) sx[t][k] = half(0);
        if (tid < 8u) { sdx[tid][t] = 0.0f; ssx[tid][t] = 0.0f; }
    }

    float acc0[NT], acc1[NT];
#pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt) { acc0[nt] = 0.0f; acc1[nt] = 0.0f; }

    const uint total_blks = uint(rows) * 8u;
    const uint blks_per_iter = uint(NSG * 4);

    for (int ib = 0; ib < nb; ++ib) {
        for (uint idx = sg * 4u + sub_in_sg; idx < total_blks; idx += blks_per_iter) {
            const uint t = idx >> 3u, sub = idx & 7u;
            device const uchar* xb = x_shared + ulong(t) * xstride + ulong(ib * 8 + int(sub)) * 36ul;
            const char4 q4 = *reinterpret_cast<device const char4*>(xb + 4u + k4 * 4u);
            const uint sb = sub * 32u + perm_base;
            *reinterpret_cast<threadgroup half2*>(&sx[t][sb])      = half2(half(q4.x), half(q4.y));
            *reinterpret_cast<threadgroup half2*>(&sx[t][sb + 8u]) = half2(half(q4.z), half(q4.w));
            int s = (int(q4.x) + int(q4.y)) + (int(q4.z) + int(q4.w));
            s += simd_shuffle_xor(s, 1);
            s += simd_shuffle_xor(s, 2);
            s += simd_shuffle_xor(s, 4);
            if (k4 == 0u) {
                const float dx = float(*reinterpret_cast<device const half*>(xb));
                sdx[sub][t] = dx;
                ssx[sub][t] = dx * float(s);
            }
        }
        if (NSG == 1) simdgroup_barrier(mem_flags::mem_threadgroup);
        else threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_sg) {
            float d_v[NT], dm_v[NT];
            uint sc0[NT], sc1[NT], sc2[NT];
#pragma clang loop unroll(full)
            for (int nt = 0; nt < NT; ++nt) {
                device const block_q4_K* blk = w_row[nt] + ib;
                d_v[nt] = float(blk->d); dm_v[nt] = -float(blk->dmin);
                device const uint* sc_u = reinterpret_cast<device const uint*>(blk->scales);
                sc0[nt] = sc_u[0]; sc1[nt] = sc_u[1]; sc2[nt] = sc_u[2];
            }
#pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                uint2 qw[NT];
#pragma clang loop unroll(full)
                for (int nt = 0; nt < NT; ++nt)
                    qw[nt] = *reinterpret_cast<device const uint2*>((w_row[nt] + ib)->qs + g * 32 + q_lane_off);
                {
                    const uint sub = uint(2 * g);
                    const uint kbase = uint(g * 64);
                    simdgroup_half8x8 B0, B1, B2, B3;
                    simdgroup_load(B0, &sx[0][kbase + 0u],  264, ulong2(0, 0), true);
                    simdgroup_load(B1, &sx[0][kbase + 8u],  264, ulong2(0, 0), true);
                    simdgroup_load(B2, &sx[0][kbase + 16u], 264, ulong2(0, 0), true);
                    simdgroup_load(B3, &sx[0][kbase + 24u], 264, ulong2(0, 0), true);
                    const float dx0 = sdx[sub][fn], dx1 = sdx[sub][fn + 1u];
                    const float sx0 = ssx[sub][fn], sx1 = ssx[sub][fn + 1u];
#pragma clang loop unroll(full)
                    for (int nt = 0; nt < NT; ++nt) {
                        uint sl, ml_u;
                        if (g == 0)      { sl = sc0[nt] & 0x3fu; ml_u = sc1[nt] & 0x3fu; }
                        else if (g == 1) { sl = (sc0[nt] >> 16u) & 0x3fu; ml_u = (sc1[nt] >> 16u) & 0x3fu; }
                        else if (g == 2) { sl = (sc2[nt] & 0xfu) | ((sc0[nt] & 0xc0u) >> 2u); ml_u = ((sc2[nt] >> 4u) & 0xfu) | ((sc1[nt] & 0xc0u) >> 2u); }
                        else             { sl = ((sc2[nt] >> 16u) & 0xfu) | ((sc0[nt] >> 18u) & 0x30u); ml_u = ((sc2[nt] >> 20u) & 0xfu) | ((sc1[nt] >> 18u) & 0x30u); }
                        const half4 h0 = half4(as_type<uchar4>(qw[nt].x & 0x0F0F0F0Fu));
                        const half4 h1 = half4(as_type<uchar4>(qw[nt].y & 0x0F0F0F0Fu));
                        simdgroup_half8x8 A0, A1, A2, A3;
                        set_sg_h2(A0, h0.xy); set_sg_h2(A1, h0.zw);
                        set_sg_h2(A2, h1.xy); set_sg_h2(A3, h1.zw);
                        simdgroup_float8x8 C;
                        simdgroup_multiply(C, A0, B0);
                        simdgroup_multiply_accumulate(C, A1, B1, C);
                        simdgroup_multiply_accumulate(C, A2, B2, C);
                        simdgroup_multiply_accumulate(C, A3, B3, C);
                        const float dl = d_v[nt] * float(sl), ml = dm_v[nt] * float(ml_u);
                        acc0[nt] = fma(dl, dx0 * C.thread_elements()[0], fma(ml, sx0, acc0[nt]));
                        acc1[nt] = fma(dl, dx1 * C.thread_elements()[1], fma(ml, sx1, acc1[nt]));
                    }
                }
                {
                    const uint sub = uint(2 * g + 1);
                    const uint kbase = uint(g * 64 + 32);
                    simdgroup_half8x8 B0, B1, B2, B3;
                    simdgroup_load(B0, &sx[0][kbase + 0u],  264, ulong2(0, 0), true);
                    simdgroup_load(B1, &sx[0][kbase + 8u],  264, ulong2(0, 0), true);
                    simdgroup_load(B2, &sx[0][kbase + 16u], 264, ulong2(0, 0), true);
                    simdgroup_load(B3, &sx[0][kbase + 24u], 264, ulong2(0, 0), true);
                    const float dx0 = sdx[sub][fn], dx1 = sdx[sub][fn + 1u];
                    const float sx0 = ssx[sub][fn], sx1 = ssx[sub][fn + 1u];
#pragma clang loop unroll(full)
                    for (int nt = 0; nt < NT; ++nt) {
                        uint sh, mh_u;
                        if (g == 0)      { sh = (sc0[nt] >> 8u) & 0x3fu; mh_u = (sc1[nt] >> 8u) & 0x3fu; }
                        else if (g == 1) { sh = (sc0[nt] >> 24u) & 0x3fu; mh_u = (sc1[nt] >> 24u) & 0x3fu; }
                        else if (g == 2) { sh = ((sc2[nt] >> 8u) & 0xfu) | ((sc0[nt] >> 10u) & 0x30u); mh_u = ((sc2[nt] >> 12u) & 0xfu) | ((sc1[nt] >> 10u) & 0x30u); }
                        else             { sh = ((sc2[nt] >> 24u) & 0xfu) | ((sc0[nt] >> 26u) & 0x30u); mh_u = ((sc2[nt] >> 28u) & 0xfu) | ((sc1[nt] >> 26u) & 0x30u); }
                        const half4 h0 = half4(as_type<uchar4>((qw[nt].x >> 4u) & 0x0F0F0F0Fu));
                        const half4 h1 = half4(as_type<uchar4>((qw[nt].y >> 4u) & 0x0F0F0F0Fu));
                        simdgroup_half8x8 A0, A1, A2, A3;
                        set_sg_h2(A0, h0.xy); set_sg_h2(A1, h0.zw);
                        set_sg_h2(A2, h1.xy); set_sg_h2(A3, h1.zw);
                        simdgroup_float8x8 C;
                        simdgroup_multiply(C, A0, B0);
                        simdgroup_multiply_accumulate(C, A1, B1, C);
                        simdgroup_multiply_accumulate(C, A2, B2, C);
                        simdgroup_multiply_accumulate(C, A3, B3, C);
                        const float dl = d_v[nt] * float(sh), ml = dm_v[nt] * float(mh_u);
                        acc0[nt] = fma(dl, dx0 * C.thread_elements()[0], fma(ml, sx0, acc0[nt]));
                        acc1[nt] = fma(dl, dx1 * C.thread_elements()[1], fma(ml, sx1, acc1[nt]));
                    }
                }
            }
        }
        if (ib + 1 < nb) {
            if (NSG == 1) simdgroup_barrier(mem_flags::mem_threadgroup);
            else threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (valid_sg) {
#pragma clang loop unroll(full)
        for (int nt = 0; nt < NT; ++nt) {
            const int row = o0 + nt * 8 + int(fm);
            if (row < no) {
                if (int(fn) < rows)      out_y[ulong(fn) * ystride + row] = acc0[nt];
                if (int(fn + 1u) < rows) out_y[ulong(fn + 1u) * ystride + row] = acc1[nt];
            }
        }
    }
}
template [[host_name("poly_mulr2_q4_K_mma256")]]    kernel decltype(poly_mulr2_q4_K_mma256_t<4, 2>) poly_mulr2_q4_K_mma256_t<4, 2>;

// 256-K superblock-tiled lossless simdgroup_half8x8 -> simdgroup_float8x8 MMA for Q5_K (rows=2..8).
// Reads blk->qh/scales ONCE per superblock and blk->qs ONCE per 64-elem group via contiguous uint2 loads.
template<int NSG, int NT>
kernel void poly_mulr2_q5_K_mma256_t(constant QArgs& a [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half  sx[8][264];
    threadgroup float sdx[8][8];
    threadgroup float ssx[8][8];

    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint q_lane_off = fn * 4u;
    const uint sub_in_sg = lane >> 3u;
    const uint k4 = lane & 7u;
    const uint perm_base = ((k4 & 1u) << 4u) | (k4 & 6u);

    const int rows = a.rows;
    const int nb = a.ni >> 8;
    device const uchar* x_shared = static_cast<device const uchar*>(a.p[1]);
    const ulong xstride = (a.kind == 9) ? ulong(a.ni >> 5) * 36ul : a.xstride;

    device const uchar* w0 = nullptr;
    device const uchar* x_tmp = nullptr;
    device float* out_y = nullptr;
    int no = 0, o0 = 0;
    ulong xst_tmp = 0, ystride = 0;
    const bool valid_sg = map_fast_group(a, group.x * uint(NSG) + sg, uint(NT * 8), w0, x_tmp, out_y, no, o0, xst_tmp, ystride);

    device const block_q5_K* w_row[NT];
#pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt) {
        const int r_safe = valid_sg ? min(o0 + nt * 8 + int(fm), no - 1) : 0;
        w_row[nt] = valid_sg ? (reinterpret_cast<device const block_q5_K*>(w0) + ulong(r_safe) * ulong(nb)) : nullptr;
    }

    for (uint t = uint(rows); t < 8u; ++t) {
        for (uint k = tid; k < 256u; k += uint(NSG * 32)) sx[t][k] = half(0);
        if (tid < 8u) { sdx[tid][t] = 0.0f; ssx[tid][t] = 0.0f; }
    }

    float acc0[NT], acc1[NT];
#pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt) { acc0[nt] = 0.0f; acc1[nt] = 0.0f; }

    const uint total_blks = uint(rows) * 8u;
    const uint blks_per_iter = uint(NSG * 4);

    for (int ib = 0; ib < nb; ++ib) {
        for (uint idx = sg * 4u + sub_in_sg; idx < total_blks; idx += blks_per_iter) {
            const uint t = idx >> 3u, sub = idx & 7u;
            device const uchar* xb = x_shared + ulong(t) * xstride + ulong(ib * 8 + int(sub)) * 36ul;
            const char4 q4 = *reinterpret_cast<device const char4*>(xb + 4u + k4 * 4u);
            const uint sb = sub * 32u + perm_base;
            *reinterpret_cast<threadgroup half2*>(&sx[t][sb])      = half2(half(q4.x), half(q4.y));
            *reinterpret_cast<threadgroup half2*>(&sx[t][sb + 8u]) = half2(half(q4.z), half(q4.w));
            int s = (int(q4.x) + int(q4.y)) + (int(q4.z) + int(q4.w));
            s += simd_shuffle_xor(s, 1);
            s += simd_shuffle_xor(s, 2);
            s += simd_shuffle_xor(s, 4);
            if (k4 == 0u) {
                const float dx = float(*reinterpret_cast<device const half*>(xb));
                sdx[sub][t] = dx;
                ssx[sub][t] = dx * float(s);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_sg) {
            float d_v[NT], dm_v[NT];
            uint sc0[NT], sc1[NT], sc2[NT];
            uint2 qh[NT];
#pragma clang loop unroll(full)
            for (int nt = 0; nt < NT; ++nt) {
                device const block_q5_K* blk = w_row[nt] + ib;
                d_v[nt] = float(blk->d); dm_v[nt] = -float(blk->dmin);
                device const uint* sc_u = reinterpret_cast<device const uint*>(blk->scales);
                sc0[nt] = sc_u[0]; sc1[nt] = sc_u[1]; sc2[nt] = sc_u[2];
                qh[nt] = *reinterpret_cast<device const uint2*>(blk->qh + q_lane_off);
            }
#pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                uint2 qw[NT];
#pragma clang loop unroll(full)
                for (int nt = 0; nt < NT; ++nt)
                    qw[nt] = *reinterpret_cast<device const uint2*>((w_row[nt] + ib)->qs + g * 32 + q_lane_off);
                {
                    const uint sub = uint(2 * g);
                    const uint kbase = uint(g * 64);
                    simdgroup_half8x8 B0, B1, B2, B3;
                    simdgroup_load(B0, &sx[0][kbase + 0u],  264, ulong2(0, 0), true);
                    simdgroup_load(B1, &sx[0][kbase + 8u],  264, ulong2(0, 0), true);
                    simdgroup_load(B2, &sx[0][kbase + 16u], 264, ulong2(0, 0), true);
                    simdgroup_load(B3, &sx[0][kbase + 24u], 264, ulong2(0, 0), true);
                    const float dx0 = sdx[sub][fn], dx1 = sdx[sub][fn + 1u];
                    const float sx0 = ssx[sub][fn], sx1 = ssx[sub][fn + 1u];
#pragma clang loop unroll(full)
                    for (int nt = 0; nt < NT; ++nt) {
                        uint sl, ml_u;
                        if (g == 0)      { sl = sc0[nt] & 0x3fu; ml_u = sc1[nt] & 0x3fu; }
                        else if (g == 1) { sl = (sc0[nt] >> 16u) & 0x3fu; ml_u = (sc1[nt] >> 16u) & 0x3fu; }
                        else if (g == 2) { sl = (sc2[nt] & 0xfu) | ((sc0[nt] & 0xc0u) >> 2u); ml_u = ((sc2[nt] >> 4u) & 0xfu) | ((sc1[nt] & 0xc0u) >> 2u); }
                        else             { sl = ((sc2[nt] >> 16u) & 0xfu) | ((sc0[nt] >> 18u) & 0x30u); ml_u = ((sc2[nt] >> 20u) & 0xfu) | ((sc1[nt] >> 18u) & 0x30u); }
                        const uint w0 = (qw[nt].x & 0x0F0F0F0Fu) | (((qh[nt].x >> sub) & 0x01010101u) << 4u);
                        const uint w1 = (qw[nt].y & 0x0F0F0F0Fu) | (((qh[nt].y >> sub) & 0x01010101u) << 4u);
                        const half4 h0 = half4(as_type<uchar4>(w0)), h1 = half4(as_type<uchar4>(w1));
                        simdgroup_half8x8 A0, A1, A2, A3;
                        set_sg_h2(A0, h0.xy); set_sg_h2(A1, h0.zw);
                        set_sg_h2(A2, h1.xy); set_sg_h2(A3, h1.zw);
                        simdgroup_float8x8 C;
                        simdgroup_multiply(C, A0, B0);
                        simdgroup_multiply_accumulate(C, A1, B1, C);
                        simdgroup_multiply_accumulate(C, A2, B2, C);
                        simdgroup_multiply_accumulate(C, A3, B3, C);
                        const float dl = d_v[nt] * float(sl), ml = dm_v[nt] * float(ml_u);
                        acc0[nt] = fma(dl, dx0 * C.thread_elements()[0], fma(ml, sx0, acc0[nt]));
                        acc1[nt] = fma(dl, dx1 * C.thread_elements()[1], fma(ml, sx1, acc1[nt]));
                    }
                }
                {
                    const uint sub = uint(2 * g + 1);
                    const uint kbase = uint(g * 64 + 32);
                    simdgroup_half8x8 B0, B1, B2, B3;
                    simdgroup_load(B0, &sx[0][kbase + 0u],  264, ulong2(0, 0), true);
                    simdgroup_load(B1, &sx[0][kbase + 8u],  264, ulong2(0, 0), true);
                    simdgroup_load(B2, &sx[0][kbase + 16u], 264, ulong2(0, 0), true);
                    simdgroup_load(B3, &sx[0][kbase + 24u], 264, ulong2(0, 0), true);
                    const float dx0 = sdx[sub][fn], dx1 = sdx[sub][fn + 1u];
                    const float sx0 = ssx[sub][fn], sx1 = ssx[sub][fn + 1u];
#pragma clang loop unroll(full)
                    for (int nt = 0; nt < NT; ++nt) {
                        uint sh, mh_u;
                        if (g == 0)      { sh = (sc0[nt] >> 8u) & 0x3fu; mh_u = (sc1[nt] >> 8u) & 0x3fu; }
                        else if (g == 1) { sh = (sc0[nt] >> 24u) & 0x3fu; mh_u = (sc1[nt] >> 24u) & 0x3fu; }
                        else if (g == 2) { sh = ((sc2[nt] >> 8u) & 0xfu) | ((sc0[nt] >> 10u) & 0x30u); mh_u = ((sc2[nt] >> 12u) & 0xfu) | ((sc1[nt] >> 10u) & 0x30u); }
                        else             { sh = ((sc2[nt] >> 24u) & 0xfu) | ((sc0[nt] >> 26u) & 0x30u); mh_u = ((sc2[nt] >> 28u) & 0xfu) | ((sc1[nt] >> 26u) & 0x30u); }
                        const uint w0 = ((qw[nt].x >> 4u) & 0x0F0F0F0Fu) | (((qh[nt].x >> sub) & 0x01010101u) << 4u);
                        const uint w1 = ((qw[nt].y >> 4u) & 0x0F0F0F0Fu) | (((qh[nt].y >> sub) & 0x01010101u) << 4u);
                        const half4 h0 = half4(as_type<uchar4>(w0)), h1 = half4(as_type<uchar4>(w1));
                        simdgroup_half8x8 A0, A1, A2, A3;
                        set_sg_h2(A0, h0.xy); set_sg_h2(A1, h0.zw);
                        set_sg_h2(A2, h1.xy); set_sg_h2(A3, h1.zw);
                        simdgroup_float8x8 C;
                        simdgroup_multiply(C, A0, B0);
                        simdgroup_multiply_accumulate(C, A1, B1, C);
                        simdgroup_multiply_accumulate(C, A2, B2, C);
                        simdgroup_multiply_accumulate(C, A3, B3, C);
                        const float dl = d_v[nt] * float(sh), ml = dm_v[nt] * float(mh_u);
                        acc0[nt] = fma(dl, dx0 * C.thread_elements()[0], fma(ml, sx0, acc0[nt]));
                        acc1[nt] = fma(dl, dx1 * C.thread_elements()[1], fma(ml, sx1, acc1[nt]));
                    }
                }
            }
        }
        if (ib + 1 < nb) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_sg) {
#pragma clang loop unroll(full)
        for (int nt = 0; nt < NT; ++nt) {
            const int row = o0 + nt * 8 + int(fm);
            if (row < no) {
                if (int(fn) < rows)      out_y[ulong(fn) * ystride + row] = acc0[nt];
                if (int(fn + 1u) < rows) out_y[ulong(fn + 1u) * ystride + row] = acc1[nt];
            }
        }
    }
}
template [[host_name("poly_mulr2_q5_K_mma256")]]    kernel decltype(poly_mulr2_q5_K_mma256_t<4, 2>) poly_mulr2_q5_K_mma256_t<4, 2>;

// 256-K superblock-tiled lossless simdgroup_half8x8 -> simdgroup_float8x8 MMA for Q6_K (rows=3..8).
// Uses 16-element-permuted sx so each 16-elem Q6_K scale sub-block stays exact across 2 MMAs (zero scale mixing!).
template<int NSG, int NT>
kernel void poly_mulr2_q6_K_mma256_t(constant QArgs& a [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half  sx[8][264];
    threadgroup float sdx[8][8];

    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint q16_off = fn * 2u; // fn in {0,2,4,6} -> byte offset {0,4,8,12} within each 16-elem sub-block
    const uint sub_in_sg = lane >> 3u;
    const uint k4 = lane & 7u;
    const uint perm16_base = ((k4 & 4u) << 2u) | ((k4 & 3u) << 1u);

    const int rows = a.rows;
    const int nb = a.ni >> 8;
    device const uchar* x_shared = static_cast<device const uchar*>(a.p[1]);
    const ulong xstride = (a.kind == 9) ? ulong(a.ni >> 5) * 36ul : a.xstride;

    device const uchar* w0 = nullptr;
    device const uchar* x_tmp = nullptr;
    device float* out_y = nullptr;
    int no = 0, o0 = 0;
    ulong xst_tmp = 0, ystride = 0;
    const bool valid_sg = map_fast_group(a, group.x * uint(NSG) + sg, uint(NT * 8), w0, x_tmp, out_y, no, o0, xst_tmp, ystride);

    device const block_q6_K* w_row[NT];
#pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt) {
        const int r_safe = valid_sg ? min(o0 + nt * 8 + int(fm), no - 1) : 0;
        w_row[nt] = valid_sg ? (reinterpret_cast<device const block_q6_K*>(w0) + ulong(r_safe) * ulong(nb)) : nullptr;
    }

    for (uint t = uint(rows); t < 8u; ++t) {
        for (uint k = tid; k < 256u; k += uint(NSG * 32)) sx[t][k] = half(0);
        if (tid < 8u) sdx[tid][t] = 0.0f;
    }

    float acc0[NT], acc1[NT];
#pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt) { acc0[nt] = 0.0f; acc1[nt] = 0.0f; }

    const uint total_blks = uint(rows) * 8u;
    const uint blks_per_iter = uint(NSG * 4);

    for (int ib = 0; ib < nb; ++ib) {
        for (uint idx = sg * 4u + sub_in_sg; idx < total_blks; idx += blks_per_iter) {
            const uint t = idx >> 3u, sub = idx & 7u;
            device const uchar* xb = x_shared + ulong(t) * xstride + ulong(ib * 8 + int(sub)) * 36ul;
            const char4 q4 = *reinterpret_cast<device const char4*>(xb + 4u + k4 * 4u);
            const uint sb = sub * 32u + perm16_base;
            *reinterpret_cast<threadgroup half2*>(&sx[t][sb])      = half2(half(q4.x), half(q4.y));
            *reinterpret_cast<threadgroup half2*>(&sx[t][sb + 8u]) = half2(half(q4.z), half(q4.w));
            if (k4 == 0u) sdx[sub][t] = float(*reinterpret_cast<device const half*>(xb));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_sg) {
#pragma clang loop unroll(full)
            for (int p = 0; p < 2; ++p) {
#pragma clang loop unroll(full)
                for (int h16 = 0; h16 < 2; ++h16) {
                    const uint off16 = uint(h16) * 16u + q16_off;
                    uint q0v[NT], q1v[NT], qhv[NT];
                    float d_v[NT];
#pragma clang loop unroll(full)
                    for (int nt = 0; nt < NT; ++nt) {
                        device const block_q6_K* blk = w_row[nt] + ib;
                        d_v[nt] = float(blk->d);
                        q0v[nt] = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(blk->ql + 64u * uint(p) + off16)));
                        q1v[nt] = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(blk->ql + 64u * uint(p) + 32u + off16)));
                        qhv[nt] = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(blk->qh + 32u * uint(p) + off16)));
                    }
#pragma clang loop unroll(full)
                    for (int q = 0; q < 4; ++q) {
                        const uint sub = uint(p * 4 + q);
                        const uint kbase = sub * 32u + uint(h16) * 16u;
                        simdgroup_half8x8 B0, B1;
                        simdgroup_load(B0, &sx[0][kbase + 0u], 264, ulong2(0, 0), true);
                        simdgroup_load(B1, &sx[0][kbase + 8u], 264, ulong2(0, 0), true);
                        const float dx0 = sdx[sub][fn], dx1 = sdx[sub][fn + 1u];
                        const uint sc_idx = uint(p * 8 + q * 2 + h16);
#pragma clang loop unroll(full)
                        for (int nt = 0; nt < NT; ++nt) {
                            device const block_q6_K* blk = w_row[nt] + ib;
                            uint wu;
                            if (q == 0)      wu = (q0v[nt] & 0x0F0F0F0Fu) | ((qhv[nt] & 0x03030303u) << 4u);
                            else if (q == 1) wu = (q1v[nt] & 0x0F0F0F0Fu) | ((qhv[nt] & 0x0C0C0C0Cu) << 2u);
                            else if (q == 2) wu = ((q0v[nt] >> 4u) & 0x0F0F0F0Fu) | (qhv[nt] & 0x30303030u);
                            else             wu = ((q1v[nt] >> 4u) & 0x0F0F0F0Fu) | ((qhv[nt] & 0xC0C0C0C0u) >> 2u);
                            const half4 hv = half4(as_type<char4>(wu) - char4(32));
                            simdgroup_half8x8 A0, A1;
                            set_sg_h2(A0, hv.xy); set_sg_h2(A1, hv.zw);
                            simdgroup_float8x8 C;
                            simdgroup_multiply(C, A0, B0);
                            simdgroup_multiply_accumulate(C, A1, B1, C);
                            const float ds = d_v[nt] * float(blk->scales[sc_idx]);
                            acc0[nt] = fma(ds * dx0, C.thread_elements()[0], acc0[nt]);
                            acc1[nt] = fma(ds * dx1, C.thread_elements()[1], acc1[nt]);
                        }
                    }
                }
            }
        }
        if (ib + 1 < nb) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_sg) {
#pragma clang loop unroll(full)
        for (int nt = 0; nt < NT; ++nt) {
            const int row = o0 + nt * 8 + int(fm);
            if (row < no) {
                if (int(fn) < rows)      out_y[ulong(fn) * ystride + row] = acc0[nt];
                if (int(fn + 1u) < rows) out_y[ulong(fn + 1u) * ystride + row] = acc1[nt];
            }
        }
    }
}
template [[host_name("poly_mulr2_q6_K_mma256")]]    kernel decltype(poly_mulr2_q6_K_mma256_t<4, 2>) poly_mulr2_q6_K_mma256_t<4, 2>;

// 256-K tiled lossless simdgroup_half8x8 -> simdgroup_float8x8 MMA for Q8_0 (rows=4..8, ni % 256 == 0).
template<int NSG, int NT>
kernel void poly_mulr2_q8_0_mma256_t(constant QArgs& a [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half  sx[8][264];
    threadgroup float sdx[8][8];

    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint q_lane_off = fn * 4u;
    const uint sub_in_sg = lane >> 3u;
    const uint k4 = lane & 7u;
    const uint perm_base = ((k4 & 1u) << 4u) | (k4 & 6u);

    const int rows = a.rows;
    const int nb32 = a.ni >> 5;
    const int nb256 = a.ni >> 8;
    device const uchar* x_shared = static_cast<device const uchar*>(a.p[1]);
    const ulong xstride = (a.kind == 9) ? ulong(nb32) * 36ul : a.xstride;

    device const uchar* w0 = nullptr;
    device const uchar* x_tmp = nullptr;
    device float* out_y = nullptr;
    int no = 0, o0 = 0;
    ulong xst_tmp = 0, ystride = 0;
    const bool valid_sg = map_fast_group(a, group.x * uint(NSG) + sg, uint(NT * 8), w0, x_tmp, out_y, no, o0, xst_tmp, ystride);

    device const block_q8_0* w_row[NT];
#pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt) {
        const int r_safe = valid_sg ? min(o0 + nt * 8 + int(fm), no - 1) : 0;
        w_row[nt] = valid_sg ? (reinterpret_cast<device const block_q8_0*>(w0) + ulong(r_safe) * ulong(nb32)) : nullptr;
    }

    for (uint t = uint(rows); t < 8u; ++t) {
        for (uint k = tid; k < 256u; k += uint(NSG * 32)) sx[t][k] = half(0);
        if (tid < 8u) sdx[tid][t] = 0.0f;
    }

    float acc0[NT], acc1[NT];
#pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt) { acc0[nt] = 0.0f; acc1[nt] = 0.0f; }

    const uint total_blks = uint(rows) * 8u;
    const uint blks_per_iter = uint(NSG * 4);

    for (int ib = 0; ib < nb256; ++ib) {
        for (uint idx = sg * 4u + sub_in_sg; idx < total_blks; idx += blks_per_iter) {
            const uint t = idx >> 3u, sub = idx & 7u;
            device const uchar* xb = x_shared + ulong(t) * xstride + ulong(ib * 8 + int(sub)) * 36ul;
            const char4 q4 = *reinterpret_cast<device const char4*>(xb + 4u + k4 * 4u);
            const uint sb = sub * 32u + perm_base;
            *reinterpret_cast<threadgroup half2*>(&sx[t][sb])      = half2(half(q4.x), half(q4.y));
            *reinterpret_cast<threadgroup half2*>(&sx[t][sb + 8u]) = half2(half(q4.z), half(q4.w));
            if (k4 == 0u) sdx[sub][t] = float(*reinterpret_cast<device const half*>(xb));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_sg) {
#pragma clang loop unroll(full)
            for (int sub = 0; sub < 8; ++sub) {
                const uint kbase = uint(sub * 32);
                simdgroup_half8x8 B0, B1, B2, B3;
                simdgroup_load(B0, &sx[0][kbase + 0u],  264, ulong2(0, 0), true);
                simdgroup_load(B1, &sx[0][kbase + 8u],  264, ulong2(0, 0), true);
                simdgroup_load(B2, &sx[0][kbase + 16u], 264, ulong2(0, 0), true);
                simdgroup_load(B3, &sx[0][kbase + 24u], 264, ulong2(0, 0), true);
                const float dx0 = sdx[sub][fn], dx1 = sdx[sub][fn + 1u];
#pragma clang loop unroll(full)
                for (int nt = 0; nt < NT; ++nt) {
                    device const block_q8_0* blk = w_row[nt] + ib * 8 + sub;
                    const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(blk->qs + q_lane_off));
                    const half4 h0 = half4(as_type<char4>(u.xy)), h1 = half4(as_type<char4>(u.zw));
                    simdgroup_half8x8 A0, A1, A2, A3;
                    set_sg_h2(A0, h0.xy); set_sg_h2(A1, h0.zw);
                    set_sg_h2(A2, h1.xy); set_sg_h2(A3, h1.zw);
                    simdgroup_float8x8 C;
                    simdgroup_multiply(C, A0, B0);
                    simdgroup_multiply_accumulate(C, A1, B1, C);
                    simdgroup_multiply_accumulate(C, A2, B2, C);
                    simdgroup_multiply_accumulate(C, A3, B3, C);
                    const float dw = float(blk->d);
                    acc0[nt] = fma(dw * dx0, C.thread_elements()[0], acc0[nt]);
                    acc1[nt] = fma(dw * dx1, C.thread_elements()[1], acc1[nt]);
                }
            }
        }
        if (ib + 1 < nb256) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_sg) {
#pragma clang loop unroll(full)
        for (int nt = 0; nt < NT; ++nt) {
            const int row = o0 + nt * 8 + int(fm);
            if (row < no) {
                if (int(fn) < rows)      out_y[ulong(fn) * ystride + row] = acc0[nt];
                if (int(fn + 1u) < rows) out_y[ulong(fn + 1u) * ystride + row] = acc1[nt];
            }
        }
    }
}
template [[host_name("poly_mulr2_q8_0_mma256")]]    kernel decltype(poly_mulr2_q8_0_mma256_t<4, 2>) poly_mulr2_q8_0_mma256_t<4, 2>;

// Fast uint4-load split for Q5_K fallback.
struct split_q5_K_fast {
    enum { kSum=0 };
    static void decode(device const block_q5_K* b,short il,thread float* w,thread float& k) {
        const short is=(il/4)*2, il3=il&3;
        const uchar ul=uchar(1<<(il/2));
        const ushort mask=il3<2?0x0F:0xF0;
        const float qh_val=il3<2?16.f:256.f;
        const uchar2 sc=get_scale_min_k4_just2(is,il3/2,b->scales);
        const float d=il3<2?float(b->d):float(b->d)/16.f;
        const float dl=d*sc[0], ml=float(b->dmin)*sc[1];
        const uint4 qv=uint4(*reinterpret_cast<device const packed_uint4*>(b->qs+32*(il/4)+16*(il&1)));
        const uint4 qhv=uint4(*reinterpret_cast<device const packed_uint4*>(b->qh+16*(il&1)));
        const uint qs[4]={qv.x,qv.y,qv.z,qv.w};
        const uint hs[4]={qhv.x,qhv.y,qhv.z,qhv.w};
        for(int j=0;j<4;++j) {
            const uchar4 qb=as_type<uchar4>(qs[j]);
            const uchar4 hb=as_type<uchar4>(hs[j]);
            for(int c=0;c<4;++c) w[4*j+c]=dl*((qb[c]&mask)+(hb[c]&ul?qh_val:0.f))-ml;
        }
        k=1;
    }
    static float apply(thread const float* w,float,thread const float* xv,float) {
        float s=0;
        for(int j=0;j<16;++j) s+=w[j]*xv[j];
        return s;
    }
};
struct split_q4_K {
    enum { kSum=0 };
    static void decode(device const block_q4_K* b,short il,thread float* w,thread float& k) {
        const uchar2 sc=get_scale_min_k4_just2((il/4)*2,(il&3)/2,b->scales);
        const float dl=float(b->d)*float(sc[0]), ml=float(b->dmin)*float(sc[1]);
        device const uint* q=reinterpret_cast<device const uint*>(b->qs+(il/4)*32+16*(il&1));
        const uint sh=(il&2)?4:0;
        for(int i=0;i<4;++i) {
            const float4 fv=fma(dl,float4(as_type<uchar4>((q[i]>>sh)&0x0F0F0F0Fu)),-ml);
            w[4*i+0]=fv[0]; w[4*i+1]=fv[1]; w[4*i+2]=fv[2]; w[4*i+3]=fv[3];
        }
        k=1.0f;
    }
    static float apply(thread const float* w,float,thread const float* xv,float) {
        float s=0.0f;
        for(int i=0;i<4;++i)
            s+=dot(float4(w[4*i+0],w[4*i+1],w[4*i+2],w[4*i+3]),
                   float4(xv[4*i+0],xv[4*i+1],xv[4*i+2],xv[4*i+3]));
        return s;
    }
};
MULR2_(q8_0,32,split_q8_0,1,8,"_1")
MULR2_(q8_0,32,split_q8_0,1,4,"_1r4")
MULR2_(q6_K,256,split_q6_K,1,8,"_1")
MULR2_(q6_K,256,split_q6_K,1,4,"_1r4")
MULR2(q5_K,256,split_q5_K_fast)
MULR2_(q5_K,256,split_q5_K_fast,1,4,"_1r4")
MULR2(q4_K,256,split_q4_K)
MULR2_(q4_K,256,split_q4_K,1,4,"_1r4")

// High-bandwidth multi-SIMDgroup decode GEMV for Q5_K, Q6_K, and Q4_K (kind == 0 and kind == 9, rows=1 and rows=2..8).
// Uses ggml-metal's superblock-aligned lane layouts so each weight byte (qs/ql/qh/scales) is loaded ONCE per superblock
// instead of 2-8x, with branchless 32-bit bitwise unpacking and vectorized short4/float4 Q8_1 loads.

static inline void unpack_k4_scales(device const uint8_t* scales, uint iq,
                                    thread float& sc0, thread float& sc1, thread float& sc2, thread float& sc3,
                                    thread float& mn0, thread float& mn1, thread float& mn2, thread float& mn3) {
    device const ushort* a_sc = reinterpret_cast<device const ushort*>(scales) + iq;
    const ushort a0 = a_sc[0], a2 = a_sc[2], a4 = a_sc[4];
    const ushort s01 = a0 & 0x3f3fu;
    const ushort m01 = a2 & 0x3f3fu;
    const ushort s45 = (a4 & 0x0f0fu) | ((a0 & 0xc0c0u) >> 2u);
    const ushort m45 = ((a4 >> 4u) & 0x0f0fu) | ((a2 & 0xc0c0u) >> 2u);
    sc0 = float(s01 & 0xffu); sc1 = float(s01 >> 8u);
    mn0 = float(m01 & 0xffu); mn1 = float(m01 >> 8u);
    sc2 = float(s45 & 0xffu); sc3 = float(s45 >> 8u);
    mn2 = float(m45 & 0xffu); mn3 = float(m45 >> 8u);
}

template<int NSG, int NR>
kernel void poly_mul_q5_K_fast_t(constant QArgs& a [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    device const uchar* w0 = nullptr;
    device const uchar* x0 = nullptr;
    device float* out_y = nullptr;
    int no = 0, o0 = 0;
    ulong xstride = 0, ystride = 0;
    if (!map_fast_group(a, group.x * uint(NSG) + sg, uint(NR), w0, x0, out_y, no, o0, xstride, ystride)) return;

    const int nb = a.ni >> 8;
    const uint ltid = lane >> 2u;   // 0..7
    const uint ix   = lane & 3u;    // 0..3 (4 superblocks in parallel across SIMD group)
    const uint iq   = ltid >> 2u;   // 0..1
    const uint ir   = ltid & 3u;    // 0..3
    const uint l0   = 8u * ir;
    const uint q_off = 32u * iq + l0;
    const uint sh_h = 2u * iq;

    device const block_q5_K* w_base = reinterpret_cast<device const block_q5_K*>(w0);
    device const block_q5_K* w_row[NR];
    for (int r = 0; r < NR; ++r) w_row[r] = w_base + ulong(min(o0 + r, no - 1)) * ulong(nb);

    float sumf[NR];
    for (int r = 0; r < NR; ++r) sumf[r] = 0.0f;

    for (int ib = int(ix); ib < nb; ib += 4) {
        device const uchar* xb0 = x0 + ulong(ib) * 288ul + ulong(2u * iq) * 36ul;
        device const uchar* xb1 = xb0 + 36ul;
        device const uchar* xb2 = xb0 + 144ul;
        device const uchar* xb3 = xb0 + 180ul;
        const float4 dx = float4(
            float(*reinterpret_cast<device const half*>(xb0)),
            float(*reinterpret_cast<device const half*>(xb1)),
            float(*reinterpret_cast<device const half*>(xb2)),
            float(*reinterpret_cast<device const half*>(xb3)));
        device const char4* qx0 = reinterpret_cast<device const char4*>(xb0 + 4u + l0);
        device const char4* qx1 = reinterpret_cast<device const char4*>(xb1 + 4u + l0);
        device const char4* qx2 = reinterpret_cast<device const char4*>(xb2 + 4u + l0);
        device const char4* qx3 = reinterpret_cast<device const char4*>(xb3 + 4u + l0);
        const short4 q0a = short4(qx0[0]), q0b = short4(qx0[1]);
        const short4 q1a = short4(qx1[0]), q1b = short4(qx1[1]);
        const short4 q2a = short4(qx2[0]), q2b = short4(qx2[1]);
        const short4 q3a = short4(qx3[0]), q3b = short4(qx3[1]);
        const short4 s0 = q0a + q0b, s1 = q1a + q1b, s2 = q2a + q2b, s3 = q3a + q3b;
        const float4 sy = dx * float4(
            float((s0.x + s0.y) + (s0.z + s0.w)),
            float((s1.x + s1.y) + (s1.z + s1.w)),
            float((s2.x + s2.y) + (s2.z + s2.w)),
            float((s3.x + s3.y) + (s3.z + s3.w)));

        for (int r = 0; r < NR; ++r) {
            device const block_q5_K* blk = w_row[r] + ib;
            float sc0, sc1, sc2, sc3, mn0, mn1, mn2, mn3;
            unpack_k4_scales(blk->scales, iq, sc0, sc1, sc2, sc3, mn0, mn1, mn2, mn3);
            device const uint* q1_u = reinterpret_cast<device const uint*>(blk->qs + q_off);
            device const uint* q2_u = q1_u + 16;
            device const uint* qh_u = reinterpret_cast<device const uint*>(blk->qh + l0);
            const uint q1w0 = q1_u[0], q1w1 = q1_u[1];
            const uint q2w0 = q2_u[0], q2w1 = q2_u[1];
            const uint h0 = qh_u[0] >> sh_h, h1 = qh_u[1] >> sh_h;

            // Exact 16-bit integer dot: max 8 * 31 * 128 = 31,744 <= 32,767 (overflow-impossible in short).
            const short4 p0 = short4(as_type<uchar4>((q1w0 & 0x0F0F0F0Fu)        | ((h0 << 4u) & 0x10101010u))) * q0a
                            + short4(as_type<uchar4>((q1w1 & 0x0F0F0F0Fu)        | ((h1 << 4u) & 0x10101010u))) * q0b;
            const short4 p1 = short4(as_type<uchar4>(((q1w0 >> 4u) & 0x0F0F0F0Fu) | ((h0 << 3u) & 0x10101010u))) * q1a
                            + short4(as_type<uchar4>(((q1w1 >> 4u) & 0x0F0F0F0Fu) | ((h1 << 3u) & 0x10101010u))) * q1b;
            const short4 p2 = short4(as_type<uchar4>((q2w0 & 0x0F0F0F0Fu)        | (h0 & 0x10101010u))) * q2a
                            + short4(as_type<uchar4>((q2w1 & 0x0F0F0F0Fu)        | (h1 & 0x10101010u))) * q2b;
            const short4 p3 = short4(as_type<uchar4>(((q2w0 >> 4u) & 0x0F0F0F0Fu) | ((h0 >> 1u) & 0x10101010u))) * q3a
                            + short4(as_type<uchar4>(((q2w1 >> 4u) & 0x0F0F0F0Fu) | ((h1 >> 1u) & 0x10101010u))) * q3b;

            const float4 av = dx * float4(
                float((p0.x + p0.y) + (p0.z + p0.w)),
                float((p1.x + p1.y) + (p1.z + p1.w)),
                float((p2.x + p2.y) + (p2.z + p2.w)),
                float((p3.x + p3.y) + (p3.z + p3.w)));
            sumf[r] += float(blk->d) * dot(float4(sc0, sc1, sc2, sc3), av)
                     - float(blk->dmin) * dot(float4(mn0, mn1, mn2, mn3), sy);
        }
    }

    for (int r = 0; r < NR; ++r) {
        const float tot = simd_sum(sumf[r]);
        if (lane == 0u && o0 + r < no) out_y[o0 + r] = tot;
    }
}

template<int NSG, int NR, int MAXR>
kernel void poly_mulr2_q5_K_fast_t(constant QArgs& a [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    device const uchar* w0 = nullptr;
    device const uchar* x0 = nullptr;
    device float* out_y = nullptr;
    int no = 0, o0 = 0;
    ulong xstride = 0, ystride = 0;
    if (!map_fast_group(a, group.x * uint(NSG) + sg, uint(NR), w0, x0, out_y, no, o0, xstride, ystride)) return;

    const int rows = a.rows;
    const int nb = a.ni >> 8;
    const uint ltid = lane >> 2u;   // 0..7 (8 lanes per superblock, 32 elems/lane)
    const uint ix   = lane & 3u;    // 0..3 (4 superblocks in parallel)
    const uint iq   = ltid >> 2u;   // 0..1
    const uint ir   = ltid & 3u;    // 0..3
    const uint l0   = 8u * ir;
    const uint q_off = 32u * iq + l0;
    const uint sh_h = 2u * iq;

    device const block_q5_K* w_base = reinterpret_cast<device const block_q5_K*>(w0);
    device const block_q5_K* w_row[NR];
#pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) w_row[r] = w_base + ulong(min(o0 + r, no - 1)) * ulong(nb);

    float sumf[MAXR][NR];
#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) {
#pragma clang loop unroll(full)
        for (int r = 0; r < NR; ++r) sumf[t][r] = 0.0f;
    }

    for (int ib = int(ix); ib < nb; ib += 4) {
        device const uchar* x_ib = x0 + ulong(ib) * 288ul + ulong(2u * iq) * 36ul;
        // Single-pass r-outer short4 dot: zero [NR] weight arrays, zero weight reloads, low register pressure!
#pragma clang loop unroll(full)
        for (int r = 0; r < NR; ++r) {
            device const block_q5_K* blk = w_row[r] + ib;
            float sc0, sc1, sc2, sc3, mn0, mn1, mn2, mn3;
            unpack_k4_scales(blk->scales, iq, sc0, sc1, sc2, sc3, mn0, mn1, mn2, mn3);
            const float4 dl = float(blk->d) * float4(sc0, sc1, sc2, sc3);
            const float4 ml = float(blk->dmin) * float4(mn0, mn1, mn2, mn3);
            device const uint* q1_u = reinterpret_cast<device const uint*>(blk->qs + q_off);
            device const uint* q2_u = q1_u + 16;
            device const uint* qh_u = reinterpret_cast<device const uint*>(blk->qh + l0);
            const uint q1w0 = q1_u[0], q1w1 = q1_u[1];
            const uint q2w0 = q2_u[0], q2w1 = q2_u[1];
            const uint h0 = qh_u[0] >> sh_h, h1 = qh_u[1] >> sh_h;
            const short4 w0a = short4(as_type<uchar4>((q1w0 & 0x0F0F0F0Fu)        | ((h0 << 4u) & 0x10101010u)));
            const short4 w0b = short4(as_type<uchar4>((q1w1 & 0x0F0F0F0Fu)        | ((h1 << 4u) & 0x10101010u)));
            const short4 w1a = short4(as_type<uchar4>(((q1w0 >> 4u) & 0x0F0F0F0Fu) | ((h0 << 3u) & 0x10101010u)));
            const short4 w1b = short4(as_type<uchar4>(((q1w1 >> 4u) & 0x0F0F0F0Fu) | ((h1 << 3u) & 0x10101010u)));
            const short4 w2a = short4(as_type<uchar4>((q2w0 & 0x0F0F0F0Fu)        | (h0 & 0x10101010u)));
            const short4 w2b = short4(as_type<uchar4>((q2w1 & 0x0F0F0F0Fu)        | (h1 & 0x10101010u)));
            const short4 w3a = short4(as_type<uchar4>(((q2w0 >> 4u) & 0x0F0F0F0Fu) | ((h0 >> 1u) & 0x10101010u)));
            const short4 w3b = short4(as_type<uchar4>(((q2w1 >> 4u) & 0x0F0F0F0Fu) | ((h1 >> 1u) & 0x10101010u)));
#pragma clang loop unroll(full)
            for (int t = 0; t < MAXR; ++t) {
                if (MAXR <= 4 || t < rows) {
                    device const uchar* xb0 = x_ib + ulong(t) * xstride;
                    device const uchar* xb1 = xb0 + 36ul;
                    device const uchar* xb2 = xb0 + 144ul;
                    device const uchar* xb3 = xb0 + 180ul;
                    const float4 dx = float4(
                        float(*reinterpret_cast<device const half*>(xb0)),
                        float(*reinterpret_cast<device const half*>(xb1)),
                        float(*reinterpret_cast<device const half*>(xb2)),
                        float(*reinterpret_cast<device const half*>(xb3)));
                    device const char4* qx0 = reinterpret_cast<device const char4*>(xb0 + 4u + l0);
                    device const char4* qx1 = reinterpret_cast<device const char4*>(xb1 + 4u + l0);
                    device const char4* qx2 = reinterpret_cast<device const char4*>(xb2 + 4u + l0);
                    device const char4* qx3 = reinterpret_cast<device const char4*>(xb3 + 4u + l0);
                    const short4 q0a = short4(qx0[0]), q0b = short4(qx0[1]);
                    const short4 q1a = short4(qx1[0]), q1b = short4(qx1[1]);
                    const short4 q2a = short4(qx2[0]), q2b = short4(qx2[1]);
                    const short4 q3a = short4(qx3[0]), q3b = short4(qx3[1]);
                    const short4 s0 = q0a + q0b, s1 = q1a + q1b, s2 = q2a + q2b, s3 = q3a + q3b;
                    const float4 sy = dx * float4(
                        float((s0.x + s0.y) + (s0.z + s0.w)),
                        float((s1.x + s1.y) + (s1.z + s1.w)),
                        float((s2.x + s2.y) + (s2.z + s2.w)),
                        float((s3.x + s3.y) + (s3.z + s3.w)));
                    const short4 p0 = w0a * q0a + w0b * q0b;
                    const short4 p1 = w1a * q1a + w1b * q1b;
                    const short4 p2 = w2a * q2a + w2b * q2b;
                    const short4 p3 = w3a * q3a + w3b * q3b;
                    const float4 av = dx * float4(
                        float((p0.x + p0.y) + (p0.z + p0.w)),
                        float((p1.x + p1.y) + (p1.z + p1.w)),
                        float((p2.x + p2.y) + (p2.z + p2.w)),
                        float((p3.x + p3.y) + (p3.z + p3.w)));
                    sumf[t][r] += dot(dl, av) - dot(ml, sy);
                }
            }
        }
    }

#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) {
        if (MAXR <= 4 || t < rows) {
#pragma clang loop unroll(full)
            for (int r = 0; r < NR; ++r) {
                const float tot = simd_sum(sumf[t][r]);
                if (lane == 0u && o0 + r < no) out_y[ulong(t) * ystride + ulong(o0 + r)] = tot;
            }
        }
    }
}

template<int NSG, int NR>
kernel void poly_mul_q6_K_fast_t(constant QArgs& a [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    device const uchar* w0 = nullptr;
    device const uchar* x0 = nullptr;
    device float* out_y = nullptr;
    int no = 0, o0 = 0;
    ulong xstride = 0, ystride = 0;
    if (!map_fast_group(a, group.x * uint(NSG) + sg, uint(NR), w0, x0, out_y, no, o0, xstride, ystride)) return;

    const int nb = a.ni >> 8;
    const uint ltid = lane >> 1u;   // 0..15
    const uint ix   = lane & 1u;    // 0..1 (2 superblocks in parallel across SIMD group)
    const uint ip   = ltid >> 3u;   // 0..1
    const uint il   = ltid & 7u;    // 0..7
    const uint l0   = 4u * il;      // 0, 4, ..., 28
    const uint is   = 8u * ip + (l0 >> 4u);
    const uint q_off_l = 64u * ip + l0;
    const uint q_off_h = 32u * ip + l0;

    device const block_q6_K* w_base = reinterpret_cast<device const block_q6_K*>(w0);
    device const block_q6_K* w_row[NR];
    for (int r = 0; r < NR; ++r) w_row[r] = w_base + ulong(min(o0 + r, no - 1)) * ulong(nb);

    float sumf[NR];
    for (int r = 0; r < NR; ++r) sumf[r] = 0.0f;

    for (int ib = int(ix); ib < nb; ib += 2) {
        device const uchar* xb0 = x0 + ulong(ib) * 288ul + ulong(4u * ip) * 36ul;
        device const uchar* xb1 = xb0 + 36ul;
        device const uchar* xb2 = xb0 + 72ul;
        device const uchar* xb3 = xb0 + 108ul;
        const float4 dx = float4(
            float(*reinterpret_cast<device const half*>(xb0)),
            float(*reinterpret_cast<device const half*>(xb1)),
            float(*reinterpret_cast<device const half*>(xb2)),
            float(*reinterpret_cast<device const half*>(xb3)));
        const short4 q0 = short4(*reinterpret_cast<device const char4*>(xb0 + 4u + l0));
        const short4 q1 = short4(*reinterpret_cast<device const char4*>(xb1 + 4u + l0));
        const short4 q2 = short4(*reinterpret_cast<device const char4*>(xb2 + 4u + l0));
        const short4 q3 = short4(*reinterpret_cast<device const char4*>(xb3 + 4u + l0));

        for (int r = 0; r < NR; ++r) {
            device const block_q6_K* blk = w_row[r] + ib;
            // block_q6_K is 210 bytes (2-byte aligned); packed_ushort2 loads 4 bytes safely with 2-byte alignment.
            const uint q1w = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(blk->ql + q_off_l)));
            const uint q2w = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(blk->ql + q_off_l + 32u)));
            const uint qhw = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(blk->qh + q_off_h)));
            // Exact 16-bit integer dot: max 4 * 32 * 128 = 16,384 <= 32,767.
            const short4 p0 = (short4(as_type<uchar4>((q1w & 0x0F0F0F0Fu)        | ((qhw & 0x03030303u) << 4u))) - short4(32)) * q0;
            const short4 p1 = (short4(as_type<uchar4>((q2w & 0x0F0F0F0Fu)        | ((qhw & 0x0C0C0C0Cu) << 2u))) - short4(32)) * q1;
            const short4 p2 = (short4(as_type<uchar4>(((q1w >> 4u) & 0x0F0F0F0Fu) | (qhw & 0x30303030u)))       - short4(32)) * q2;
            const short4 p3 = (short4(as_type<uchar4>(((q2w >> 4u) & 0x0F0F0F0Fu) | ((qhw & 0xC0C0C0C0u) >> 2u))) - short4(32)) * q3;
            device const int8_t* sc = blk->scales + is;
            const float4 av = dx * float4(
                float((p0.x + p0.y) + (p0.z + p0.w)),
                float((p1.x + p1.y) + (p1.z + p1.w)),
                float((p2.x + p2.y) + (p2.z + p2.w)),
                float((p3.x + p3.y) + (p3.z + p3.w)));
            sumf[r] += float(blk->d) * dot(float4(float(sc[0]), float(sc[2]), float(sc[4]), float(sc[6])), av);
        }
    }

    for (int r = 0; r < NR; ++r) {
        const float tot = simd_sum(sumf[r]);
        if (lane == 0u && o0 + r < no) out_y[o0 + r] = tot;
    }
}

template<int NSG, int NR, int MAXR>
kernel void poly_mulr2_q6_K_fast_t(constant QArgs& a [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    device const uchar* w0 = nullptr;
    device const uchar* x0 = nullptr;
    device float* out_y = nullptr;
    int no = 0, o0 = 0;
    ulong xstride = 0, ystride = 0;
    if (!map_fast_group(a, group.x * uint(NSG) + sg, uint(NR), w0, x0, out_y, no, o0, xstride, ystride)) return;

    const int rows = a.rows;
    const int nb = a.ni >> 8;
    const uint ltid = lane >> 1u;
    const uint ix   = lane & 1u;
    const uint ip   = ltid >> 3u;
    const uint il   = ltid & 7u;
    const uint l0   = 4u * il;
    const uint is   = 8u * ip + (l0 >> 4u);
    const uint q_off_l = 64u * ip + l0;
    const uint q_off_h = 32u * ip + l0;

    device const block_q6_K* w_base = reinterpret_cast<device const block_q6_K*>(w0);
    device const block_q6_K* w_row[NR];
#pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) w_row[r] = w_base + ulong(min(o0 + r, no - 1)) * ulong(nb);

    float sumf[MAXR][NR];
#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) {
#pragma clang loop unroll(full)
        for (int r = 0; r < NR; ++r) sumf[t][r] = 0.0f;
    }

    for (int ib = int(ix); ib < nb; ib += 2) {
        device const uchar* x_ib = x0 + ulong(ib) * 288ul + ulong(4u * ip) * 36ul;
        if (MAXR <= 4) {
            // 2-half split with pre-converted exact half4 x (zero char->float inside r loop!)
            {
                half2 dx[MAXR];
                half4 q0[MAXR], q2[MAXR];
#pragma clang loop unroll(full)
                for (int t = 0; t < MAXR; ++t) {
                    device const uchar* xb0 = x_ib + ulong(t) * xstride;
                    dx[t] = half2(*reinterpret_cast<device const half*>(xb0),
                                  *reinterpret_cast<device const half*>(xb0 + 72ul));
                    q0[t] = half4(*reinterpret_cast<device const char4*>(xb0 + 4u + l0));
                    q2[t] = half4(*reinterpret_cast<device const char4*>(xb0 + 76u + l0));
                }
#pragma clang loop unroll(full)
                for (int r = 0; r < NR; ++r) {
                    device const block_q6_K* blk = w_row[r] + ib;
                    const uint q1w = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(blk->ql + q_off_l)));
                    const uint qhw = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(blk->qh + q_off_h)));
                    const float d = float(blk->d);
                    device const int8_t* sc = blk->scales + is;
                    const float ds0 = d * float(sc[0]), ds2 = d * float(sc[4]);
                    {
                        const float4 wv = float4(as_type<char4>((q1w & 0x0F0F0F0Fu) | ((qhw & 0x03030303u) << 4u)) - char4(32));
#pragma clang loop unroll(full)
                        for (int t = 0; t < MAXR; ++t)
                            sumf[t][r] = fma(ds0 * float(dx[t].x), dot(wv, float4(q0[t])), sumf[t][r]);
                    }
                    {
                        const float4 wv = float4(as_type<char4>(((q1w >> 4u) & 0x0F0F0F0Fu) | (qhw & 0x30303030u)) - char4(32));
#pragma clang loop unroll(full)
                        for (int t = 0; t < MAXR; ++t)
                            sumf[t][r] = fma(ds2 * float(dx[t].y), dot(wv, float4(q2[t])), sumf[t][r]);
                    }
                }
            }
            {
                half2 dx[MAXR];
                half4 q1[MAXR], q3[MAXR];
#pragma clang loop unroll(full)
                for (int t = 0; t < MAXR; ++t) {
                    device const uchar* xb0 = x_ib + ulong(t) * xstride;
                    dx[t] = half2(*reinterpret_cast<device const half*>(xb0 + 36ul),
                                  *reinterpret_cast<device const half*>(xb0 + 108ul));
                    q1[t] = half4(*reinterpret_cast<device const char4*>(xb0 + 40u + l0));
                    q3[t] = half4(*reinterpret_cast<device const char4*>(xb0 + 112u + l0));
                }
#pragma clang loop unroll(full)
                for (int r = 0; r < NR; ++r) {
                    device const block_q6_K* blk = w_row[r] + ib;
                    const uint q2w = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(blk->ql + q_off_l + 32u)));
                    const uint qhw = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(blk->qh + q_off_h)));
                    const float d = float(blk->d);
                    device const int8_t* sc = blk->scales + is;
                    const float ds1 = d * float(sc[2]), ds3 = d * float(sc[6]);
                    {
                        const float4 wv = float4(as_type<char4>((q2w & 0x0F0F0F0Fu) | ((qhw & 0x0C0C0C0Cu) << 2u)) - char4(32));
#pragma clang loop unroll(full)
                        for (int t = 0; t < MAXR; ++t)
                            sumf[t][r] = fma(ds1 * float(dx[t].x), dot(wv, float4(q1[t])), sumf[t][r]);
                    }
                    {
                        const float4 wv = float4(as_type<char4>(((q2w >> 4u) & 0x0F0F0F0Fu) | ((qhw & 0xC0C0C0C0u) >> 2u)) - char4(32));
#pragma clang loop unroll(full)
                        for (int t = 0; t < MAXR; ++t)
                            sumf[t][r] = fma(ds3 * float(dx[t].y), dot(wv, float4(q3[t])), sumf[t][r]);
                    }
                }
            }
        } else {
            // r-outer, t-inner for MAXR == 8: zero [NR] weight arrays!
#pragma clang loop unroll(full)
            for (int r = 0; r < NR; ++r) {
                device const block_q6_K* blk = w_row[r] + ib;
                const uint q1w = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(blk->ql + q_off_l)));
                const uint q2w = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(blk->ql + q_off_l + 32u)));
                const uint qhw = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(blk->qh + q_off_h)));
                const char4 wv0 = as_type<char4>((q1w & 0x0F0F0F0Fu)        | ((qhw & 0x03030303u) << 4u)) - char4(32);
                const char4 wv1 = as_type<char4>((q2w & 0x0F0F0F0Fu)        | ((qhw & 0x0C0C0C0Cu) << 2u)) - char4(32);
                const char4 wv2 = as_type<char4>(((q1w >> 4u) & 0x0F0F0F0Fu) | (qhw & 0x30303030u))       - char4(32);
                const char4 wv3 = as_type<char4>(((q2w >> 4u) & 0x0F0F0F0Fu) | ((qhw & 0xC0C0C0C0u) >> 2u)) - char4(32);
                device const int8_t* sc = blk->scales + is;
                const float4 ds = float(blk->d) * float4(float(sc[0]), float(sc[2]), float(sc[4]), float(sc[6]));
#pragma clang loop unroll(full)
                for (int t = 0; t < MAXR; ++t) {
                    if (t < rows) {
                        device const uchar* xb0 = x_ib + ulong(t) * xstride;
                        const float4 dx = float4(
                            float(*reinterpret_cast<device const half*>(xb0)),
                            float(*reinterpret_cast<device const half*>(xb0 + 36ul)),
                            float(*reinterpret_cast<device const half*>(xb0 + 72ul)),
                            float(*reinterpret_cast<device const half*>(xb0 + 108ul)));
                        const short4 p0 = short4(wv0) * short4(*reinterpret_cast<device const char4*>(xb0 + 4u + l0));
                        const short4 p1 = short4(wv1) * short4(*reinterpret_cast<device const char4*>(xb0 + 40u + l0));
                        const short4 p2 = short4(wv2) * short4(*reinterpret_cast<device const char4*>(xb0 + 76u + l0));
                        const short4 p3 = short4(wv3) * short4(*reinterpret_cast<device const char4*>(xb0 + 112u + l0));
                        const float4 av = dx * float4(
                            float((p0.x + p0.y) + (p0.z + p0.w)),
                            float((p1.x + p1.y) + (p1.z + p1.w)),
                            float((p2.x + p2.y) + (p2.z + p2.w)),
                            float((p3.x + p3.y) + (p3.z + p3.w)));
                        sumf[t][r] += dot(ds, av);
                    }
                }
            }
        }
    }

#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) {
        if (MAXR <= 4 || t < rows) {
#pragma clang loop unroll(full)
            for (int r = 0; r < NR; ++r) {
                const float tot = simd_sum(sumf[t][r]);
                if (lane == 0u && o0 + r < no) out_y[ulong(t) * ystride + ulong(o0 + r)] = tot;
            }
        }
    }
}

template<int NSG, int NR>
kernel void poly_mul_q4_K_fast_t(constant QArgs& a [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    device const uchar* w0 = nullptr;
    device const uchar* x0 = nullptr;
    device float* out_y = nullptr;
    int no = 0, o0 = 0;
    ulong xstride = 0, ystride = 0;
    if (!map_fast_group(a, group.x * uint(NSG) + sg, uint(NR), w0, x0, out_y, no, o0, xstride, ystride)) return;

    const int nb = a.ni >> 8;
    const uint ltid = lane >> 2u;
    const uint ix   = lane & 3u;
    const uint iq   = ltid >> 2u;
    const uint ir   = ltid & 3u;
    const uint l0   = 8u * ir;
    const uint q_off = 32u * iq + l0;

    device const block_q4_K* w_base = reinterpret_cast<device const block_q4_K*>(w0);
    device const block_q4_K* w_row[NR];
    for (int r = 0; r < NR; ++r) w_row[r] = w_base + ulong(min(o0 + r, no - 1)) * ulong(nb);

    float sumf[NR];
    for (int r = 0; r < NR; ++r) sumf[r] = 0.0f;

    for (int ib = int(ix); ib < nb; ib += 4) {
        device const uchar* xb0 = x0 + ulong(ib) * 288ul + ulong(2u * iq) * 36ul;
        device const uchar* xb1 = xb0 + 36ul;
        device const uchar* xb2 = xb0 + 144ul;
        device const uchar* xb3 = xb0 + 180ul;
        const float4 dx = float4(
            float(*reinterpret_cast<device const half*>(xb0)),
            float(*reinterpret_cast<device const half*>(xb1)),
            float(*reinterpret_cast<device const half*>(xb2)),
            float(*reinterpret_cast<device const half*>(xb3)));
        device const char4* qx0 = reinterpret_cast<device const char4*>(xb0 + 4u + l0);
        device const char4* qx1 = reinterpret_cast<device const char4*>(xb1 + 4u + l0);
        device const char4* qx2 = reinterpret_cast<device const char4*>(xb2 + 4u + l0);
        device const char4* qx3 = reinterpret_cast<device const char4*>(xb3 + 4u + l0);
        const short4 q0a = short4(qx0[0]), q0b = short4(qx0[1]);
        const short4 q1a = short4(qx1[0]), q1b = short4(qx1[1]);
        const short4 q2a = short4(qx2[0]), q2b = short4(qx2[1]);
        const short4 q3a = short4(qx3[0]), q3b = short4(qx3[1]);
        const short4 s0 = q0a + q0b, s1 = q1a + q1b, s2 = q2a + q2b, s3 = q3a + q3b;
        const float4 sy = dx * float4(
            float((s0.x + s0.y) + (s0.z + s0.w)),
            float((s1.x + s1.y) + (s1.z + s1.w)),
            float((s2.x + s2.y) + (s2.z + s2.w)),
            float((s3.x + s3.y) + (s3.z + s3.w)));

        for (int r = 0; r < NR; ++r) {
            device const block_q4_K* blk = w_row[r] + ib;
            float sc0, sc1, sc2, sc3, mn0, mn1, mn2, mn3;
            unpack_k4_scales(blk->scales, iq, sc0, sc1, sc2, sc3, mn0, mn1, mn2, mn3);
            device const uint* q1_u = reinterpret_cast<device const uint*>(blk->qs + q_off);
            device const uint* q2_u = q1_u + 16;
            const uint q1w0 = q1_u[0], q1w1 = q1_u[1];
            const uint q2w0 = q2_u[0], q2w1 = q2_u[1];

            // Exact 16-bit integer dot: max 8 * 15 * 128 = 15,360 <= 32,767.
            const short4 p0 = short4(as_type<uchar4>(q1w0 & 0x0F0F0F0Fu)) * q0a
                            + short4(as_type<uchar4>(q1w1 & 0x0F0F0F0Fu)) * q0b;
            const short4 p1 = short4(as_type<uchar4>((q1w0 >> 4u) & 0x0F0F0F0Fu)) * q1a
                            + short4(as_type<uchar4>((q1w1 >> 4u) & 0x0F0F0F0Fu)) * q1b;
            const short4 p2 = short4(as_type<uchar4>(q2w0 & 0x0F0F0F0Fu)) * q2a
                            + short4(as_type<uchar4>(q2w1 & 0x0F0F0F0Fu)) * q2b;
            const short4 p3 = short4(as_type<uchar4>((q2w0 >> 4u) & 0x0F0F0F0Fu)) * q3a
                            + short4(as_type<uchar4>((q2w1 >> 4u) & 0x0F0F0F0Fu)) * q3b;

            const float4 av = dx * float4(
                float((p0.x + p0.y) + (p0.z + p0.w)),
                float((p1.x + p1.y) + (p1.z + p1.w)),
                float((p2.x + p2.y) + (p2.z + p2.w)),
                float((p3.x + p3.y) + (p3.z + p3.w)));
            sumf[r] += float(blk->d) * dot(float4(sc0, sc1, sc2, sc3), av)
                     - float(blk->dmin) * dot(float4(mn0, mn1, mn2, mn3), sy);
        }
    }

    for (int r = 0; r < NR; ++r) {
        const float tot = simd_sum(sumf[r]);
        if (lane == 0u && o0 + r < no) out_y[o0 + r] = tot;
    }
}

template<int NSG, int NR, int MAXR>
kernel void poly_mulr2_q4_K_fast_t(constant QArgs& a [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    device const uchar* w0 = nullptr;
    device const uchar* x0 = nullptr;
    device float* out_y = nullptr;
    int no = 0, o0 = 0;
    ulong xstride = 0, ystride = 0;
    if (!map_fast_group(a, group.x * uint(NSG) + sg, uint(NR), w0, x0, out_y, no, o0, xstride, ystride)) return;

    const int rows = a.rows;
    const int nb = a.ni >> 8;
    const uint ltid = lane >> 2u;   // 0..7 (8 lanes per superblock, 32 elems/lane)
    const uint ix   = lane & 3u;    // 0..3 (4 superblocks in parallel)
    const uint iq   = ltid >> 2u;   // 0..1
    const uint ir   = ltid & 3u;    // 0..3
    const uint l0   = 8u * ir;
    const uint q_off = 32u * iq + l0;

    device const block_q4_K* w_base = reinterpret_cast<device const block_q4_K*>(w0);
    device const block_q4_K* w_row[NR];
#pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) w_row[r] = w_base + ulong(min(o0 + r, no - 1)) * ulong(nb);

    float sumf[MAXR][NR];
#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) {
#pragma clang loop unroll(full)
        for (int r = 0; r < NR; ++r) sumf[t][r] = 0.0f;
    }

    for (int ib = int(ix); ib < nb; ib += 4) {
        device const uchar* x_ib = x0 + ulong(ib) * 288ul + ulong(2u * iq) * 36ul;
        // Single-pass r-outer short4 dot: zero [NR] weight arrays, zero weight reloads, low register pressure!
#pragma clang loop unroll(full)
        for (int r = 0; r < NR; ++r) {
            device const block_q4_K* blk = w_row[r] + ib;
            float sc0, sc1, sc2, sc3, mn0, mn1, mn2, mn3;
            unpack_k4_scales(blk->scales, iq, sc0, sc1, sc2, sc3, mn0, mn1, mn2, mn3);
            const float4 dl = float(blk->d) * float4(sc0, sc1, sc2, sc3);
            const float4 ml = float(blk->dmin) * float4(mn0, mn1, mn2, mn3);
            device const uint* q1_u = reinterpret_cast<device const uint*>(blk->qs + q_off);
            device const uint* q2_u = q1_u + 16;
            const uint q1w0 = q1_u[0], q1w1 = q1_u[1];
            const uint q2w0 = q2_u[0], q2w1 = q2_u[1];
            const short4 w0a = short4(as_type<uchar4>(q1w0 & 0x0F0F0F0Fu));
            const short4 w0b = short4(as_type<uchar4>(q1w1 & 0x0F0F0F0Fu));
            const short4 w1a = short4(as_type<uchar4>((q1w0 >> 4u) & 0x0F0F0F0Fu));
            const short4 w1b = short4(as_type<uchar4>((q1w1 >> 4u) & 0x0F0F0F0Fu));
            const short4 w2a = short4(as_type<uchar4>(q2w0 & 0x0F0F0F0Fu));
            const short4 w2b = short4(as_type<uchar4>(q2w1 & 0x0F0F0F0Fu));
            const short4 w3a = short4(as_type<uchar4>((q2w0 >> 4u) & 0x0F0F0F0Fu));
            const short4 w3b = short4(as_type<uchar4>((q2w1 >> 4u) & 0x0F0F0F0Fu));
#pragma clang loop unroll(full)
            for (int t = 0; t < MAXR; ++t) {
                if (MAXR <= 4 || t < rows) {
                    device const uchar* xb0 = x_ib + ulong(t) * xstride;
                    device const uchar* xb1 = xb0 + 36ul;
                    device const uchar* xb2 = xb0 + 144ul;
                    device const uchar* xb3 = xb0 + 180ul;
                    const float4 dx = float4(
                        float(*reinterpret_cast<device const half*>(xb0)),
                        float(*reinterpret_cast<device const half*>(xb1)),
                        float(*reinterpret_cast<device const half*>(xb2)),
                        float(*reinterpret_cast<device const half*>(xb3)));
                    device const char4* qx0 = reinterpret_cast<device const char4*>(xb0 + 4u + l0);
                    device const char4* qx1 = reinterpret_cast<device const char4*>(xb1 + 4u + l0);
                    device const char4* qx2 = reinterpret_cast<device const char4*>(xb2 + 4u + l0);
                    device const char4* qx3 = reinterpret_cast<device const char4*>(xb3 + 4u + l0);
                    const short4 q0a = short4(qx0[0]), q0b = short4(qx0[1]);
                    const short4 q1a = short4(qx1[0]), q1b = short4(qx1[1]);
                    const short4 q2a = short4(qx2[0]), q2b = short4(qx2[1]);
                    const short4 q3a = short4(qx3[0]), q3b = short4(qx3[1]);
                    const short4 s0 = q0a + q0b, s1 = q1a + q1b, s2 = q2a + q2b, s3 = q3a + q3b;
                    const float4 sy = dx * float4(
                        float((s0.x + s0.y) + (s0.z + s0.w)),
                        float((s1.x + s1.y) + (s1.z + s1.w)),
                        float((s2.x + s2.y) + (s2.z + s2.w)),
                        float((s3.x + s3.y) + (s3.z + s3.w)));
                    const short4 p0 = w0a * q0a + w0b * q0b;
                    const short4 p1 = w1a * q1a + w1b * q1b;
                    const short4 p2 = w2a * q2a + w2b * q2b;
                    const short4 p3 = w3a * q3a + w3b * q3b;
                    const float4 av = dx * float4(
                        float((p0.x + p0.y) + (p0.z + p0.w)),
                        float((p1.x + p1.y) + (p1.z + p1.w)),
                        float((p2.x + p2.y) + (p2.z + p2.w)),
                        float((p3.x + p3.y) + (p3.z + p3.w)));
                    sumf[t][r] += dot(dl, av) - dot(ml, sy);
                }
            }
        }
    }

#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) {
        if (MAXR <= 4 || t < rows) {
#pragma clang loop unroll(full)
            for (int r = 0; r < NR; ++r) {
                const float tot = simd_sum(sumf[t][r]);
                if (lane == 0u && o0 + r < no) out_y[ulong(t) * ystride + ulong(o0 + r)] = tot;
            }
        }
    }
}

// High-bandwidth barrier-free multi-SIMDgroup Q8_0 decode GEMV (rows=1 and rows=2..8, kind==0 and kind==9).
template<int NSG, int NR>
kernel void poly_mul_q8_0_fast_t(constant QArgs& a [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    device const uchar* w0 = nullptr;
    device const uchar* x0 = nullptr;
    device float* out_y = nullptr;
    int no = 0, o0 = 0;
    ulong xstride = 0, ystride = 0;
    if (!map_fast_group(a, group.x * uint(NSG) + sg, uint(NR), w0, x0, out_y, no, o0, xstride, ystride)) return;

    const int nb = a.ni >> 5;
    device const block_q8_0* w_base = reinterpret_cast<device const block_q8_0*>(w0);
    device const block_q8_0* w_row[NR];
#pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) w_row[r] = w_base + ulong(min(o0 + r, no - 1)) * ulong(nb);

    float sumf[NR];
#pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) sumf[r] = 0.0f;

    const uint ib0 = lane >> 1u;
    const uint q_off = (lane & 1u) * 16u;
    for (int ib = int(ib0); ib < nb; ib += 16) {
        device const uchar* xb = x0 + ulong(ib) * 36ul;
        const float dx = float(*reinterpret_cast<device const half*>(xb));
        const uint4 xu = uint4(*reinterpret_cast<device const packed_uint4*>(xb + 4u + q_off));
        const short4 q0 = short4(as_type<char4>(xu.x)), q1 = short4(as_type<char4>(xu.y));
        const short4 q2 = short4(as_type<char4>(xu.z)), q3 = short4(as_type<char4>(xu.w));
#pragma clang loop unroll(full)
        for (int r = 0; r < NR; ++r) {
            device const block_q8_0* blk = w_row[r] + ib;
            device const packed_ushort4* wp = reinterpret_cast<device const packed_ushort4*>(blk->qs + q_off);
            const ushort4 u0 = ushort4(wp[0]), u1 = ushort4(wp[1]);
            const int4 p = int4(short4(as_type<char4>(u0.xy)) * q0)
                         + int4(short4(as_type<char4>(u0.zw)) * q1)
                         + int4(short4(as_type<char4>(u1.xy)) * q2)
                         + int4(short4(as_type<char4>(u1.zw)) * q3);
            sumf[r] = fma(float(blk->d) * dx, float((p.x + p.y) + (p.z + p.w)), sumf[r]);
        }
    }

#pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) {
        const float tot = simd_sum(sumf[r]);
        if (lane == 0u && o0 + r < no) out_y[o0 + r] = tot;
    }
}

template<int NSG, int NR, int MAXR>
kernel void poly_mulr2_q8_0_fast_t(constant QArgs& a [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    device const uchar* w0 = nullptr;
    device const uchar* x0 = nullptr;
    device float* out_y = nullptr;
    int no = 0, o0 = 0;
    ulong xstride = 0, ystride = 0;
    if (!map_fast_group(a, group.x * uint(NSG) + sg, uint(NR), w0, x0, out_y, no, o0, xstride, ystride)) return;

    const int rows = a.rows;
    const int nb = a.ni >> 5;
    device const block_q8_0* w_base = reinterpret_cast<device const block_q8_0*>(w0);
    device const block_q8_0* w_row[NR];
#pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) w_row[r] = w_base + ulong(min(o0 + r, no - 1)) * ulong(nb);

    float sumf[MAXR][NR];
#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) {
#pragma clang loop unroll(full)
        for (int r = 0; r < NR; ++r) sumf[t][r] = 0.0f;
    }

    const uint ib0 = lane >> 1u;
    const uint q_off = (lane & 1u) * 16u;
    for (int ib = int(ib0); ib < nb; ib += 16) {
        device const uchar* x_ib = x0 + ulong(ib) * 36ul;
        if (MAXR <= 4) {
            half dx[MAXR];
            half4 x0v[MAXR], x1v[MAXR], x2v[MAXR], x3v[MAXR];
#pragma clang loop unroll(full)
            for (int t = 0; t < MAXR; ++t) {
                device const uchar* xb = x_ib + ulong(t) * xstride;
                dx[t] = *reinterpret_cast<device const half*>(xb);
                const uint4 xu = uint4(*reinterpret_cast<device const packed_uint4*>(xb + 4u + q_off));
                x0v[t] = half4(as_type<char4>(xu.x)); x1v[t] = half4(as_type<char4>(xu.y));
                x2v[t] = half4(as_type<char4>(xu.z)); x3v[t] = half4(as_type<char4>(xu.w));
            }
#pragma clang loop unroll(full)
            for (int r = 0; r < NR; ++r) {
                device const block_q8_0* blk = w_row[r] + ib;
                const float dw = float(blk->d);
                device const packed_ushort4* wp = reinterpret_cast<device const packed_ushort4*>(blk->qs + q_off);
                const ushort4 u0 = ushort4(wp[0]), u1 = ushort4(wp[1]);
                const float4 w0v = float4(as_type<char4>(u0.xy)), w1v = float4(as_type<char4>(u0.zw));
                const float4 w2v = float4(as_type<char4>(u1.xy)), w3v = float4(as_type<char4>(u1.zw));
#pragma clang loop unroll(full)
                for (int t = 0; t < MAXR; ++t) {
                    const float s = dot(w0v, float4(x0v[t])) + dot(w1v, float4(x1v[t]))
                                  + dot(w2v, float4(x2v[t])) + dot(w3v, float4(x3v[t]));
                    sumf[t][r] = fma(dw * float(dx[t]), s, sumf[t][r]);
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (int r = 0; r < NR; ++r) {
                device const block_q8_0* blk = w_row[r] + ib;
                const float dw = float(blk->d);
                device const packed_ushort4* wp = reinterpret_cast<device const packed_ushort4*>(blk->qs + q_off);
                const ushort4 u0 = ushort4(wp[0]), u1 = ushort4(wp[1]);
                const float4 w0v = float4(as_type<char4>(u0.xy)), w1v = float4(as_type<char4>(u0.zw));
                const float4 w2v = float4(as_type<char4>(u1.xy)), w3v = float4(as_type<char4>(u1.zw));
#pragma clang loop unroll(full)
                for (int t = 0; t < MAXR; ++t) {
                    if (t < rows) {
                        device const uchar* xb = x_ib + ulong(t) * xstride;
                        const float dx = float(*reinterpret_cast<device const half*>(xb));
                        const uint4 xu = uint4(*reinterpret_cast<device const packed_uint4*>(xb + 4u + q_off));
                        const float s = dot(w0v, float4(as_type<char4>(xu.x)))
                                      + dot(w1v, float4(as_type<char4>(xu.y)))
                                      + dot(w2v, float4(as_type<char4>(xu.z)))
                                      + dot(w3v, float4(as_type<char4>(xu.w)));
                        sumf[t][r] = fma(dw * dx, s, sumf[t][r]);
                    }
                }
            }
        }
    }

#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) {
        if (MAXR <= 4 || t < rows) {
#pragma clang loop unroll(full)
            for (int r = 0; r < NR; ++r) {
                const float tot = simd_sum(sumf[t][r]);
                if (lane == 0u && o0 + r < no) out_y[ulong(t) * ystride + ulong(o0 + r)] = tot;
            }
        }
    }
}

template [[host_name("poly_mul_q5_K_fast")]]       kernel decltype(poly_mul_q5_K_fast_t<2, 2>)        poly_mul_q5_K_fast_t<2, 2>;
template [[host_name("poly_mul_q5_K_fast4")]]      kernel decltype(poly_mul_q5_K_fast_t<2, 4>)        poly_mul_q5_K_fast_t<2, 4>;
template [[host_name("poly_mulr2_q5_K_fast_r2")]]  kernel decltype(poly_mulr2_q5_K_fast_t<2, 2, 2>)   poly_mulr2_q5_K_fast_t<2, 2, 2>;
template [[host_name("poly_mulr2_q5_K_fast_r3")]]  kernel decltype(poly_mulr2_q5_K_fast_t<2, 2, 3>)   poly_mulr2_q5_K_fast_t<2, 2, 3>;
template [[host_name("poly_mulr2_q5_K_fast_r4")]]  kernel decltype(poly_mulr2_q5_K_fast_t<2, 2, 4>)   poly_mulr2_q5_K_fast_t<2, 2, 4>;
template [[host_name("poly_mulr2_q5_K_fast_r8")]]  kernel decltype(poly_mulr2_q5_K_fast_t<2, 2, 8>)   poly_mulr2_q5_K_fast_t<2, 2, 8>;
template [[host_name("poly_mul_q6_K_fast")]]       kernel decltype(poly_mul_q6_K_fast_t<2, 2>)        poly_mul_q6_K_fast_t<2, 2>;
template [[host_name("poly_mul_q6_K_fast4")]]      kernel decltype(poly_mul_q6_K_fast_t<4, 4>)        poly_mul_q6_K_fast_t<4, 4>;
template [[host_name("poly_mulr2_q6_K_fast_r2")]]  kernel decltype(poly_mulr2_q6_K_fast_t<2, 4, 2>)   poly_mulr2_q6_K_fast_t<2, 4, 2>;
template [[host_name("poly_mulr2_q6_K_fast_r3")]]  kernel decltype(poly_mulr2_q6_K_fast_t<2, 2, 3>)   poly_mulr2_q6_K_fast_t<2, 2, 3>;
template [[host_name("poly_mulr2_q6_K_fast_r4")]]  kernel decltype(poly_mulr2_q6_K_fast_t<2, 2, 4>)   poly_mulr2_q6_K_fast_t<2, 2, 4>;
template [[host_name("poly_mulr2_q6_K_fast_r8")]]  kernel decltype(poly_mulr2_q6_K_fast_t<2, 2, 8>)   poly_mulr2_q6_K_fast_t<2, 2, 8>;
template [[host_name("poly_mul_q4_K_fast")]]       kernel decltype(poly_mul_q4_K_fast_t<2, 2>)        poly_mul_q4_K_fast_t<2, 2>;
template [[host_name("poly_mul_q4_K_fast4")]]      kernel decltype(poly_mul_q4_K_fast_t<4, 4>)        poly_mul_q4_K_fast_t<4, 4>;
template [[host_name("poly_mulr2_q4_K_fast_r2")]]  kernel decltype(poly_mulr2_q4_K_fast_t<2, 2, 2>)   poly_mulr2_q4_K_fast_t<2, 2, 2>;
template [[host_name("poly_mulr2_q4_K_fast_r3")]]  kernel decltype(poly_mulr2_q4_K_fast_t<2, 2, 3>)   poly_mulr2_q4_K_fast_t<2, 2, 3>;
template [[host_name("poly_mulr2_q4_K_fast_r4")]]  kernel decltype(poly_mulr2_q4_K_fast_t<2, 2, 4>)   poly_mulr2_q4_K_fast_t<2, 2, 4>;
template [[host_name("poly_mulr2_q4_K_fast_r8")]]  kernel decltype(poly_mulr2_q4_K_fast_t<2, 2, 8>)   poly_mulr2_q4_K_fast_t<2, 2, 8>;
template [[host_name("poly_mul_q8_0_fast")]]       kernel decltype(poly_mul_q8_0_fast_t<2, 2>)        poly_mul_q8_0_fast_t<2, 2>;
template [[host_name("poly_mul_q8_0_fast4")]]      kernel decltype(poly_mul_q8_0_fast_t<4, 4>)        poly_mul_q8_0_fast_t<4, 4>;
template [[host_name("poly_mulr2_q8_0_fast_r2")]]  kernel decltype(poly_mulr2_q8_0_fast_t<2, 4, 2>)   poly_mulr2_q8_0_fast_t<2, 4, 2>;
template [[host_name("poly_mulr2_q8_0_fast_r3")]]  kernel decltype(poly_mulr2_q8_0_fast_t<2, 2, 3>)   poly_mulr2_q8_0_fast_t<2, 2, 3>;
template [[host_name("poly_mulr2_q8_0_fast_r4")]]  kernel decltype(poly_mulr2_q8_0_fast_t<2, 2, 4>)   poly_mulr2_q8_0_fast_t<2, 2, 4>;
template [[host_name("poly_mulr2_q8_0_fast_r8")]]  kernel decltype(poly_mulr2_q8_0_fast_t<2, 2, 8>)   poly_mulr2_q8_0_fast_t<2, 2, 8>;
#ifdef MV_DEQ   // poly_mv_bench's: poly_mul_<type>_deq4 and _deq1, every type from its block decoder
template<typename Block,void Deq(device const Block*,short,thread float4x4&)> struct BenchDot {
    enum { kSum=0 };
    static float run(device const Block* b,short il,thread const float* xv,float xs) { return DeqDot<Block,Deq>::run(b,il,xv,xs); }
};
#define MULD(name,QK) typedef BenchDot<block_##name,dequantize_##name<float4x4>> benchdot_##name; \
    MUL_(name,QK,benchdot_##name,4,"_deq4") MUL_(name,QK,benchdot_##name,1,"_deq1")
MV_TYPES(MULD)
#endif

template<typename Block,int QK,void Deq(device const Block*,short,thread float4x4&)>
kernel void q36_embed(constant QArgs& a [[buffer(0)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    uint col=(group.x*32+lane)*16;if(col>=uint(a.ni))return;
    int id=static_cast<device int*>(a.p[3])[group.y];
    device const Block* w=reinterpret_cast<device const Block*>(static_cast<device uchar*>(a.p[0])+ulong(id)*a.stride);
    float4x4 d;Deq(w+col/QK,short(col%QK/16),d);
    for(int j=0;j<16;++j)static_cast<device float*>(a.p[2])[ulong(group.y)*a.ni+col+j]=d[j/4][j%4];
}
#define EMB(name,QK) template [[host_name("q36_embed_" #name)]] kernel decltype(q36_embed<block_##name,QK,dequantize_##name<float4x4>>) q36_embed<block_##name,QK,dequantize_##name<float4x4>>;
EMB(q4_0,32) EMB(q4_1,32) EMB(q5_0,32) EMB(q5_1,32) EMB(q8_0,32) EMB(q2_0,64) EMB(iq4_nl,32) EMB(iq4_xs,256)
EMB(iq2_xxs,256) EMB(iq2_xs,256) EMB(iq3_xxs,256) EMB(iq1_s,256) EMB(iq3_s,256) EMB(iq2_s,256) EMB(iq1_m,256) EMB(mxfp4,32) EMB(nvfp4,64)
EMB(q2_K,256) EMB(q3_K,256) EMB(q4_K,256) EMB(q5_K,256) EMB(q6_K,256)
template [[host_name("q36_embed_f32")]] kernel decltype(q36_embed<float4x4,16,dequantize_f32<float4x4>>) q36_embed<float4x4,16,dequantize_f32<float4x4>>;
template [[host_name("q36_embed_f16")]] kernel decltype(q36_embed<half4x4,16,dequantize_f16<float4x4>>) q36_embed<half4x4,16,dequantize_f16<float4x4>>;
// bfloat vectors require Metal 3.1; decode BF16 without that device feature.
kernel void q36_embed_bf16(constant QArgs& a [[buffer(0)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    uint col=group.x*32+lane;if(col>=uint(a.ni))return;int id=static_cast<device int*>(a.p[3])[group.y];
    device const ushort* w=reinterpret_cast<device const ushort*>(static_cast<device uchar*>(a.p[0])+ulong(id)*a.stride);
    static_cast<device float*>(a.p[2])[ulong(group.y)*a.ni+col]=as_type<float>(uint(w[col])<<16);
}
