#include <metal_stdlib>
using namespace metal;

// Mirrors BasicArgs in basic.cpp; device pointers are Metal gpuAddress values.
struct BasicArgs {
    device float* p[4];
    ulong count;
    int n, rows, stride, kind;
    float scale, eps;
};

inline float block_sum(float v, threadgroup float* partial, uint tid, uint nt) {
    for (uint k = 16; k; k >>= 1) v += simd_shuffle_xor(v, k);
    if ((tid & 31) == 0) partial[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint i = 0; i < nt / 32; ++i) sum += partial[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}

kernel void poly_norm(constant BasicArgs& a [[buffer(0)]], uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float partial[32];
    device const float* x = a.p[0] + ulong(row) * a.n;
    device float* y = a.p[2] + ulong(row) * (a.stride ? a.stride : a.n);
    float mean = 0;
    if (a.kind) {
        float s = 0;
        for (int i = tid; i < a.n; i += nt) s += x[i];
        mean = block_sum(s, partial, tid, nt) / a.n;
    }
    float ss = 0;
    for (int i = tid; i < a.n; i += nt) { float z = x[i] - mean; ss += z * z; }
    float inv = rsqrt(block_sum(ss, partial, tid, nt) / a.n + a.eps);
    for (int i = tid; i < a.n; i += nt)
        y[i] = (x[i] - mean) * inv * (a.p[1] ? a.p[1][i] : 1.0f) + (a.p[3] ? a.p[3][i] : 0.0f);
}

kernel void poly_gemv(constant BasicArgs& a [[buffer(0)]], uint2 group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint2 shape [[threads_per_threadgroup]]) {
    const uint nt = shape.x;
    threadgroup float partial[32];
    const ulong o = group.x, token = group.y;
    device const float* x = a.p[1] + (token * (a.rows / a.stride) + o / a.stride) * a.n;
    float acc = 0;
    if (a.kind) {
        device const ushort* w = reinterpret_cast<device const ushort*>(a.p[0]) + o * a.n;
        for (int i = tid; i < a.n; i += nt) acc += as_type<float>(uint(w[i]) << 16) * x[i];
    } else {
        device const float* w = a.p[0] + o * a.n;
        for (int i = tid; i < a.n; i += nt) acc += w[i] * x[i];
    }
    for (uint k = 16; k; k >>= 1) acc += simd_shuffle_xor(acc, k);
    if ((tid & 31) == 0) partial[tid >> 5] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float sum = 0;
        for (uint i = 0; i < nt / 32; ++i) sum += partial[i];
        a.p[2][token * a.rows + o] = sum;
    }
}

kernel void poly_gemv_v4_1(constant BasicArgs& a [[buffer(0)]], uint o [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[4];
    const uint warp = tid >> 5u, lane = tid & 31u;
    const int n4 = a.n >> 2;
    device const float4* x4 = reinterpret_cast<device const float4*>(a.p[1]);
    float acc = 0.0f;
    if (a.kind) {
        device const ushort4* w4 = reinterpret_cast<device const ushort4*>(a.p[0]) + ulong(o) * ulong(n4);
        for (int i = int(tid); i < n4; i += 128) {
            const ushort4 u = w4[i];
            const float4 wf = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                                     as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
            acc += dot(wf, x4[i]);
        }
    } else {
        device const float4* w4 = reinterpret_cast<device const float4*>(a.p[0]) + ulong(o) * ulong(n4);
        for (int i = int(tid); i < n4; i += 128) acc += dot(w4[i], x4[i]);
    }
    const float ws = simd_sum(acc);
    if (lane == 0u) partial[warp] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) a.p[2][o] = partial[0] + partial[1] + partial[2] + partial[3];
}

template<int MAXR>
kernel void poly_gemv_v4_r_t(constant BasicArgs& a [[buffer(0)]], uint o [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[MAXR][4];
    const uint warp = tid >> 5u, lane = tid & 31u;
    const int n4 = a.n >> 2;
    const int ntok = int(a.count);
    device const float4* x4 = reinterpret_cast<device const float4*>(a.p[1]);
    float acc[MAXR];
#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) acc[t] = 0.0f;
    if (a.kind) {
        device const ushort4* w4 = reinterpret_cast<device const ushort4*>(a.p[0]) + ulong(o) * ulong(n4);
        for (int i = int(tid); i < n4; i += 128) {
            const ushort4 u = w4[i];
            const float4 wf = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                                     as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
#pragma clang loop unroll(full)
            for (int t = 0; t < MAXR; ++t) {
                if (MAXR == 2 || t < ntok) acc[t] += dot(wf, x4[ulong(t) * ulong(n4) + uint(i)]);
            }
        }
    } else {
        device const float4* w4 = reinterpret_cast<device const float4*>(a.p[0]) + ulong(o) * ulong(n4);
        for (int i = int(tid); i < n4; i += 128) {
            const float4 wf = w4[i];
#pragma clang loop unroll(full)
            for (int t = 0; t < MAXR; ++t) {
                if (MAXR == 2 || t < ntok) acc[t] += dot(wf, x4[ulong(t) * ulong(n4) + uint(i)]);
            }
        }
    }
#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) {
        if (MAXR == 2 || t < ntok) {
            const float ws = simd_sum(acc[t]);
            if (lane == 0u) partial[t][warp] = ws;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(ntok)) {
        a.p[2][ulong(tid) * ulong(a.rows) + o] =
            partial[tid][0] + partial[tid][1] + partial[tid][2] + partial[tid][3];
    }
}
template [[host_name("poly_gemv_v4_r2")]] kernel decltype(poly_gemv_v4_r_t<2>) poly_gemv_v4_r_t<2>;
template [[host_name("poly_gemv_v4_r4")]] kernel decltype(poly_gemv_v4_r_t<4>) poly_gemv_v4_r_t<4>;
template [[host_name("poly_gemv_v4_r8")]] kernel decltype(poly_gemv_v4_r_t<8>) poly_gemv_v4_r_t<8>;

kernel void poly_moe_sum_v4(constant BasicArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.count) return;
    const uint n4 = uint(a.n);
    const ulong row = ulong(i) / ulong(n4);
    const ulong col4 = ulong(i) - row * ulong(n4);
    device const float4* x4 = reinterpret_cast<device const float4*>(a.p[0]);
    device const float* w = a.p[1] + row * ulong(a.stride);
    device float4* acc4 = reinterpret_cast<device float4*>(a.p[2]);
    float4 sum = float4(0.0f);
    if (a.stride == 8) {
        const ulong base = row * 8ul * ulong(n4) + col4;
        sum = fma(float4(w[0]), x4[base + 0ul * ulong(n4)], sum);
        sum = fma(float4(w[1]), x4[base + 1ul * ulong(n4)], sum);
        sum = fma(float4(w[2]), x4[base + 2ul * ulong(n4)], sum);
        sum = fma(float4(w[3]), x4[base + 3ul * ulong(n4)], sum);
        sum = fma(float4(w[4]), x4[base + 4ul * ulong(n4)], sum);
        sum = fma(float4(w[5]), x4[base + 5ul * ulong(n4)], sum);
        sum = fma(float4(w[6]), x4[base + 6ul * ulong(n4)], sum);
        sum = fma(float4(w[7]), x4[base + 7ul * ulong(n4)], sum);
    } else {
        const ulong base = row * ulong(a.stride) * ulong(n4) + col4;
        for (int k = 0; k < a.stride; ++k) {
            sum = fma(float4(w[k]), x4[base + ulong(k) * ulong(n4)], sum);
        }
    }
    acc4[i] += sum;
}

kernel void poly_elementwise(constant BasicArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.count) return;
    if (a.kind == 0) a.p[1][i] = as_type<float>(uint(reinterpret_cast<device ushort*>(a.p[0])[i]) << 16);
    else if (a.kind == 1) a.p[1][i] = a.p[0][i] * a.scale;
    else if (a.kind == 2) a.p[1][i] += a.p[0][i] * a.scale;
    // precise::tanh in both: the library's tanh is the fast one even under MathModeSafe, and it gave nan where GELU's
    // gate was large (14 of the 63 rows of Gemma 4's first layer in a prompt batch), where CUDA's tanhf gives 1
    else if (a.kind == 3) a.p[0][i] = a.scale * precise::tanh(a.p[0][i] / a.scale);
    else if (a.kind == 4) a.p[1][i] += a.p[0][i % a.n];
    else if (a.kind == 5 || a.kind == 6 || a.kind == 15 || a.kind == 16) {
        ulong at = a.p[1] ? i : (i / a.n) * 2 * a.n + i % a.n;
        float g = a.p[0][at], u = a.p[1] ? a.p[1][i] : a.p[0][at+a.n];
        float res;
        if (a.kind == 5 || a.kind == 15) { g=min(g,a.scale); u=clamp(u,-a.scale,a.scale); res=g/(1.0f+exp(-g))*u; }
        else res=0.5f*g*(1.0f+precise::tanh(0.7978845608028654f*g*(1.0f+0.044715f*g*g)))*u;
        if (a.kind >= 15) reinterpret_cast<device half*>(a.p[2])[i] = half(res);
        else a.p[2][i] = res;
    } else if (a.kind == 7) {
        ulong row=i/a.n, col=i%a.n; float sum=0;
        for (int k=0;k<a.stride;++k) sum += a.p[1][row*a.stride+k]*a.p[0][(row*a.stride+k)*a.n+col];
        a.p[2][i]+=sum;
    } else if (a.kind == 8) a.p[0][i] /= 1.0f+exp(-a.p[1][(i/a.n)*a.stride+(a.rows?0:i%a.n)]);
    else if (a.kind == 9) {
        int pair = i < uint(a.n) ? 0 : 2; ulong j = i < uint(a.n) ? i : i-a.n;
        reinterpret_cast<device uint*>(a.p[pair+1])[j]=reinterpret_cast<device uint*>(a.p[pair])[j];
    }

}

struct ConvArgs {
    device const float* x;
    device float* state;
    device const float* w;
    device float* out;
    device float* snap;
    ulong stride;
    int channels, rows, kind;
    uint snaps;
};
// A channel's input at row r: B * x (kind 0) or x (kind 1); before the call's first row, the state's (it holds the
// `past` values before row 0, oldest first)
inline float conv_in(constant ConvArgs& a, uint c, int r, int past) {
    if (r < 0) return a.state[ulong(c) * past + past + r];
    device const float* x = a.x + ulong(r) * a.channels * (a.kind ? 1 : 3);
    return a.kind ? x[c] : x[c] * x[2 * a.channels + c];
}
// A thread to each channel of each row: a row reads the inputs of the `past` rows before it, so the rows need not
// go in order.  poly_conv_state then moves the state on (here a row's thread could still read the old one).
kernel void poly_conv(constant ConvArgs& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint2 shape [[threads_per_threadgroup]]) {
    const uint c = tg.x * shape.x + tid;
    const int row = int(tg.y);
    if (c >= uint(a.channels)) return;
    const int past = a.kind ? 3 : 2;
    device const float* w = a.w + ulong(c) * (past + 1);
    const float s0 = conv_in(a, c, row - past, past), s1 = conv_in(a, c, row - past + 1, past);
    const float s2 = a.kind ? conv_in(a, c, row - 1, past) : 0, v = conv_in(a, c, row, past);
    float y;
    if (a.kind) {
        y = s0*w[0] + s1*w[1] + s2*w[2] + v*w[3];
        y = y / (1.0f + exp(-y));
    } else {
        y = (s0*w[0] + s1*w[1] + v*w[2]) * a.x[ulong(row) * a.channels * 3 + a.channels + c];
    }
    a.out[ulong(row)*a.channels+c]=y;
    if (a.snap && row < 32 && ((a.snaps >> row) & 1u)) {   // the state after this row
        device float* dst = a.snap + ulong(popcount(a.snaps & ((1u << row)-1u))) * a.stride + ulong(c)*past;
        if (a.kind) { dst[0]=s1; dst[1]=s2; dst[2]=v; }
        else { dst[0]=s1; dst[1]=v; }
    }
}
// The state after the call's last row: the last `past` inputs, the old state's where the call has fewer rows (read
// before they are written over: state[i] takes old state[rows + i])
kernel void poly_conv_state(constant ConvArgs& a [[buffer(0)]], uint c [[thread_position_in_grid]]) {
    if (c >= uint(a.channels)) return;
    const int past = a.kind ? 3 : 2;
    for (int i = 0; i < past; ++i) a.state[ulong(c) * past + i] = conv_in(a, c, a.rows - past + i, past);
}

struct RouteArgs {
    device const float* logits;
    device const float* bias;
    device const float* escale;
    device int* ids;
    device float* weights;
    int experts, used, rows, gate;
    float in_scale, w_scale;
    int norm;
};
kernel void poly_route(constant RouteArgs& a [[buffer(0)]], uint row [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    float p[16], pick[16], mx=-INFINITY;
    const int per = a.experts <= 64 ? 2 : a.experts <= 128 ? 4 : a.experts <= 256 ? 8 : 16;
    for(int k=0;k<per;++k) {
        int e=lane+32*k;
        p[k]=e<a.experts ? a.logits[ulong(row)*a.experts+e]*a.in_scale : -INFINITY;
        mx=max(mx,p[k]);
    }
    if(a.gate==0) {
        for(int o=16;o;o>>=1) mx=max(mx,simd_shuffle_xor(mx,o));
        float sum=0;
        for(int k=0;k<per;++k) { p[k]=int(lane)+32*k<a.experts ? exp(p[k]-mx):0; sum+=p[k]; }
        for(int o=16;o;o>>=1) sum+=simd_shuffle_xor(sum,o);
        const float inv=1.0f/sum;
        for(int k=0;k<per;++k) p[k]*=inv;
    } else if(a.gate==3) {
        // sigmoid_logit_add (Kolibri 1): the weights are the sigmoid of the scores, but the pick is on the scores and
        // the bias, so it is taken before the scores turn to weights
        for(int k=0;k<per;++k) {
            int e=lane+32*k;
            pick[k]=e<a.experts ? p[k]+(a.bias?a.bias[e]:0): -INFINITY;
            p[k]=e<a.experts ? 1.0f/(1.0f+exp(-p[k])) : -INFINITY;
        }
    } else if(a.gate==4) {
        // softmax_logit_add (--cache-bias): pick on scaled raw logits + bias; final weights are softmax over only the
        // chosen n_used unbiased scaled logits, matching CPU Engine::route_cached()
        for(int k=0;k<per;++k) {
            int e=lane+32*k;
            pick[k]=e<a.experts ? p[k]+(a.bias?a.bias[e]:0.0f) : -INFINITY;
        }
    } else {
        for(int k=0;k<per;++k) { float x=p[k]; p[k]=a.gate==1 ? 1.0f/(1.0f+exp(-x)) : sqrt(x>20 ? x:log(1.0f+exp(x))); }
    }
    if(a.gate!=3 && a.gate!=4) for(int k=0;k<per;++k) {
        int e=lane+32*k;
        pick[k]=e<a.experts ? p[k]+(a.bias?a.bias[e]:0): -INFINITY;
    }
    float sum=0, mine=0; int my_id=0;
    for(int j=0;j<a.used;++j) {
        float best=-INFINITY; int at=a.experts;
        for(int k=0;k<per;++k) if(pick[k]>best) {best=pick[k];at=lane+32*k;}
        for(int o=16;o;o>>=1) {
            float b=simd_shuffle_xor(best,o); int id=simd_shuffle_xor(at,o);
            if(b>best || (b==best && id<at)) {best=b;at=id;}
        }
        float pw=0;
        if(at<a.experts) {
            for(int k=0;k<per;++k) if(int(lane)+32*k==at) {pw=p[k];pick[k]=-INFINITY;}
            pw=simd_shuffle(pw,at%32);
        }
        sum+=pw;
        if(int(lane)==j) {mine=pw;my_id=at;}
    }
    if(a.gate==4) {
        const bool ok = int(lane) < a.used && my_id >= 0 && my_id < a.experts && isfinite(mine);
        float mx_c = ok ? mine : -INFINITY;
        mx_c = simd_max(mx_c);
        float wc = (ok && isfinite(mx_c)) ? exp(mine - mx_c) : 0.0f;
        float sum_c = simd_sum(wc);
        mine = wc;
        sum = sum_c;
    }
    if(int(lane)>=a.used) return;
    if(my_id<0 || my_id>=a.experts) {
        a.ids[ulong(row)*a.used+lane]=0;
        a.weights[ulong(row)*a.used+lane]=0.0f;
        return;
    }
    if(a.norm) mine/=max(sum,6.103515625e-5f);
    if(a.escale) mine*=a.escale[my_id];
    if(a.w_scale!=0) mine*=a.w_scale;
    a.ids[ulong(row)*a.used+lane]=my_id;
    a.weights[ulong(row)*a.used+lane]=mine;
}

struct ScaledArgs { device const float* x[32]; device float* acc[32]; float w[32]; int count,n; };
kernel void poly_scaled(constant ScaledArgs& a [[buffer(0)]],uint i [[thread_position_in_grid]]) {
    if(i>=uint(a.n)) return;
    for(int k=0;k<a.count;++k) a.acc[k][i]+=a.x[k][i]*a.w[k];
}
// The likeliest token and its probability: one threadgroup per row (up to 1,024 threads), its SIMD groups' results
// joined through threadgroup memory; a vocabulary of 248K was 1.8 ms on 32 threads.
kernel void poly_likeliest(constant BasicArgs& a [[buffer(0)]], uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint nt [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tm[32], ts[32];
    threadgroup int ta[32];
    device const float* x = a.p[0] + ulong(row) * a.n;
    device float* out = a.p[1] + ulong(row) * 2;
    const uint groups = (nt + 31) / 32;
    float m = -INFINITY;
    for (int i = tid; i < a.n; i += nt) m = max(m, x[i]);
    m = simd_max(m);
    if (!lane) tm[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = tm[0];
    for (uint g = 1; g < groups; ++g) m = max(m, tm[g]);
    float sum = 0;
    int at = a.n;
    for (int i = tid; i < a.n; i += nt) {
        float v = x[i];
        if (v == m) at = min(at, i);
        if (v > m - 20) sum += exp(v - m);
    }
    sum = simd_sum(sum);
    at = simd_min(at);
    if (!lane) { ts[sg] = sum; ta[sg] = at; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid) return;
    sum = 0;
    at = a.n;
    for (uint g = 0; g < groups; ++g) { sum += ts[g]; at = min(at, ta[g]); }
    reinterpret_cast<device int*>(out)[0] = at < a.n ? at : 0;
    out[1] = 1.0f / sum;
}

// The global scales of NVFP4 experts (ExpertScales; mirrors ExpertArgs in basic.cpp), as CUDA's activations put them
// on: rows of n gate values and then n up values (gu), row r's expert ids[r], or e[r] without ids; a missing scale is
// 1.  kind 0: out = the rows scaled (out may be gu); 5 and 6: poly_elementwise's kinds 5 and 6 (SwiGLU clamped at
// limit, GELU) of the scaled rows, n values a row; 1: out[r] *= gate[ids[r]], expert_weights()'s product.
struct ExpertArgs {
    device const float* gu;
    device float* out;
    device const float* gate;
    device const float* up;
    device const int* ids;
    int e[32];
    int n, rows, kind;
    float limit;
};
kernel void poly_expert_rows(constant ExpertArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (a.kind == 1) { if (i < uint(a.rows)) a.out[i] *= a.gate[a.ids[i]]; return; }
    const uint per = a.kind ? a.n : 2 * a.n, row = i / per, col = i % per;
    if (row >= uint(a.rows)) return;
    const int e = a.gate || a.up ? (a.ids ? a.ids[row] : a.e[row]) : 0;
    const float sg = a.gate ? a.gate[e] : 1.0f, su = a.up ? a.up[e] : 1.0f;
    device const float* x = a.gu + ulong(row) * 2 * a.n;
    if (!a.kind) { a.out[i] = x[col] * (col < uint(a.n) ? sg : su); return; }
    float g = x[col] * sg, u = x[a.n + col] * su, res;
    if (a.kind == 5 || a.kind == 15) { g = min(g, a.limit); u = clamp(u, -a.limit, a.limit); res = g / (1.0f + exp(-g)) * u; }
    else res = 0.5f * g * (1.0f + precise::tanh(0.7978845608028654f * g * (1.0f + 0.044715f * g * g))) * u;
    if (a.kind >= 15) reinterpret_cast<device half*>(a.out)[i] = half(res);
    else a.out[i] = res;
}
