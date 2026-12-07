// metal/src/poly/dflash2.metal - Native Metal kernels for strata::poly::DFlash2Drafter.
// Mirrors engine/src/poly/dflash2_poly.cu 1:1 with Apple Silicon optimizations (zero-smem GQA attention,
// register-only top-16 streaming, 4-SIMD-group multi-column Q8_0 / Q4_0 / BF16 fused GEMMs).
#include <metal_stdlib>
using namespace metal;

constant int kHd = 128;
constant int kAttnChunk = 64;
constant int kMaxAttnChunks = 33;
constant int kTopBlocks = 64;
constant int kTopK = 16;

constant char kIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

struct Df2Args {
    device void* p[14];
    long i64[4];
    int n[12];
    float f[4];
};

inline float df2_bf16f(ushort h) {
    return as_type<float>(uint(h) << 16);
}

inline bool df2_better(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

inline void df2_topk_step3(thread float& bv, thread int& bi, thread int& bp, ushort o) {
    const float ov = simd_shuffle_xor(bv, o);
    const int oi = simd_shuffle_xor(bi, o);
    const int op = simd_shuffle_xor(bp, o);
    if (df2_better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
        bp = op;
    }
}

inline void df2_quant_block(float v, int blk, int col, int K, device char* xq, device float* xd, uint lane) {
    const float amax = simd_max(fabs(v));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int q = clamp(int(rint(v * inv)), -127, 127);
    xq[ulong(col) * ulong(K) + ulong(blk) * 32ul + ulong(lane)] = char(q);
    if (lane == 0u) xd[ulong(col) * ulong(K >> 5) + ulong(blk)] = d;
}

// ============================================================================
// Load-time weight conversion kernels (BF16 -> F32 / row-major planar Q8_0 / Q4_0)
// ============================================================================

kernel void df2_bf16_to_f32(constant Df2Args& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (long(i) >= a.i64[0]) return;
    device const ushort* src = static_cast<device const ushort*>(a.p[0]);
    device float* dst = static_cast<device float*>(a.p[1]);
    dst[i] = df2_bf16f(src[i]) + a.f[0];
}

kernel void df2_add_const_f32(constant Df2Args& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (long(i) >= a.i64[0]) return;
    static_cast<device float*>(a.p[0])[i] += a.f[0];
}

kernel void df2_bf16_to_q8_row(constant Df2Args& a [[buffer(0)]], uint b [[thread_position_in_grid]]) {
    if (long(b) >= a.i64[0]) return;
    device const ushort* s = static_cast<device const ushort*>(a.p[0]) + ulong(b) * 32ul;
    device char* qs = static_cast<device char*>(a.p[1]) + ulong(b) * 32ul;
    device half* dpl = static_cast<device half*>(a.p[2]);
    float v[32];
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        v[i] = df2_bf16f(s[i]);
        amax = max(amax, fabs(v[i]));
    }
    const float d = amax / 127.0f;
    dpl[b] = half(d);
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    for (int i = 0; i < 32; ++i) {
        int q = clamp(int(rint(v[i] * inv)), -127, 127);
        qs[i] = char(q);
    }
}

kernel void df2_bf16_to_q4_row(constant Df2Args& a [[buffer(0)]], uint b [[thread_position_in_grid]]) {
    if (long(b) >= a.i64[0]) return;
    device const ushort* s = static_cast<device const ushort*>(a.p[0]) + ulong(b) * 32ul;
    device uchar* qs = static_cast<device uchar*>(a.p[1]) + ulong(b) * 16ul;
    device half* dpl = static_cast<device half*>(a.p[2]);
    float v[32];
    float amax = 0.0f, mx = 0.0f;
    for (int i = 0; i < 32; ++i) {
        v[i] = df2_bf16f(s[i]);
        const float av = fabs(v[i]);
        if (av > amax) {
            amax = av;
            mx = v[i];
        }
    }
    const float d = mx / -8.0f;
    dpl[b] = half(d);
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    for (int i = 0; i < 16; ++i) {
        const int q0 = clamp(int(v[i] * inv + 8.5f), 0, 15);
        const int q1 = clamp(int(v[i + 16] * inv + 8.5f), 0, 15);
        qs[i] = uchar(q0 | (q1 << 4));
    }
}

kernel void df2_bf16_to_q4_cb(constant Df2Args& a [[buffer(0)]], uint b [[thread_position_in_grid]]) {
    if (long(b) >= a.i64[0]) return;
    device const ushort* s = static_cast<device const ushort*>(a.p[0]) + ulong(b) * 32ul;
    device uchar* out = static_cast<device uchar*>(a.p[1]) + ulong(b) * 18ul;
    float v[32];
    float amax = 0.0f, mx = 0.0f;
    for (int i = 0; i < 32; ++i) {
        v[i] = df2_bf16f(s[i]);
        const float av = fabs(v[i]);
        if (av > amax) {
            amax = av;
            mx = v[i];
        }
    }
    const float d = mx / -8.0f;
    const ushort dbits = as_type<ushort>(half(d));
    out[0] = uchar(dbits & 0xffu);
    out[1] = uchar(dbits >> 8u);
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    for (int i = 0; i < 16; ++i) {
        const int q0 = clamp(int(v[i] * inv + 8.5f), 0, 15);
        const int q1 = clamp(int(v[i + 16] * inv + 8.5f), 0, 15);
        out[2 + i] = uchar(q0 | (q1 << 4));
    }
}

kernel void df2_gather_rows(constant Df2Args& a [[buffer(0)]], uint r [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const long row_bytes = a.i64[0], n_rows = a.i64[1];
    if (long(r) >= n_rows) return;
    const int idx = static_cast<device const int*>(a.p[1])[r];
    device const uchar* s = static_cast<device const uchar*>(a.p[0]) + ulong(idx) * ulong(row_bytes);
    device uchar* d = static_cast<device uchar*>(a.p[2]) + ulong(r) * ulong(row_bytes);
    for (long i = long(tid); i < row_bytes; i += 256) d[i] = s[i];
}

// ============================================================================
// Target token_embd gather, host embed fill, meta staging, and taps
// ============================================================================

inline void df2_k4_scale_min(int j, device const uchar* q, thread uchar& d, thread uchar& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6u) << 4u);
        m = (q[j + 4] >> 4u) | ((q[j] >> 6u) << 4u);
    }
}

inline float df2_load_f16(device const uchar* p) {
    const ushort u = ushort(p[0]) | (ushort(p[1]) << 8u);
    return float(as_type<half>(u));
}

kernel void df2_embed_gather(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    const int n_embd = a.n[1];
    const uint tok_type = uint(a.n[0]);
    const long n_vocab = a.i64[0];
    const int r = int(tg.y);
    const int i = int(tg.x) * 256 + int(tid);
    if (i >= n_embd) return;
    device const uchar* tok_embd = static_cast<device const uchar*>(a.p[0]);
    device const int* tokens = static_cast<device const int*>(a.p[1]);
    device float* out = static_cast<device float*>(a.p[2]);
    long tok = long(tokens[r]);
    if (tok < 0 || tok >= n_vocab) tok = 0;
    float v = 0.0f;
    if (tok_type == 0u) {
        v = reinterpret_cast<device const float*>(tok_embd)[ulong(tok) * ulong(n_embd) + uint(i)];
    } else if (tok_type == 1u) {
        v = float(reinterpret_cast<device const half*>(tok_embd)[ulong(tok) * ulong(n_embd) + uint(i)]);
    } else if (tok_type == 30u) {
        v = df2_bf16f(reinterpret_cast<device const ushort*>(tok_embd)[ulong(tok) * ulong(n_embd) + uint(i)]);
    } else if (tok_type == 2u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 5) + ulong(i >> 5)) * 18ul;
        const float d = df2_load_f16(blk);
        const int j = i & 31;
        const uchar b = blk[2 + (j & 15)];
        const int q = (j < 16) ? (b & 15) : (b >> 4);
        v = float(q - 8) * d;
    } else if (tok_type == 6u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 5) + ulong(i >> 5)) * 22ul;
        const float d = df2_load_f16(blk);
        const uint qh = uint(blk[2]) | (uint(blk[3]) << 8u) | (uint(blk[4]) << 16u) | (uint(blk[5]) << 24u);
        const int j = i & 31, jl = j & 15;
        const uchar b = blk[6 + jl];
        const int lo4 = (j < 16) ? (b & 15) : (b >> 4);
        const int hi1 = (j < 16) ? int(((qh >> jl) & 1u) << 4u) : int(((qh >> (jl + 16)) & 1u) << 4u);
        v = float((lo4 | hi1) - 16) * d;
    } else if (tok_type == 8u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 5) + ulong(i >> 5)) * 34ul;
        const float d = df2_load_f16(blk);
        v = d * float(as_type<char>(blk[2 + (i & 31)]));
    } else if (tok_type == 12u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 8) + ulong(i >> 8)) * 144ul;
        const float d = df2_load_f16(blk), dmin = df2_load_f16(blk + 2);
        const int rem = i & 255, sb = rem >> 5, l = rem & 31;
        uchar s0, m0;
        df2_k4_scale_min(sb, blk + 4, s0, m0);
        const uchar b = blk[16 + 32 * (sb >> 1) + l];
        const int qv = (sb & 1) ? (b >> 4) : (b & 15);
        v = d * float(s0) * float(qv) - dmin * float(m0);
    } else if (tok_type == 13u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 8) + ulong(i >> 8)) * 176ul;
        const float d = df2_load_f16(blk), dmin = df2_load_f16(blk + 2);
        const int rem = i & 255, sb = rem >> 5, l = rem & 31;
        uchar s0, m0;
        df2_k4_scale_min(sb, blk + 4, s0, m0);
        const uchar b = blk[48 + 32 * (sb >> 1) + l];
        const uchar qh = blk[16 + l];
        const int qv = ((sb & 1) ? (b >> 4) : (b & 15)) + ((qh & (1u << sb)) ? 16 : 0);
        v = d * float(s0) * float(qv) - dmin * float(m0);
    } else if (tok_type == 14u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 8) + ulong(i >> 8)) * 210ul;
        const float d = df2_load_f16(blk + 208);
        const int rem = i & 255, half_i = rem >> 7, rem128 = rem & 127, q_grp = rem128 >> 5, l = rem128 & 31;
        device const uchar* ql = blk + half_i * 64;
        device const uchar* qh = blk + 128 + half_i * 32;
        device const char* sc = reinterpret_cast<device const char*>(blk + 192 + half_i * 8);
        const int is = l >> 4;
        int q = 0;
        if (q_grp == 0) q = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        else if (q_grp == 1) q = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        else if (q_grp == 2) q = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        else q = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        v = d * float(sc[is + q_grp * 2]) * float(q);
    } else if (tok_type == 20u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 5) + ulong(i >> 5)) * 18ul;
        const float d = df2_load_f16(blk);
        const int j = i & 31;
        const uchar b = blk[2 + (j & 15)];
        const int q = (j < 16) ? (b & 15) : (b >> 4);
        v = d * float(kIq4NlValues[q]);
    } else if (tok_type == 23u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 8) + ulong(i >> 8)) * 136ul;
        const float d = df2_load_f16(blk);
        const ushort sh = ushort(blk[2]) | (ushort(blk[3]) << 8u);
        const int rem = i & 255, ib = rem >> 5, j = rem & 31;
        const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * float(ls - 32);
        const uchar b = blk[8 + ib * 16 + (j & 15)];
        const int q = (j < 16) ? (b & 15) : (b >> 4);
        v = dl * float(kIq4NlValues[q]);
    }
    out[ulong(r) * ulong(n_embd) + uint(i)] = v;
}

kernel void df2_host_embed_fill(constant Df2Args& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    const int n_embd = a.n[0], rows = a.n[1];
    if (int(i) >= n_embd) return;
    device const float* anchor = static_cast<device const float*>(a.p[0]);
    device const float* mask = static_cast<device const float*>(a.p[1]);
    device float* out = static_cast<device float*>(a.p[2]);
    out[i] = anchor[i];
    const float mv = mask[i];
    for (int r = 1; r < rows; ++r) out[ulong(r) * ulong(n_embd) + ulong(i)] = mv;
}

kernel void df2_copy_i32(constant Df2Args& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (int(i) < a.n[0]) static_cast<device int*>(a.p[0])[i] = static_cast<device const int*>(a.p[1])[i];
}

kernel void df2_iota_pos(constant Df2Args& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (int(i) < a.n[1]) static_cast<device int*>(a.p[0])[i] = a.n[0] + int(i);
}

kernel void df2_tap_hc_mean(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const int n = a.n[0], hc = a.n[1];
    const long out_stride = a.i64[0];
    const int i = int(tg.x) * 256 + int(tid);
    const int r = int(tg.y);
    if (i >= n) return;
    device const float* R = static_cast<device const float*>(a.p[0]);
    device float* out = static_cast<device float*>(a.p[1]);
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[(ulong(r) * ulong(hc) + ulong(c)) * ulong(n) + ulong(i)];
    out[ulong(r) * ulong(out_stride) + ulong(i)] = s / float(hc);
}

kernel void df2_tap_copy_rows(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const int n = a.n[0];
    const long src_stride = a.i64[0], out_stride = a.i64[1];
    const int i = int(tg.x) * 256 + int(tid);
    const int r = int(tg.y);
    if (i >= n) return;
    device const float* src = static_cast<device const float*>(a.p[0]);
    device float* out = static_cast<device float*>(a.p[1]);
    out[ulong(r) * ulong(out_stride) + ulong(i)] = src[ulong(r) * ulong(src_stride) + ulong(i)];
}

// ============================================================================
// Planar Q8 quantization + fused conv / rms / swiglu / rope / kv_ring
// ============================================================================

kernel void df2_quant_rows(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    const int K = a.n[0];
    const int blk = int(tg.x) * 8 + int(tid >> 5u);
    const int col = int(tg.y);
    const uint lane = tid & 31u;
    if (blk * 32 >= K) return;
    device const float* x = static_cast<device const float*>(a.p[0]);
    device char* xq = static_cast<device char*>(a.p[1]);
    device float* xd = static_cast<device float*>(a.p[2]);
    const float v = x[ulong(col) * ulong(K) + ulong(blk) * 32ul + ulong(lane)];
    df2_quant_block(v, blk, col, K, xq, xd, lane);
}

kernel void df2_rms_quant(constant Df2Args& a [[buffer(0)]], uint col [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    const int N = a.n[0];
    const float eps = a.f[0];
    const uint warp = tid >> 5u, lane = tid & 31u;
    device const float* h = static_cast<device const float*>(a.p[0]) + ulong(col) * ulong(N);
    device const float* gamma = static_cast<device const float*>(a.p[1]);
    device float* xn = a.p[2] ? (static_cast<device float*>(a.p[2]) + ulong(col) * ulong(N)) : nullptr;
    device char* xq = static_cast<device char*>(a.p[3]);
    device float* xd = static_cast<device float*>(a.p[4]);

    float ss = 0.0f;
    for (int i = int(tid); i < N; i += 256) {
        const float v = h[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    const float scale = rsqrt(tot / float(N) + eps);
    for (int blk = int(warp); blk * 32 < N; blk += 8) {
        const int i = blk * 32 + int(lane);
        const float v = h[i] * scale * gamma[i];
        if (xn) xn[i] = v;
        if (xq) df2_quant_block(v, blk, int(col), N, xq, xd, lane);
    }
}

kernel void df2_conv_quant(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    const int H = a.n[0], group = a.n[1], dyn_stride = a.n[2];
    const int blk = int(tg.x) * 8 + int(tid >> 5u);
    const int b = int(tg.y);
    const uint lane = tid & 31u;
    if (blk * 32 >= H) return;
    const int c = blk * 32 + int(lane);
    const int groups = H / group;
    device const float* x = static_cast<device const float*>(a.p[0]);
    device const float* dyn = static_cast<device const float*>(a.p[1]);
    device const float* base = static_cast<device const float*>(a.p[2]);
    device float* xc = static_cast<device float*>(a.p[3]);
    device char* xq = static_cast<device char*>(a.p[4]);
    device float* xd = static_cast<device float*>(a.p[5]);

    float acc = 0.0f;
    for (int o = 0; o < 2; ++o) {
        if (b - o < 0) continue;
        const float k = base[o * H + c] + dyn[ulong(b) * ulong(dyn_stride) + ulong(o * groups + c / group)];
        acc = fma(k, x[ulong(b - o) * ulong(H) + ulong(c)], acc);
    }
    if (xc) xc[ulong(b) * ulong(H) + ulong(c)] = acc;
    if (xq) df2_quant_block(acc, blk, b, H, xq, xd, lane);
}

// 256 threads (8 warps), caches up to 12 blocks/warp (supports H <= 3072 in registers).
kernel void df2_conv_rms_quant(constant Df2Args& a [[buffer(0)]], uint b_u [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    const int b = int(b_u);
    const int H = a.n[0], group = a.n[1], dyn_stride = a.n[2];
    const float eps = a.f[0];
    const int groups = H / group, nb = H >> 5;
    const uint warp = tid >> 5u, lane = tid & 31u;

    device const float* x = static_cast<device const float*>(a.p[0]);
    device const float* dyn = static_cast<device const float*>(a.p[1]);
    device const float* base = static_cast<device const float*>(a.p[2]);
    device float* h = static_cast<device float*>(a.p[3]);
    device const float* gamma = static_cast<device const float*>(a.p[4]);
    device float* xn = static_cast<device float*>(a.p[5]);
    device char* xq = static_cast<device char*>(a.p[6]);
    device float* xd = static_cast<device float*>(a.p[7]);

    float v[12];
    float ss = 0.0f;
    for (int j = 0; j < 12; ++j) {
        const int blk = int(warp) + j * 8;
        v[j] = 0.0f;
        if (blk < nb) {
            const int c = blk * 32 + int(lane);
            float acc = 0.0f;
            for (int o = 0; o < 2; ++o) {
                if (b - o < 0) continue;
                const float k = base[o * H + c] + dyn[ulong(b) * ulong(dyn_stride) + ulong(o * groups + c / group)];
                acc = fma(k, x[ulong(b - o) * ulong(H) + ulong(c)], acc);
            }
            const ulong idx = ulong(b) * ulong(H) + ulong(c);
            const float val = h[idx] + acc;
            h[idx] = val;
            v[j] = val;
            ss = fma(val, val, ss);
        }
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    const float scale = rsqrt(tot / float(H) + eps);
    for (int j = 0; j < 12; ++j) {
        const int blk = int(warp) + j * 8;
        if (blk < nb) {
            const int c = blk * 32 + int(lane);
            const float y = v[j] * scale * gamma[c];
            if (xn) xn[ulong(b) * ulong(H) + ulong(c)] = y;
            if (xq) df2_quant_block(y, blk, b, H, xq, xd, lane);
        }
    }
}

kernel void df2_swiglu_quant(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    const int I = a.n[0];
    const int blk = int(tg.x) * 8 + int(tid >> 5u);
    const int b = int(tg.y);
    const uint lane = tid & 31u;
    if (blk * 32 >= I) return;
    const ulong i = ulong(b) * ulong(I) + ulong(blk) * 32ul + ulong(lane);
    const float g = static_cast<device const float*>(a.p[0])[i];
    const float u = static_cast<device const float*>(a.p[1])[i];
    const float y = (g / (1.0f + exp(-g))) * u;
    if (a.p[2]) static_cast<device float*>(a.p[2])[i] = y;
    if (a.p[3]) df2_quant_block(y, blk, b, I, static_cast<device char*>(a.p[3]), static_cast<device float*>(a.p[4]), lane);
}

// Double-float angle calculation + modulo 2*pi reduction so RoPE stays accurate across 1M+ positions without fp64.
kernel void df2_rope_table(constant Df2Args& a [[buffer(0)]], uint r [[threadgroup_position_in_grid]],
                           uint i [[thread_index_in_threadgroup]]) {
    if (int(r) >= a.n[0] || i >= 64u) return;
    const int pos = static_cast<device const int*>(a.p[0])[r];
    const float inv_hi = static_cast<device const float*>(a.p[1])[i];
    const float inv_lo = static_cast<device const float*>(a.p[2])[i];
    device float* table = static_cast<device float*>(a.p[3]);

    const float p_hi = float(pos & ~1023);
    const float p_lo = float(pos & 1023);
    // Double-float product: (p_hi + p_lo) * (inv_hi + inv_lo)
    const float hi0 = p_hi * inv_hi;
    const float err0 = fma(p_hi, inv_hi, -hi0);
    const float lo0 = fma(p_lo, inv_hi, fma(p_hi, inv_lo, p_lo * inv_lo + err0));
    const float s = hi0 + lo0;
    const float s_lo = lo0 - (s - hi0);

    // Modulo 2*pi in double-float
    const float two_pi_hi = 6.2831854820251465f;
    const float two_pi_lo = -1.7484555314695172e-7f;
    const float k = rint(s / two_pi_hi);
    const float r_hi = fma(-k, two_pi_hi, s);
    const float ang = r_hi + (s_lo - k * two_pi_lo);
    table[(r * 2u + 0u) * 64u + i] = cos(ang);
    table[(r * 2u + 1u) * 64u + i] = sin(ang);
}

kernel void df2_norm_rope_qk(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint d [[thread_index_in_threadgroup]]) {
    threadgroup float red[4];
    threadgroup float y[kHd];
    const int r = int(tg.x), hh = int(tg.y);
    const int q_heads = a.n[0], k_heads = a.n[1];
    const float eps = a.f[0];
    const bool isq = hh < q_heads;
    const int h = isq ? hh : (hh - q_heads);
    const int heads = isq ? q_heads : k_heads;
    device const float* in = static_cast<device const float*>(isq ? a.p[0] : a.p[1]);
    device const float* gamma = static_cast<device const float*>(isq ? a.p[2] : a.p[3]);
    device const float* table = static_cast<device const float*>(a.p[4]);
    device float* out = static_cast<device float*>(isq ? a.p[5] : a.p[6]);

    const ulong idx = (ulong(r) * ulong(heads) + ulong(h)) * ulong(kHd) + ulong(d);
    const float x = in[idx];
    const float ss = simd_sum(x * x);
    if ((d & 31u) == 0u) red[d >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v = x * rsqrt((red[0] + red[1] + red[2] + red[3]) / float(kHd) + eps) * gamma[d];
    y[d] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = d & 63u;
    const float c = table[(ulong(r) * 2ul + 0ul) * 64ul + i];
    const float sn = table[(ulong(r) * 2ul + 1ul) * 64ul + i];
    out[idx] = d < 64u ? (v * c - y[d + 64u] * sn) : (v * c + y[d - 64u] * sn);
}

kernel void df2_kv_ring(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint d [[thread_index_in_threadgroup]]) {
    threadgroup float red[4];
    threadgroup float y[kHd];
    const int r = int(tg.x), h = int(tg.y);
    const int slots = a.n[0], heads = a.n[1];
    const float eps = a.f[0];
    device const float* kin = static_cast<device const float*>(a.p[0]);
    device const float* vin = static_cast<device const float*>(a.p[1]);
    device const float* gk = static_cast<device const float*>(a.p[2]);
    device const int* pos = static_cast<device const int*>(a.p[3]);
    device const float* table = static_cast<device const float*>(a.p[4]);
    device float* kring = static_cast<device float*>(a.p[5]);
    device float* vring = static_cast<device float*>(a.p[6]);
    device long* tag = static_cast<device long*>(a.p[7]);
    device const int* epoch_ptr = static_cast<device const int*>(a.p[8]);

    const ulong idx = (ulong(r) * ulong(heads) + ulong(h)) * ulong(kHd) + ulong(d);
    const float x = kin[idx];
    const float ss = simd_sum(x * x);
    if ((d & 31u) == 0u) red[d >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v = x * rsqrt((red[0] + red[1] + red[2] + red[3]) / float(kHd) + eps) * gk[d];
    y[d] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = d & 63u;
    const float c = table[(ulong(r) * 2ul + 0ul) * 64ul + i];
    const float sn = table[(ulong(r) * 2ul + 1ul) * 64ul + i];
    const int pr = pos[r];
    const int slot = pr % slots;
    const ulong at = (ulong(h) * ulong(slots) + ulong(slot)) * ulong(kHd) + ulong(d);
    kring[at] = d < 64u ? (v * c - y[d + 64u] * sn) : (v * c + y[d - 64u] * sn);
    vring[at] = vin[idx];
    if (tag != nullptr && h == 0 && d == 0u) tag[slot] = (long(*epoch_ptr) << 32) | long(pr);
}

// ============================================================================
// Zero-smem, zero-barrier GQA Attention (128 threads = 4 SIMD groups = 4 Q heads per (tile, row, chunk))
// ============================================================================

kernel void df2_attn_part(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    const int ring_slots = a.n[0], window = a.n[1], n_heads = a.n[2], n_kv = a.n[3];
    const int q_tiles = a.n[4], n_blk = a.n[5], is_causal = a.n[6];
    const int gqa = q_tiles * 4;
    const int n_tiles = n_kv * q_tiles;

    const int tile_idx = int(tg.x) / n_blk;
    const int row = int(tg.x) - tile_idx * n_blk;
    const int chunk = int(tg.y);
    const int sg = int(tid >> 5u);
    const uint lane = tid & 31u;

    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx - kvh * q_tiles;
    const int qi = row * 4 + sg;
    const int qh = kvh * gqa + qt * 4 + sg;

    const int s = *static_cast<device const int*>(a.p[5]);
    const int lo = (window > 0 && s - (window - 1) > 0) ? (s - (window - 1)) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + n_blk;
    const int k_begin = chunk * kAttnChunk;
    if (k_begin >= nkeys) return;

    device const float* q = static_cast<device const float*>(a.p[0]);
    device const float* kring = static_cast<device const float*>(a.p[1]);
    device const float* vring = static_cast<device const float*>(a.p[2]);
    device const float* kblk = static_cast<device const float*>(a.p[3]);
    device const float* vblk = static_cast<device const float*>(a.p[4]);
    device float* part = static_cast<device float*>(a.p[6]);
    device const long* tag = static_cast<device const long*>(a.p[7]);
    device const int* epoch_ptr = static_cast<device const int*>(a.p[8]);
    const long ep = tag != nullptr ? (long(*epoch_ptr) << 32) : 0L;

    const float scale = rsqrt(float(kHd));
    const float4 qv = (*reinterpret_cast<device const float4*>(
        q + (ulong(row) * ulong(n_heads) + ulong(qh)) * ulong(kHd) + ulong(lane) * 4ul)) * scale;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 ov = float4(0.0f);

    const int k_end = min(k_begin + kAttnChunk, nkeys);
    const ulong kv_ring_base = ulong(kvh) * ulong(ring_slots);
    for (int k = k_begin; k < k_end; ++k) {
        bool ok = true;
        ulong off = 0;
        if (k < nctx) {
            const int p = lo + k;
            const int slot = p % ring_slots;
            if (window > 0 && p <= s + row - window) ok = false;
            if (ok && tag != nullptr && tag[slot] != (ep | long(p))) ok = false;
            off = (kv_ring_base + ulong(slot)) * ulong(kHd) + ulong(lane) * 4ul;
        } else {
            if (is_causal && (k - nctx) > row) ok = false;
            off = (ulong(k - nctx) * ulong(n_kv) + ulong(kvh)) * ulong(kHd) + ulong(lane) * 4ul;
        }
        if (!ok) continue;

        const float4 kv = *reinterpret_cast<device const float4*>((k < nctx ? kring : kblk) + off);
        const float sc = simd_sum(dot(qv, kv));
        const float mn = max(m_i, sc);
        const float corr = (m_i == -INFINITY) ? 0.0f : exp(m_i - mn);
        const float p = exp(sc - mn);
        l_i = l_i * corr + p;
        m_i = mn;

        const float4 vv = *reinterpret_cast<device const float4*>((k < nctx ? vring : vblk) + off);
        ov = fma(float4(p), vv, ov * corr);
    }

    device float* pbase = part + ((ulong(chunk) * ulong(n_tiles) + ulong(tile_idx)) * 32ul + ulong(qi)) * 130ul;
    if (lane == 0u) {
        pbase[0] = m_i;
        pbase[1] = l_i;
    }
    *reinterpret_cast<device float4*>(pbase + 2u + lane * 4u) = ov;
}

kernel void df2_attn_merge(constant Df2Args& a [[buffer(0)]], uint grp [[threadgroup_position_in_grid]],
                           uint d [[thread_index_in_threadgroup]]) {
    const int window = a.n[0], n_heads = a.n[1], n_kv = a.n[2], q_tiles = a.n[3], n_blk = a.n[4];
    const int tile_idx = int(grp >> 5u);
    const int qi = int(grp & 31u);
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx - kvh * q_tiles;
    const int gqa = q_tiles * 4;
    const int n_tiles = n_kv * q_tiles;
    const int row = qi >> 2;
    const int g = qt * 4 + (qi & 3);
    if (row >= n_blk) return;

    const int s = *static_cast<device const int*>(a.p[1]);
    const int lo = (window > 0 && s - (window - 1) > 0) ? (s - (window - 1)) : 0;
    const int nkeys = (s - lo) + n_blk;
    int active_chunks = (nkeys + kAttnChunk - 1) / kAttnChunk;
    active_chunks = clamp(active_chunks, 1, kMaxAttnChunks);

    device const float* part = static_cast<device const float*>(a.p[0]);
    device float* ao_out = static_cast<device float*>(a.p[2]);
    device char* xq = static_cast<device char*>(a.p[3]);
    device float* xd = static_cast<device float*>(a.p[4]);

    float M = -INFINITY;
    for (int c = 0; c < active_chunks; ++c) {
        M = max(M, part[((ulong(c) * ulong(n_tiles) + ulong(tile_idx)) * 32ul + ulong(qi)) * 130ul]);
    }
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < active_chunks; ++c) {
        device const float* p = part + ((ulong(c) * ulong(n_tiles) + ulong(tile_idx)) * 32ul + ulong(qi)) * 130ul;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : exp(mc - M);
        L += p[1] * w;
        o = fma(p[2u + d], w, o);
    }
    const float val = L > 0.0f ? (o / L) : 0.0f;
    const int qh = kvh * gqa + g;
    if (ao_out != nullptr) ao_out[(ulong(row) * ulong(n_heads) + ulong(qh)) * ulong(kHd) + ulong(d)] = val;
    if (xq != nullptr) df2_quant_block(val, qh * (kHd >> 5) + int(d >> 5u), row, n_heads * kHd, xq, xd, d & 31u);
}

// ============================================================================
// Multi-Column Fused GEMMs (1..3 matrices, 1..8 cols, 4 SIMD groups = 4 rows/TG)
// ============================================================================

inline int df2_pick_seg(constant Df2Args& a, int row_g) {
    int s = 0;
    if (a.n[6] > 1 && row_g >= a.n[3]) s = 1;
    if (a.n[6] > 2 && row_g >= a.n[5]) s = 2;
    return s;
}

kernel void df2_gemm_q8(constant Df2Args& a [[buffer(0)]], uint grp [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    const int row_g = int(grp) * 4 + int(sg);
    if (row_g >= a.n[7]) return;

    const int seg = df2_pick_seg(a, row_g);
    const int n_out = a.n[seg * 2];
    const int local_row = row_g - a.n[seg * 2 + 1];
    const int n_in = a.n[8], ncols = a.n[9];
    const int nb = n_in >> 5;

    device const char* wq = static_cast<device const char*>(a.p[seg * 3 + 0]) + ulong(local_row) * ulong(n_in);
    device const half* wd = static_cast<device const half*>(a.p[seg * 3 + 1]) + ulong(local_row) * ulong(nb);
    device float* y = static_cast<device float*>(a.p[seg * 3 + 2]);
    device const char* xq = static_cast<device const char*>(a.p[9]);
    device const float* xd = static_cast<device const float*>(a.p[10]);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int start = int(lane) * 16; start < n_in; start += 512) {
        const int blk = start >> 5;
        const float dw = float(wd[blk]);
        device const char4* w4 = reinterpret_cast<device const char4*>(wq + start);
        const float4 wf0 = float4(w4[0]), wf1 = float4(w4[1]), wf2 = float4(w4[2]), wf3 = float4(w4[3]);
        for (int c = 0; c < 8; ++c) {
            if (c >= ncols) break;
            const float dx = xd[ulong(c) * ulong(nb) + ulong(blk)];
            device const char4* x4 = reinterpret_cast<device const char4*>(xq + ulong(c) * ulong(n_in) + ulong(start));
            const float s = dot(wf0, float4(x4[0])) + dot(wf1, float4(x4[1])) +
                            dot(wf2, float4(x4[2])) + dot(wf3, float4(x4[3]));
            acc[c] = fma(dw * dx, s, acc[c]);
        }
    }
    for (int c = 0; c < 8; ++c) {
        if (c >= ncols) break;
        const float sum = simd_sum(acc[c]);
        if (lane == 0u) y[ulong(c) * ulong(n_out) + ulong(local_row)] = sum;
    }
}

kernel void df2_gemm_q4(constant Df2Args& a [[buffer(0)]], uint grp [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    const int row_g = int(grp) * 4 + int(sg);
    if (row_g >= a.n[7]) return;

    const int seg = df2_pick_seg(a, row_g);
    const int n_out = a.n[seg * 2];
    const int local_row = row_g - a.n[seg * 2 + 1];
    const int n_in = a.n[8], ncols = a.n[9];
    const int nb = n_in >> 5;

    device const uchar* wq = static_cast<device const uchar*>(a.p[seg * 3 + 0]) + ulong(local_row) * ulong(n_in >> 1);
    device const half* wd = static_cast<device const half*>(a.p[seg * 3 + 1]) + ulong(local_row) * ulong(nb);
    device float* y = static_cast<device float*>(a.p[seg * 3 + 2]);
    device const char* xq = static_cast<device const char*>(a.p[9]);
    device const float* xd = static_cast<device const float*>(a.p[10]);

    const uint hi_half = lane & 1u;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int start = int(lane) * 16; start < n_in; start += 512) {
        const int blk = start >> 5;
        const float dw = float(wd[blk]);
        device const uchar4* wb = reinterpret_cast<device const uchar4*>(wq + ulong(blk) * 16ul);
        const uchar4 b0 = wb[0], b1 = wb[1], b2 = wb[2], b3 = wb[3];
        const float4 wf0 = hi_half ? (float4(b0 >> 4u) - 8.0f) : (float4(b0 & 15u) - 8.0f);
        const float4 wf1 = hi_half ? (float4(b1 >> 4u) - 8.0f) : (float4(b1 & 15u) - 8.0f);
        const float4 wf2 = hi_half ? (float4(b2 >> 4u) - 8.0f) : (float4(b2 & 15u) - 8.0f);
        const float4 wf3 = hi_half ? (float4(b3 >> 4u) - 8.0f) : (float4(b3 & 15u) - 8.0f);
        for (int c = 0; c < 8; ++c) {
            if (c >= ncols) break;
            const float dx = xd[ulong(c) * ulong(nb) + ulong(blk)];
            device const char4* x4 = reinterpret_cast<device const char4*>(xq + ulong(c) * ulong(n_in) + ulong(start));
            const float s = dot(wf0, float4(x4[0])) + dot(wf1, float4(x4[1])) +
                            dot(wf2, float4(x4[2])) + dot(wf3, float4(x4[3]));
            acc[c] = fma(dw * dx, s, acc[c]);
        }
    }
    for (int c = 0; c < 8; ++c) {
        if (c >= ncols) break;
        const float sum = simd_sum(acc[c]);
        if (lane == 0u) y[ulong(c) * ulong(n_out) + ulong(local_row)] = sum;
    }
}

kernel void df2_gemm_bf16(constant Df2Args& a [[buffer(0)]], uint grp [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    const int row_g = int(grp) * 4 + int(sg);
    if (row_g >= a.n[7]) return;

    const int seg = df2_pick_seg(a, row_g);
    const int n_out = a.n[seg * 2];
    const int local_row = row_g - a.n[seg * 2 + 1];
    const int n_in = a.n[8], ncols = a.n[9];
    const int n4 = n_in >> 2;

    device const ushort4* w4 = reinterpret_cast<device const ushort4*>(
        static_cast<device const ushort*>(a.p[seg * 3 + 0]) + ulong(local_row) * ulong(n_in));
    device float* y = static_cast<device float*>(a.p[seg * 3 + 2]);
    device const float4* x4 = static_cast<device const float4*>(a.p[9]);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k = int(lane); k < n4; k += 32) {
        const ushort4 u = w4[k];
        const float4 wf = float4(df2_bf16f(u.x), df2_bf16f(u.y), df2_bf16f(u.z), df2_bf16f(u.w));
        for (int c = 0; c < 8; ++c) {
            if (c >= ncols) break;
            acc[c] += dot(wf, x4[ulong(c) * ulong(n4) + ulong(k)]);
        }
    }
    for (int c = 0; c < 8; ++c) {
        if (c >= ncols) break;
        const float sum = simd_sum(acc[c]);
        if (lane == 0u) y[ulong(c) * ulong(n_out) + ulong(local_row)] = sum;
    }
}

// ============================================================================
// Top-16 Streaming + Candidate Selector Walk (<= 8 KiB TG memory)
// ============================================================================

kernel void df2_topk_part(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float wv[8];
    threadgroup int wi[8], wt[8];

    const int n = a.n[0];
    const int row = int(tg.x), blk = int(tg.y);
    const uint lane = tid & 31u, warp = tid >> 5u;
    const int cs = (n + kTopBlocks - 1) / kTopBlocks;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);

    float lv[kTopK];
    int li[kTopK];
    for (int j = 0; j < kTopK; ++j) {
        lv[j] = -INFINITY;
        li[j] = 0x7fffffff;
    }

    device const float* lrow = static_cast<device const float*>(a.p[0]) + ulong(row) * ulong(n);
    for (int i = c0 + int(tid); i < c1; i += 256) {
        float v = lrow[i];
        int id = i;
        if (!(v > lv[kTopK - 1])) continue;
        for (int j = 0; j < kTopK; ++j) {
            if (v > lv[j]) {
                const float tv = lv[j];
                const int ti = li[j];
                lv[j] = v;
                li[j] = id;
                v = tv;
                id = ti;
            }
        }
    }

    device float* cval = static_cast<device float*>(a.p[1]);
    device int* cidx = static_cast<device int*>(a.p[2]);
    for (int k = 0; k < kTopK; ++k) {
        float v = lv[0];
        int id = li[0];
        int who = int(tid);
        df2_topk_step3(v, id, who, 16);
        df2_topk_step3(v, id, who, 8);
        df2_topk_step3(v, id, who, 4);
        df2_topk_step3(v, id, who, 2);
        df2_topk_step3(v, id, who, 1);
        if (lane == 0u) {
            wv[warp] = v;
            wi[warp] = id;
            wt[warp] = who;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bv = wv[0];
        int bi = wi[0], bw = wt[0];
        for (int w = 1; w < 8; ++w) {
            if (df2_better(wv[w], wi[w], bv, bi)) {
                bv = wv[w];
                bi = wi[w];
                bw = wt[w];
            }
        }
        if (tid == 0u) {
            const ulong o = (ulong(row) * ulong(kTopBlocks) + ulong(blk)) * ulong(kTopK) + ulong(k);
            cval[o] = bv;
            cidx[o] = (bv == -INFINITY) ? -1 : bi;
        }
        if (int(tid) == bw) {
            for (int j = 0; j < kTopK - 1; ++j) {
                lv[j] = lv[j + 1];
                li[j] = li[j + 1];
            }
            lv[kTopK - 1] = -INFINITY;
            li[kTopK - 1] = 0x7fffffff;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void df2_topk_merge(constant Df2Args& a [[buffer(0)]], uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr int NC = kTopBlocks * kTopK;
    threadgroup float sv[NC];
    threadgroup int si[NC];
    threadgroup float wv[8];
    threadgroup int wi[8], wp[8];

    device const float* cval = static_cast<device const float*>(a.p[0]);
    device const int* cidx = static_cast<device const int*>(a.p[1]);
    device const int* idx_map = static_cast<device const int*>(a.p[2]);
    device float* val = static_cast<device float*>(a.p[3]);
    device int* tok = static_cast<device int*>(a.p[4]);

    for (int i = int(tid); i < NC; i += 256) {
        sv[i] = cval[ulong(row) * ulong(NC) + ulong(i)];
        si[i] = cidx[ulong(row) * ulong(NC) + ulong(i)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < kTopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bp = -1;
        for (int i = int(tid); i < NC; i += 256) {
            if (si[i] >= 0 && df2_better(sv[i], si[i], bv, bi)) {
                bv = sv[i];
                bi = si[i];
                bp = i;
            }
        }
        df2_topk_step3(bv, bi, bp, 16);
        df2_topk_step3(bv, bi, bp, 8);
        df2_topk_step3(bv, bi, bp, 4);
        df2_topk_step3(bv, bi, bp, 2);
        df2_topk_step3(bv, bi, bp, 1);
        if ((tid & 31u) == 0u) {
            wv[tid >> 5u] = bv;
            wi[tid >> 5u] = bi;
            wp[tid >> 5u] = bp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float v = wv[0];
            int ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w) {
                if (df2_better(wv[w], wi[w], v, ix)) {
                    v = wv[w];
                    ix = wi[w];
                    p = wp[w];
                }
            }
            if (p >= 0) si[p] = -1;
            val[row * uint(kTopK) + uint(k)] = v;
            tok[row * uint(kTopK) + uint(k)] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline float df2_q4row_at(device const uchar* row, int i) {
    device const uchar* blk = row + ulong(i >> 5) * 18ul;
    const float d = df2_load_f16(blk);
    const int j = i & 31;
    const uchar b = blk[2 + (j & 15)];
    return float(((j < 16) ? (b & 15) : (b >> 4)) - 8) * d;
}

template <bool Q4>
kernel void df2_select_kernel(constant Df2Args& a [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float vp[256];
    threadgroup float sc[kTopK];
    threadgroup int prev;

    device const float* hp = static_cast<device const float*>(a.p[0]);
    device const float* unary = static_cast<device const float*>(a.p[1]);
    device const int* tok = static_cast<device const int*>(a.p[2]);
    device const ushort* pred_cb = static_cast<device const ushort*>(a.p[3]);
    device const ushort* succ_cb = static_cast<device const ushort*>(a.p[4]);
    device const int* anchor_tok = static_cast<device const int*>(a.p[5]);
    device int* out_tok = static_cast<device int*>(a.p[6]);
    device float* out_prob = static_cast<device float*>(a.p[7]);
    const long vocab_size = a.i64[0];
    const int rank = a.n[0], rows = a.n[1];
    const float out_mult = a.f[0], softcap = a.f[1];

    const uint w = tid >> 5u, lane = tid & 31u;
    if (tid == 0u) {
        int anc = *anchor_tok;
        if (anc < 0 || long(anc) >= vocab_size) anc = 0;
        prev = anc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = 0; i < rows; ++i) {
        if (Q4) {
            device const uchar* pr = reinterpret_cast<device const uchar*>(pred_cb) + ulong(prev) * ulong((rank >> 5) * 18);
            vp[tid] = df2_q4row_at(pr, int(tid)) * hp[ulong(i) * ulong(rank) + ulong(tid)];
        } else {
            vp[tid] = df2_bf16f(pred_cb[ulong(prev) * ulong(rank) + ulong(tid)]) * hp[ulong(i) * ulong(rank) + ulong(tid)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = int(w) * 2; j < int(w) * 2 + 2; ++j) {
            const int t = tok[i * kTopK + j];
            const bool valid = t >= 0 && long(t) < vocab_size;
            float acc = 0.0f;
            if (valid) {
                if (Q4) {
                    device const uchar* sr = reinterpret_cast<device const uchar*>(succ_cb) + ulong(t) * ulong((rank >> 5) * 18);
                    for (int e = 0; e < 8; ++e) acc = fma(df2_q4row_at(sr, int(lane) * 8 + e), vp[lane * 8u + uint(e)], acc);
                } else {
                    device const ushort4* sr = reinterpret_cast<device const ushort4*>(
                        succ_cb + ulong(t) * ulong(rank) + ulong(lane) * 8ul);
                    const ushort4 u0 = sr[0], u1 = sr[1];
                    const float4 s0 = float4(df2_bf16f(u0.x), df2_bf16f(u0.y), df2_bf16f(u0.z), df2_bf16f(u0.w));
                    const float4 s1 = float4(df2_bf16f(u1.x), df2_bf16f(u1.y), df2_bf16f(u1.z), df2_bf16f(u1.w));
                    const uint b0 = lane * 8u;
                    const float4 v0 = float4(vp[b0], vp[b0 + 1u], vp[b0 + 2u], vp[b0 + 3u]);
                    const float4 v1 = float4(vp[b0 + 4u], vp[b0 + 5u], vp[b0 + 6u], vp[b0 + 7u]);
                    acc = dot(s0, v0) + dot(s1, v1);
                }
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                float s = valid ? (unary[i * kTopK + j] * out_mult + acc) : -INFINITY;
                if (valid && softcap > 0.0f) s = softcap * precise::tanh(s / softcap);
                sc[j] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kTopK; ++j) {
                if (sc[j] > bv || (sc[j] == bv && tok[i * kTopK + j] < tok[i * kTopK + bj])) {
                    bv = sc[j];
                    bj = j;
                }
            }
            float z = 0.0f;
            for (int j = 0; j < kTopK; ++j) z += (sc[j] == -INFINITY) ? 0.0f : exp(sc[j] - bv);
            out_tok[i] = tok[i * kTopK + bj];
            out_prob[i] = z > 0.0f ? (1.0f / z) : 0.0f;
            prev = (out_tok[i] >= 0 && long(out_tok[i]) < vocab_size) ? out_tok[i] : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("df2_select_bf16")]] kernel decltype(df2_select_kernel<false>) df2_select_kernel<false>;
template [[host_name("df2_select_q4")]] kernel decltype(df2_select_kernel<true>) df2_select_kernel<true>;
