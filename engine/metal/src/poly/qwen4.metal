// metal/src/poly/qwen4.metal - Native Metal kernels for Qwen4 (general.architecture == "qwen4exp").
// Mirrors engine/src/poly/qwen4.cu for Apple Silicon (Metal).
#include <metal_stdlib>
using namespace metal;

struct Q4Args {
    device void* p[14];
    long pos;
    long turn0;
    ulong stride;
    ulong kv_rs;
    ulong v_rs;
    int n[12];
    uint snaps;
    float f[4];
    int pad;
};

constant int kIdxRawRing = 32;
constant int kQsaChunk = 64;
constant float kHalfMax = 65504.0f;

inline float q4_sig(float x) { return 1.0f / (1.0f + exp(-x)); }

inline float q8_1_finite(float v) {
    return abs(v) > kHalfMax ? copysign(kHalfMax, v) : v;
}

inline void q8_put(device uchar* row_q, int elem_idx, float xi) {
    const float amax = simd_max(abs(xi));
    float sum = xi;
    for (uint k = 16u; k > 0u; k >>= 1u) sum += simd_shuffle_xor(sum, k);
    const float d = q8_1_finite(amax / 127.0f);
    char q = 0;
    if (amax != 0.0f && d != 0.0f) {
        const float rq = round(xi / d);
        q = char(clamp(rq, -127.0f, 127.0f));
    }
    device uchar* blk = row_q + ulong(elem_idx >> 5) * 36ul;
    reinterpret_cast<device char*>(blk + 4)[elem_idx & 31] = q;
    if ((elem_idx & 31) == 0) {
        reinterpret_cast<device half*>(blk)[0] = half(d);
        reinterpret_cast<device half*>(blk)[1] = half(q8_1_finite(sum));
    }
}

inline float block_sum_128(float v, threadgroup float* part, uint tid) {
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    v = simd_sum(v);
    if (lane == 0u) part[warp] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = part[0] + part[1] + part[2] + part[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline float block_sum_256(float v, threadgroup float* part, uint tid) {
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    v = simd_sum(v);
    if (lane == 0u) part[warp] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline device float* snap_of(device float* snap, ulong stride, uint snaps, int row) {
    if (!snap || row < 0 || row >= 32 || !((snaps >> uint(row)) & 1u)) return nullptr;
    return snap + ulong(popcount(snaps & ((1u << uint(row)) - 1u))) * stride;
}

// ---- 1. Fused Gated Residual Kernels ----

template <bool WRITE_PREV, bool QUANT>
kernel void q4_gr_norm_kernel(constant Q4Args& a [[buffer(0)]],
                              uint b [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[8];
    const int n_embd = a.n[0];
    const int hc = a.n[1];
    const float eps = a.f[0];
    const int t = int(b) / hc;
    const int c = int(b) - t * hc;
    const ulong row_off = (ulong(t) * ulong(hc) + ulong(c)) * ulong(n_embd);
    const ulong w_off = ulong(c) * ulong(n_embd);

    device float* r_row = static_cast<device float*>(a.p[0]) + row_off;
    device const float* wn = static_cast<device const float*>(a.p[3]) + w_off;
    device float* xn_row = static_cast<device float*>(a.p[4]) + row_off;

    float gw = 0.0f;
    device const float* bo = nullptr;
    if (WRITE_PREV) {
        device const float* prev_inject = static_cast<device const float*>(a.p[2]);
        gw = 2.0f * q4_sig(prev_inject[ulong(t) * ulong(hc) + ulong(c)] / float(hc));
        bo = static_cast<device const float*>(a.p[1]) + ulong(t) * ulong(n_embd);
    }

    device uchar* q_base = nullptr;
    if (QUANT) {
        q_base = static_cast<device uchar*>(a.p[5]) +
                 (ulong(t) * ulong(hc) + ulong(c)) * ulong(n_embd >> 5) * 36ul;
    }

    float ss = 0.0f;
    if (n_embd <= 2048) {
        float cached[8];
        int k = 0;
        for (int i = int(tid); i < n_embd; i += 256, ++k) {
            float v = r_row[i];
            if (WRITE_PREV) {
                v = fma(bo[i], gw, v);
                r_row[i] = v;
            }
            cached[k] = v;
            ss = fma(v, v, ss);
        }
        const float total_ss = block_sum_256(ss, part, tid);
        const float inv = rsqrt(total_ss / float(n_embd) + eps);
        k = 0;
        for (int i = int(tid); i < n_embd; i += 256, ++k) {
            const float xi = cached[k] * inv * wn[i];
            xn_row[i] = xi;
            if (QUANT) q8_put(q_base, i, xi);
        }
        return;
    }

    for (int i = int(tid); i < n_embd; i += 256) {
        float v = r_row[i];
        if (WRITE_PREV) {
            v = fma(bo[i], gw, v);
            r_row[i] = v;
        }
        ss = fma(v, v, ss);
    }
    const float total_ss = block_sum_256(ss, part, tid);
    const float inv = rsqrt(total_ss / float(n_embd) + eps);
    for (int i = int(tid); i < n_embd; i += 256) {
        const float xi = r_row[i] * inv * wn[i];
        xn_row[i] = xi;
        if (QUANT) q8_put(q_base, i, xi);
    }
}

template [[host_name("q4_gr_norm_0_0")]] kernel decltype(q4_gr_norm_kernel<false, false>) q4_gr_norm_kernel<false, false>;
template [[host_name("q4_gr_norm_0_1")]] kernel decltype(q4_gr_norm_kernel<false, true>) q4_gr_norm_kernel<false, true>;
template [[host_name("q4_gr_norm_1_0")]] kernel decltype(q4_gr_norm_kernel<true, false>) q4_gr_norm_kernel<true, false>;
template [[host_name("q4_gr_norm_1_1")]] kernel decltype(q4_gr_norm_kernel<true, true>) q4_gr_norm_kernel<true, true>;

kernel void q4_gr_write_kernel(constant Q4Args& a [[buffer(0)]],
                               uint b [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const int n_embd = a.n[0];
    const int hc = a.n[1];
    const int t = int(b) / hc;
    const int c = int(b) - t * hc;
    device const float* inject = static_cast<device const float*>(a.p[2]);
    const float gw = 2.0f * q4_sig(inject[ulong(t) * ulong(hc) + ulong(c)] / float(hc));
    device float* r_row = static_cast<device float*>(a.p[0]) + (ulong(t) * ulong(hc) + ulong(c)) * ulong(n_embd);
    device const float* bo = static_cast<device const float*>(a.p[1]) + ulong(t) * ulong(n_embd);
    for (int i = int(tid); i < n_embd; i += 256) {
        r_row[i] = fma(bo[i], gw, r_row[i]);
    }
}

template <bool SPLIT, bool QUANT>
kernel void q4_gr_silu_kernel(constant Q4Args& a [[buffer(0)]],
                              uint t [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const int hc_lr = a.n[0];
    const int hc = a.n[1];
    const float inv_hc = 1.0f / float(hc);
    device float* dst = static_cast<device float*>(a.p[1]) + ulong(t) * ulong(hc_lr);
    device const float* src = SPLIT
        ? (static_cast<device const float*>(a.p[0]) + ulong(t) * ulong(hc_lr + hc))
        : static_cast<device const float*>(dst);
    device uchar* q_dst = QUANT
        ? (static_cast<device uchar*>(a.p[2]) + ulong(t) * ulong(hc_lr >> 5) * 36ul)
        : nullptr;

    if (SPLIT) {
        if (int(tid) < hc && a.p[3] != nullptr) {
            static_cast<device float*>(a.p[3])[ulong(t) * ulong(hc) + ulong(tid)] = src[hc_lr + int(tid)];
        }
    }
    for (int k0 = 0; k0 < hc_lr; k0 += 256) {
        const int k = k0 + int(tid);
        if (k < hc_lr) {
            const float v = src[k] * inv_hc;
            const float y = v * q4_sig(v);
            dst[k] = y;
            if (QUANT) q8_put(q_dst, k, y);
        }
    }
}

template [[host_name("q4_gr_silu_0_0")]] kernel decltype(q4_gr_silu_kernel<false, false>) q4_gr_silu_kernel<false, false>;
template [[host_name("q4_gr_silu_0_1")]] kernel decltype(q4_gr_silu_kernel<false, true>) q4_gr_silu_kernel<false, true>;
template [[host_name("q4_gr_silu_1_0")]] kernel decltype(q4_gr_silu_kernel<true, false>) q4_gr_silu_kernel<true, false>;
template [[host_name("q4_gr_silu_1_1")]] kernel decltype(q4_gr_silu_kernel<true, true>) q4_gr_silu_kernel<true, true>;

template <bool QUANT, int HC_FIXED>
kernel void q4_gr_gate_mean_kernel(constant Q4Args& a [[buffer(0)]],
                                   uint t [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    const int n_embd = a.n[0];
    const int H = HC_FIXED > 0 ? HC_FIXED : a.n[1];
    const float inv_hc = 1.0f / float(H);
    const ulong base = ulong(t) * ulong(H) * ulong(n_embd);
    device const float* xn = static_cast<device const float*>(a.p[0]);
    device const float* gate = static_cast<device const float*>(a.p[1]);
    device float* out = static_cast<device float*>(a.p[2]) + ulong(t) * ulong(n_embd);
    device uchar* q_out = QUANT
        ? (static_cast<device uchar*>(a.p[3]) + ulong(t) * ulong(n_embd >> 5) * 36ul)
        : nullptr;

    for (int d = int(tid); d < n_embd; d += 256) {
        float acc = 0.0f;
        for (int c = 0; c < H; ++c) {
            const ulong idx = base + ulong(c) * ulong(n_embd) + ulong(d);
            acc = fma(xn[idx], q4_sig(gate[idx]), acc);
        }
        const float y = acc * inv_hc;
        out[d] = y;
        if (QUANT) q8_put(q_out, d, y);
    }
}

template [[host_name("q4_gr_gate_mean_0_4")]] kernel decltype(q4_gr_gate_mean_kernel<false, 4>) q4_gr_gate_mean_kernel<false, 4>;
template [[host_name("q4_gr_gate_mean_1_4")]] kernel decltype(q4_gr_gate_mean_kernel<true, 4>) q4_gr_gate_mean_kernel<true, 4>;
template [[host_name("q4_gr_gate_mean_0_0")]] kernel decltype(q4_gr_gate_mean_kernel<false, 0>) q4_gr_gate_mean_kernel<false, 0>;
template [[host_name("q4_gr_gate_mean_1_0")]] kernel decltype(q4_gr_gate_mean_kernel<true, 0>) q4_gr_gate_mean_kernel<true, 0>;

// ---- 2. PLE N-gram Engram Kernels ----

kernel void q4_ple_gate_norm_kernel(constant Q4Args& a [[buffer(0)]],
                                    uint b [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[8];
    const int n_embd = a.n[0];
    const int hc = a.n[1];
    const float eps = a.f[0];
    const int t = int(b) / hc;
    const int c = int(b) - t * hc;
    const ulong row_off = (ulong(t) * ulong(hc) + ulong(c)) * ulong(n_embd);
    const ulong w_off = ulong(c) * ulong(n_embd);

    device const float* kr = static_cast<device const float*>(a.p[0]) + row_off;
    device const float* vr = static_cast<device const float*>(a.p[1]) + ulong(t) * ulong(n_embd);
    device const float* hr = static_cast<device const float*>(a.p[2]) + row_off;
    device const float* w_nk = static_cast<device const float*>(a.p[3]) + w_off;
    device const float* w_nq = static_cast<device const float*>(a.p[4]) + w_off;
    device const float* w_nc = static_cast<device const float*>(a.p[5]) + w_off;
    device float* gated = static_cast<device float*>(a.p[6]) + row_off;
    device float* conv_in = static_cast<device float*>(a.p[7]) + row_off;

    float ssk = 0.0f, ssq = 0.0f;
    for (int d = int(tid); d < n_embd; d += 256) {
        const float kv = kr[d], hv = hr[d];
        ssk = fma(kv, kv, ssk);
        ssq = fma(hv, hv, ssq);
    }
    const float inv_k = rsqrt(block_sum_256(ssk, part, tid) / float(n_embd) + eps);
    const float inv_q = rsqrt(block_sum_256(ssq, part, tid) / float(n_embd) + eps);

    float dot = 0.0f;
    for (int d = int(tid); d < n_embd; d += 256) {
        const float kn = kr[d] * inv_k * w_nk[d];
        const float qn = hr[d] * inv_q * w_nq[d];
        dot = fma(kn, qn, dot);
    }
    const float s = block_sum_256(dot, part, tid) / sqrt(float(n_embd));
    const float mag = sqrt(max(abs(s), 1e-6f));
    const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float g = q4_sig(sgn * mag);

    float ssg = 0.0f;
    for (int d = int(tid); d < n_embd; d += 256) {
        const float gv = vr[d] * g;
        gated[d] = gv;
        ssg = fma(gv, gv, ssg);
    }
    const float inv_g = rsqrt(block_sum_256(ssg, part, tid) / float(n_embd) + eps);
    for (int d = int(tid); d < n_embd; d += 256) {
        conv_in[d] = gated[d] * inv_g * w_nc[d];
    }
}

kernel void q4_ple_conv_res_kernel(constant Q4Args& a [[buffer(0)]],
                                   uint c [[thread_position_in_grid]]) {
    const int channels = a.n[0];
    const int conv_k = a.n[1];
    const int dil = a.n[2];
    const int rows = a.n[3];
    if (int(c) >= channels) return;
    const int hlen = (conv_k - 1) * dil;
    float h[16];
    device const float* conv_in = static_cast<device const float*>(a.p[0]);
    device const float* gated = static_cast<device const float*>(a.p[1]);
    device const float* w_conv = static_cast<device const float*>(a.p[2]);
    device float* hist = static_cast<device float*>(a.p[3]);
    device float* hidden = static_cast<device float*>(a.p[4]);
    device float* snap = static_cast<device float*>(a.p[5]);

    device float* hc_ptr = hist + ulong(c) * ulong(hlen);
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
    device const float* wc = w_conv + ulong(c) * ulong(conv_k);

    for (int t = 0; t < rows; ++t) {
        const ulong idx = ulong(t) * ulong(channels) + ulong(c);
        const float x_cur = conv_in[idx];
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) {
            sum = fma(h[k * dil], wc[k], sum);
        }
        sum = fma(x_cur, wc[conv_k - 1], sum);
        const float act = sum * q4_sig(sum);
        hidden[idx] += gated[idx] + act;

        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
        if (device float* sp = snap_of(snap, a.stride, a.snaps, t)) {
            device float* dst = sp + ulong(c) * ulong(hlen);
            for (int r = 0; r < hlen; ++r) dst[r] = h[r];
        }
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

kernel void q4_ple_conv_res_batch_kernel(constant Q4Args& a [[buffer(0)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    const int channels = a.n[0];
    const int conv_k = a.n[1];
    const int dil = a.n[2];
    const int c = int(group.x * 256u + tid);
    if (c >= channels) return;
    const int t = int(group.y);
    const int hlen = (conv_k - 1) * dil;
    device const float* conv_in = static_cast<device const float*>(a.p[0]);
    device const float* gated = static_cast<device const float*>(a.p[1]);
    device const float* wc = static_cast<device const float*>(a.p[2]) + ulong(c) * ulong(conv_k);
    device const float* hc_ptr = static_cast<device const float*>(a.p[3]) + ulong(c) * ulong(hlen);
    device float* hidden = static_cast<device float*>(a.p[4]);

    float sum = 0.0f;
    for (int k = 0; k < conv_k; ++k) {
        const int p = t - (conv_k - 1 - k) * dil;
        const float x = (p >= 0) ? conv_in[ulong(p) * ulong(channels) + ulong(c)] : hc_ptr[hlen + p];
        sum = fma(x, wc[k], sum);
    }
    const ulong idx = ulong(t) * ulong(channels) + ulong(c);
    hidden[idx] += gated[idx] + sum * q4_sig(sum);
}

kernel void q4_ple_hist_update_kernel(constant Q4Args& a [[buffer(0)]],
                                      uint c [[thread_position_in_grid]]) {
    const int channels = a.n[0];
    const int hlen = a.n[1];
    const int rows = a.n[3];
    if (int(c) >= channels) return;
    device const float* conv_in = static_cast<device const float*>(a.p[0]);
    device float* hc_ptr = static_cast<device float*>(a.p[3]) + ulong(c) * ulong(hlen);
    float h[16];
    for (int r = 0; r < hlen; ++r) {
        const int p = rows - hlen + r;
        h[r] = (p >= 0) ? conv_in[ulong(p) * ulong(channels) + ulong(c)] : hc_ptr[rows + r];
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

// ---- 3. QSA Indexer & Sparse GQA Attention Kernels ----

inline void pool_and_rope_block(
        device const float* raw_cur, device const float* raw_ring,
        device const float* w_k_norm, device float* dst_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long p_end, long p0, long turn_first, device const int* block_axis3,
        float eps, uint d, threadgroup float* s_vec, threadgroup float* s_part) {
    float sum = 0.0f;
    for (int k = 0; k < idx_block; ++k) {
        const long pk = p_end - long(idx_block - 1 - k);
        device const float* src = (pk >= p0)
            ? (raw_cur + ulong(pk - p0) * ulong(idx_dim))
            : (raw_ring + ulong(pk & (kIdxRawRing - 1)) * ulong(idx_dim));
        sum += src[d];
    }
    const float m = sum * (1.0f / float(idx_block));
    const float ss = simd_sum(m * m);
    const uint lane = d & 31u;
    const uint warp = d >> 5u;
    if (lane == 0u) s_part[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_warps = uint(idx_dim) >> 5u;
    float total_ss = 0.0f;
    for (uint w = 0u; w < n_warps; ++w) total_ss += s_part[w];
    const float inv = rsqrt(total_ss / float(idx_dim) + eps);
    s_vec[d] = m * inv * w_k_norm[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_rot = uint(n_rot) >> 1u;
    if (d < half_rot) {
        const float rp = block_axis3 ? float(block_axis3[(int(d) % sections) % 3]) : float(turn_first);
        const float theta = rp * pow(theta_scale, float(d));
        const float c = precise::cos(theta);
        const float s = precise::sin(theta);
        const float x0 = s_vec[d];
        const float x1 = s_vec[d + half_rot];
        dst_pool[d] = x0 * c - x1 * s;
        dst_pool[d + half_rot] = x0 * s + x1 * c;
    } else if (int(d) >= n_rot) {
        dst_pool[d] = s_vec[d];
    }
}

kernel void q4_idx_store_pool_small_kernel(constant Q4Args& a [[buffer(0)]],
                                           uint t [[threadgroup_position_in_grid]],
                                           uint d [[thread_index_in_threadgroup]]) {
    threadgroup float s_vec[256];
    threadgroup float s_part[8];
    const int idx_dim = a.n[0];
    const int idx_block = a.n[1];
    const int n_rot = a.n[2];
    const int sections = a.n[3];
    const float theta_scale = a.f[0];
    const float eps = a.f[1];

    device const float* idx_kraw = static_cast<device const float*>(a.p[0]);
    device const float* w_k_norm = static_cast<device const float*>(a.p[1]);
    device float* idx_raw_ring = static_cast<device float*>(a.p[2]);
    device float* idx_pool = static_cast<device float*>(a.p[3]);
    device const long* at = static_cast<device const long*>(a.p[4]);
    device const int* block_axes = static_cast<device const int*>(a.p[5]);

    const long p0 = at ? at[0] : a.pos;
    const long t0 = at ? at[1] : a.turn0;
    const long p = p0 + long(t);

    if (p % long(idx_block) == long(idx_block - 1)) {
        const long b = p / long(idx_block);
        const long turn_first = t0 + long(t) - long(idx_block - 1);
        device const int* ax = block_axes ? (block_axes + ulong(t) * 3ul) : nullptr;
        pool_and_rope_block(idx_kraw, idx_raw_ring, w_k_norm, idx_pool + ulong(b) * ulong(idx_dim),
                            idx_dim, idx_block, n_rot, theta_scale, sections,
                            p, p0, turn_first, ax, eps, d, s_vec, s_part);
    }
    idx_raw_ring[ulong(p & (kIdxRawRing - 1)) * ulong(idx_dim) + d] = idx_kraw[ulong(t) * ulong(idx_dim) + d];
}

kernel void q4_idx_pool_only_kernel(constant Q4Args& a [[buffer(0)]],
                                    uint t [[threadgroup_position_in_grid]],
                                    uint d [[thread_index_in_threadgroup]]) {
    threadgroup float s_vec[256];
    threadgroup float s_part[8];
    const int idx_dim = a.n[0];
    const int idx_block = a.n[1];
    const int n_rot = a.n[2];
    const int sections = a.n[3];
    const float theta_scale = a.f[0];
    const float eps = a.f[1];

    const long p = a.pos + long(t);
    if (p % long(idx_block) != long(idx_block - 1)) return;
    const long b = p / long(idx_block);
    const long turn_first = a.turn0 + long(t) - long(idx_block - 1);
    device const float* idx_kraw = static_cast<device const float*>(a.p[0]);
    device const float* w_k_norm = static_cast<device const float*>(a.p[1]);
    device const float* idx_raw_ring = static_cast<device const float*>(a.p[2]);
    device float* idx_pool = static_cast<device float*>(a.p[3]);
    device const int* block_axes = static_cast<device const int*>(a.p[5]);
    device const int* ax = block_axes ? (block_axes + ulong(t) * 3ul) : nullptr;

    pool_and_rope_block(idx_kraw, idx_raw_ring, w_k_norm, idx_pool + ulong(b) * ulong(idx_dim),
                        idx_dim, idx_block, n_rot, theta_scale, sections,
                        p, a.pos, turn_first, ax, eps, d, s_vec, s_part);
}

kernel void q4_idx_save_tail_kernel(constant Q4Args& a [[buffer(0)]],
                                    uint d [[thread_index_in_threadgroup]]) {
    const int idx_dim = a.n[0];
    const int idx_block = a.n[1];
    const int rows = a.n[4];
    device const float* idx_kraw = static_cast<device const float*>(a.p[0]);
    device float* idx_raw_ring = static_cast<device float*>(a.p[2]);
    const int keep = rows < (idx_block - 1) ? rows : (idx_block - 1);
    const int first = rows - keep;
    for (int t = first; t < rows; ++t) {
        const long p = a.pos + long(t);
        idx_raw_ring[ulong(p & (kIdxRawRing - 1)) * ulong(idx_dim) + d] = idx_kraw[ulong(t) * ulong(idx_dim) + d];
    }
}

kernel void q4_qsa_score_kernel(constant Q4Args& a [[buffer(0)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    const int score_stride = a.n[0];
    const int max_blocks = a.n[1];
    const int idx_heads = a.n[2];
    const int idx_dim = a.n[3];
    const int idx_block = a.n[4];

    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const int b = int(group.x * 8u + warp);
    const int t = int(group.y);
    if (b >= max_blocks) return;

    device const long* at = static_cast<device const long*>(a.p[3]);
    device float* score = static_cast<device float*>(a.p[2]);
    const long p = (at ? at[0] : a.pos) + long(t);
    const long nv = (p + 1l) / long(idx_block);
    if (long(b) >= nv) {
        if (lane == 0u) score[ulong(t) * ulong(score_stride) + ulong(b)] = -INFINITY;
        return;
    }

    device const float* kb = static_cast<device const float*>(a.p[1]) + ulong(b) * ulong(idx_dim);
    device const float* qt = static_cast<device const float*>(a.p[0]) + ulong(t) * ulong(idx_heads * idx_dim);
    const float inv_sqrt_d = rsqrt(float(idx_dim));

    float total = 0.0f;
    if (idx_dim == 128) {
        const float4 k4 = *reinterpret_cast<device const float4*>(kb + lane * 4u);
        for (int h = 0; h < idx_heads; ++h) {
            const float4 q4 = *reinterpret_cast<device const float4*>(qt + ulong(h) * 128ul + lane * 4u);
            float d = dot(k4, q4);
            d = simd_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    } else {
        for (int h = 0; h < idx_heads; ++h) {
            device const float* qh = qt + ulong(h) * ulong(idx_dim);
            float d = 0.0f;
            for (int i = int(lane); i < idx_dim; i += 32) d = fma(kb[i], qh[i], d);
            d = simd_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    }
    if (lane == 0u) score[ulong(t) * ulong(score_stride) + ulong(b)] = total * inv_sqrt_d;
}

inline uint order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint b = as_type<uint>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

kernel void q4_qsa_topk_kernel(constant Q4Args& a [[buffer(0)]],
                               uint qi [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_int hist[256];
    threadgroup int s_a[256];
    threadgroup int s_b[256];
    threadgroup int s_digit;
    threadgroup int s_above;

    const int score_stride = a.n[0];
    const int sel_cap = a.n[1];
    const int top_blocks = a.n[2];
    const int idx_block = a.n[3];

    device const float* score = static_cast<device const float*>(a.p[0]);
    device int* sel_ids = static_cast<device int*>(a.p[1]);
    device int* sel_count = static_cast<device int*>(a.p[2]);
    device const long* at = static_cast<device const long*>(a.p[3]);

    const long p = (at ? at[0] : a.pos) + long(qi);
    const int n_kv = int(p + 1l);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    device int* out = sel_ids + ulong(qi) * ulong(sel_cap);

    if (nv <= top_blocks) {
        if (tid == 0u) sel_count[qi] = n_kv;
        for (int j = int(tid); j < n_kv; j += 256) out[j] = j;
        return;
    }

    device const float* sc = score + ulong(qi) * ulong(score_stride);
    const int per = (nv + 255) / 256;
    const int b0 = int(tid) * per;
    const int b1 = (b0 + per < nv) ? (b0 + per) : nv;

    uint prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi_mask = (shift == 24) ? 0u : (0xffffffffu << uint(shift + 8));
        for (int b = b0; b < b1; ++b) {
            const uint k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) {
                atomic_fetch_add_explicit(&hist[(k >> uint(shift)) & 255u], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int cum = above;
            int d = 255;
            for (; d > 0; --d) {
                const int h = atomic_load_explicit(&hist[d], memory_order_relaxed);
                if (cum + h >= top_blocks) break;
                cum += h;
            }
            s_digit = d;
            s_above = cum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= uint(s_digit) << uint(shift);
        above = s_above;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thr = prefix;
    const int eq_budget = top_blocks - above;
    int gt = 0, eq = 0;
    for (int b = b0; b < b1; ++b) {
        const uint k = order_key(sc[b]);
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
    }
    s_a[tid] = gt;
    s_b[tid] = eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int ag = 0, ae = 0;
        for (int i = 0; i < 256; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag;
            s_b[i] = ae;
            ag += g;
            ae += e;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int my_eq = eq_budget - s_b[tid];
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel_blocks = gt + my_eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_a[tid] = sel_blocks;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int acc = 0;
        for (int i = 0; i < 256; ++i) {
            const int c = s_a[i];
            s_a[i] = acc;
            acc += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int wpos = s_a[tid] * idx_block;
    int eq_left = my_eq;
    for (int b = b0; b < b1; ++b) {
        const uint k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        } else if (k == thr && eq_left > 0) {
            --eq_left;
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        }
    }
    if (int(tid) < n_tail) {
        out[top_blocks * idx_block + int(tid)] = nv * idx_block + int(tid);
    }
    if (tid == 0u) sel_count[qi] = top_blocks * idx_block + n_tail;
}

template <bool IS_Q8>
inline void load_k8(constant Q4Args& a, ulong row, int kvh, int n_kv, int dim, int d0, thread float* out8) {
    if (IS_Q8) {
        const ulong cs = a.kv_rs;
        const ulong ss = cs >> 5;
        device const char* cp = static_cast<device const char*>(a.p[3]) + row * cs + ulong(kvh * dim + d0);
        const float sc = float(static_cast<device const half*>(a.p[4])[row * ss + ulong(kvh * (dim >> 5) + (d0 >> 5))]);
        const char4 c0 = *reinterpret_cast<device const char4*>(cp);
        const char4 c1 = *reinterpret_cast<device const char4*>(cp + 4);
        out8[0] = float(c0.x) * sc; out8[1] = float(c0.y) * sc; out8[2] = float(c0.z) * sc; out8[3] = float(c0.w) * sc;
        out8[4] = float(c1.x) * sc; out8[5] = float(c1.y) * sc; out8[6] = float(c1.z) * sc; out8[7] = float(c1.w) * sc;
    } else {
        device const half* kp = static_cast<device const half*>(a.p[1]) + row * ulong(n_kv * dim) + ulong(kvh * dim + d0);
        const half4 h0 = *reinterpret_cast<device const half4*>(kp);
        const half4 h1 = *reinterpret_cast<device const half4*>(kp + 4);
        out8[0] = float(h0.x); out8[1] = float(h0.y); out8[2] = float(h0.z); out8[3] = float(h0.w);
        out8[4] = float(h1.x); out8[5] = float(h1.y); out8[6] = float(h1.z); out8[7] = float(h1.w);
    }
}

template <bool IS_Q8>
inline float load_v1(constant Q4Args& a, ulong row, int kvh, int n_kv, int dim, int d) {
    if (IS_Q8) {
        const ulong cs = a.v_rs;
        const ulong ss = cs >> 5;
        const char code = static_cast<device const char*>(a.p[5])[row * cs + ulong(kvh * dim + d)];
        const float sc = float(static_cast<device const half*>(a.p[6])[row * ss + ulong(kvh * (dim >> 5) + (d >> 5))]);
        return float(code) * sc;
    } else {
        return float(static_cast<device const half*>(a.p[2])[row * ulong(n_kv * dim) + ulong(kvh * dim + d)]);
    }
}

template <bool IS_Q8, int G_MAX>
kernel void q4_qsa_attend_split_kernel(constant Q4Args& a [[buffer(0)]],
                                       uint3 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sq[G_MAX][256];
    threadgroup float sp[G_MAX][kQsaChunk];
    threadgroup float spt[kQsaChunk][G_MAX];
    threadgroup int scell[kQsaChunk];

    const int sel_cap = a.n[0];
    const int n_chunks = a.n[1];
    const int dim = a.n[2];
    const int n_head = a.n[3];
    const int n_kv = a.n[4];
    const int ring = a.n[5];
    const float scale = a.f[0];

    const int chunk = int(group.x);
    const int kvh = int(group.y);
    const int qi = int(group.z);
    const int G = n_head / n_kv;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    device const int* sel_ids = static_cast<device const int*>(a.p[7]);
    device const int* sel_count = static_cast<device const int*>(a.p[8]);
    device float* part_acc = static_cast<device float*>(a.p[9]);
    device float* part_m = static_cast<device float*>(a.p[10]);
    device float* part_l = static_cast<device float*>(a.p[11]);

    const int n_ids = sel_count[qi];
    const int c0 = chunk * kQsaChunk;
    const int n_here = min(kQsaChunk, n_ids - c0);

    const ulong ml_base = (ulong(qi) * ulong(n_head) + ulong(kvh * G)) * ulong(n_chunks) + ulong(chunk);
    if (n_here <= 0) {
        if (int(tid) < G) {
            part_m[ml_base + ulong(tid) * ulong(n_chunks)] = -FLT_MAX;
            part_l[ml_base + ulong(tid) * ulong(n_chunks)] = 0.0f;
        }
        return;
    }

    device const float* q_base = static_cast<device const float*>(a.p[0]) +
                                 (ulong(qi) * ulong(n_head) + ulong(kvh * G)) * ulong(dim);
    for (int i = int(tid); i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (int(tid) < kQsaChunk) {
        int cell = (int(tid) < n_here) ? sel_ids[ulong(qi) * ulong(sel_cap) + ulong(c0 + int(tid))] : -1;
        if (cell >= 0 && ring > 0) cell %= ring;
        scell[tid] = cell;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int c = int(warp); c < n_here; c += 8) {
        const ulong row = ulong(scell[c]);
        float dot_acc[G_MAX];
#pragma clang loop unroll(full)
        for (int h = 0; h < G_MAX; ++h) dot_acc[h] = 0.0f;
        for (int d0 = int(lane) * 8; d0 < dim; d0 += 256) {
            float k8[8];
            load_k8<IS_Q8>(a, row, kvh, n_kv, dim, d0, k8);
            for (int h = 0; h < G; ++h) {
                dot_acc[h] += k8[0] * sq[h][d0 + 0] + k8[1] * sq[h][d0 + 1] +
                              k8[2] * sq[h][d0 + 2] + k8[3] * sq[h][d0 + 3] +
                              k8[4] * sq[h][d0 + 4] + k8[5] * sq[h][d0 + 5] +
                              k8[6] * sq[h][d0 + 6] + k8[7] * sq[h][d0 + 7];
            }
        }
        for (int h = 0; h < G; ++h) {
            const float s = simd_sum(dot_acc[h]);
            if (lane == 0u) sp[h][c] = s * scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int h = int(warp); h < G; h += 8) {
        const float s0 = (int(lane) < n_here) ? sp[h][lane] : -FLT_MAX;
        const float s1 = (int(lane) + 32 < n_here) ? sp[h][lane + 32u] : -FLT_MAX;
        const float m = simd_max(max(s0, s1));
        const float w0 = (int(lane) < n_here) ? exp(s0 - m) : 0.0f;
        const float w1 = (int(lane) + 32 < n_here) ? exp(s1 - m) : 0.0f;
        const float l = simd_sum(w0 + w1);
        if (int(lane) < n_here) spt[lane][h] = w0;
        if (int(lane) + 32 < n_here) spt[lane + 32u][h] = w1;
        if (lane == 0u) {
            part_m[ml_base + ulong(h) * ulong(n_chunks)] = m;
            part_l[ml_base + ulong(h) * ulong(n_chunks)] = l;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(tid) < dim) {
        float acc[G_MAX];
#pragma clang loop unroll(full)
        for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;
        for (int c = 0; c < n_here; ++c) {
            const float v = load_v1<IS_Q8>(a, ulong(scell[c]), kvh, n_kv, dim, int(tid));
            for (int h = 0; h < G; ++h) acc[h] = fma(spt[c][h], v, acc[h]);
        }
        for (int h = 0; h < G; ++h) {
            const ulong slot = (ulong(qi) * ulong(n_head) + ulong(kvh * G + h)) * ulong(n_chunks) + ulong(chunk);
            part_acc[slot * ulong(dim) + tid] = acc[h];
        }
    }
}

template [[host_name("q4_qsa_attend_split_f16_8")]] kernel decltype(q4_qsa_attend_split_kernel<false, 8>) q4_qsa_attend_split_kernel<false, 8>;
template [[host_name("q4_qsa_attend_split_f16_16")]] kernel decltype(q4_qsa_attend_split_kernel<false, 16>) q4_qsa_attend_split_kernel<false, 16>;
template [[host_name("q4_qsa_attend_split_q8_8")]] kernel decltype(q4_qsa_attend_split_kernel<true, 8>) q4_qsa_attend_split_kernel<true, 8>;
template [[host_name("q4_qsa_attend_split_q8_16")]] kernel decltype(q4_qsa_attend_split_kernel<true, 16>) q4_qsa_attend_split_kernel<true, 16>;

kernel void q4_qsa_merge_kernel(constant Q4Args& a [[buffer(0)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint d [[thread_index_in_threadgroup]]) {
    const int n_chunks = a.n[1];
    const int dim = a.n[2];
    const int n_head = a.n[3];
    if (int(d) >= dim) return;
    const int h = int(group.x);
    const int qi = int(group.y);
    const ulong base = (ulong(qi) * ulong(n_head) + ulong(h)) * ulong(n_chunks);

    device const float* part_acc = static_cast<device const float*>(a.p[9]);
    device const float* part_m = static_cast<device const float*>(a.p[10]);
    device const float* part_l = static_cast<device const float*>(a.p[11]);
    device float* out = static_cast<device float*>(a.p[12]);

    float m_max = -FLT_MAX;
    for (int k = 0; k < n_chunks; ++k) {
        const float mk = part_m[base + ulong(k)];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < n_chunks; ++k) {
        const float lk = part_l[base + ulong(k)];
        if (lk > 0.0f) {
            const float alpha = exp(part_m[base + ulong(k)] - m_max);
            l_sum = fma(lk, alpha, l_sum);
            acc = fma(part_acc[(base + ulong(k)) * ulong(dim) + d], alpha, acc);
        }
    }
    out[(ulong(qi) * ulong(n_head) + ulong(h)) * ulong(dim) + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

template <bool IS_Q8, int G_MAX>
kernel void q4_qsa_attend_batch_kernel(constant Q4Args& a [[buffer(0)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sq[G_MAX][256];
    threadgroup float sp[G_MAX][kQsaChunk];
    threadgroup int scell[kQsaChunk];
    threadgroup float s_m[G_MAX];
    threadgroup float s_l[G_MAX];
    threadgroup float s_alpha[G_MAX];

    const int sel_cap = a.n[0];
    const int dim = a.n[2];
    const int n_head = a.n[3];
    const int n_kv = a.n[4];
    const int ring = a.n[5];
    const float scale = a.f[0];

    const int kvh = int(group.x);
    const int qi = int(group.y);
    const int G = n_head / n_kv;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    device const int* sel_ids = static_cast<device const int*>(a.p[7]);
    device const int* sel_count = static_cast<device const int*>(a.p[8]);
    device float* out = static_cast<device float*>(a.p[9]);
    const int n_ids = sel_count[qi];

    device const float* q_base = static_cast<device const float*>(a.p[0]) +
                                 (ulong(qi) * ulong(n_head) + ulong(kvh * G)) * ulong(dim);
    for (int i = int(tid); i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (int(tid) < G) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[G_MAX];
#pragma clang loop unroll(full)
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    for (int c0 = 0; c0 < n_ids; c0 += kQsaChunk) {
        const int n_here = min(kQsaChunk, n_ids - c0);
        if (int(tid) < kQsaChunk) {
            int cell = (int(tid) < n_here) ? sel_ids[ulong(qi) * ulong(sel_cap) + ulong(c0 + int(tid))] : -1;
            if (cell >= 0 && ring > 0) cell %= ring;
            scell[tid] = cell;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int c = int(warp); c < n_here; c += 8) {
            const ulong row = ulong(scell[c]);
            float dot_acc[G_MAX];
#pragma clang loop unroll(full)
            for (int h = 0; h < G_MAX; ++h) dot_acc[h] = 0.0f;
            for (int d0 = int(lane) * 8; d0 < dim; d0 += 256) {
                float k8[8];
                load_k8<IS_Q8>(a, row, kvh, n_kv, dim, d0, k8);
                for (int h = 0; h < G; ++h) {
                    dot_acc[h] += k8[0] * sq[h][d0 + 0] + k8[1] * sq[h][d0 + 1] +
                                  k8[2] * sq[h][d0 + 2] + k8[3] * sq[h][d0 + 3] +
                                  k8[4] * sq[h][d0 + 4] + k8[5] * sq[h][d0 + 5] +
                                  k8[6] * sq[h][d0 + 6] + k8[7] * sq[h][d0 + 7];
                }
            }
            for (int h = 0; h < G; ++h) {
                const float s = simd_sum(dot_acc[h]);
                if (lane == 0u) sp[h][c] = s * scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int h = int(warp); h < G; h += 8) {
            const float s0 = (int(lane) < n_here) ? sp[h][lane] : -FLT_MAX;
            const float s1 = (int(lane) + 32 < n_here) ? sp[h][lane + 32u] : -FLT_MAX;
            const float m_chunk = simd_max(max(s0, s1));
            const float m_old = s_m[h];
            const float m_new = max(m_old, m_chunk);
            const float alpha = (m_old > -FLT_MAX * 0.5f) ? exp(m_old - m_new) : 0.0f;
            const float w0 = (int(lane) < n_here) ? exp(s0 - m_new) : 0.0f;
            const float w1 = (int(lane) + 32 < n_here) ? exp(s1 - m_new) : 0.0f;
            const float l_chunk = simd_sum(w0 + w1);
            if (int(lane) < n_here) sp[h][lane] = w0;
            if (int(lane) + 32 < n_here) sp[h][lane + 32u] = w1;
            if (lane == 0u) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fma(s_l[h], alpha, l_chunk);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (int(tid) < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            for (int c = 0; c < n_here; ++c) {
                const float v = load_v1<IS_Q8>(a, ulong(scell[c]), kvh, n_kv, dim, int(tid));
                for (int h = 0; h < G; ++h) acc[h] = fma(sp[h][c], v, acc[h]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (int(tid) < dim) {
        device float* o_base = out + (ulong(qi) * ulong(n_head) + ulong(kvh * G)) * ulong(dim);
        for (int h = 0; h < G; ++h) {
            const float l = s_l[h];
            o_base[ulong(h) * ulong(dim) + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
        }
    }
}

template [[host_name("q4_qsa_attend_batch_f16_8")]] kernel decltype(q4_qsa_attend_batch_kernel<false, 8>) q4_qsa_attend_batch_kernel<false, 8>;
template [[host_name("q4_qsa_attend_batch_f16_16")]] kernel decltype(q4_qsa_attend_batch_kernel<false, 16>) q4_qsa_attend_batch_kernel<false, 16>;
template [[host_name("q4_qsa_attend_batch_q8_8")]] kernel decltype(q4_qsa_attend_batch_kernel<true, 8>) q4_qsa_attend_batch_kernel<true, 8>;
template [[host_name("q4_qsa_attend_batch_q8_16")]] kernel decltype(q4_qsa_attend_batch_kernel<true, 16>) q4_qsa_attend_batch_kernel<true, 16>;

struct Row256Q8 {
    uint2 raw;
    half sc;
};

inline Row256Q8 prefetch_row256_q8(device const char* q8_codes,
                                   device const half* q8_scales,
                                   ulong cs, ulong ss,
                                   int cell, int kvh, uint lane) {
    if (cell < 0) return {uint2(0u), half(0.0h)};
    const ulong row = ulong(cell);
    const ulong col_off = ulong(kvh * 256) + ulong(lane * 8u);
    return {
        *reinterpret_cast<device const uint2*>(q8_codes + row * cs + col_off),
        q8_scales[row * ss + ulong(kvh * 8) + ulong(lane >> 2u)]
    };
}

inline uint4 prefetch_row256_f16(device const half* f16_ptr,
                                 ulong f16_rs,
                                 int cell, int kvh, uint lane) {
    if (cell < 0) return uint4(0u);
    const ulong col_off = ulong(kvh * 256) + ulong(lane * 8u);
    return *reinterpret_cast<device const uint4*>(f16_ptr + ulong(cell) * f16_rs + col_off);
}

inline void store_row256_q8(Row256Q8 b, threadgroup half* dst_row, uint lane) {
    *reinterpret_cast<threadgroup half4*>(dst_row + lane * 8u) = half4(as_type<char4>(b.raw.x)) * b.sc;
    *reinterpret_cast<threadgroup half4*>(dst_row + lane * 8u + 4u) = half4(as_type<char4>(b.raw.y)) * b.sc;
}

inline void store_row256_f16(uint4 raw, threadgroup half* dst_row, uint lane) {
    *reinterpret_cast<threadgroup uint4*>(dst_row + lane * 8u) = raw;
}

// High-throughput simdgroup_matrix batch QSA attention for dim == 256, G <= 8.
// 128 threads = 4 warps; grid = (n_kv, rows, 1).
// Loads full 256-dim K/V rows coalesced across all 32 lanes (256 B Q8 / 512 B FP16 per row,
// zero scatter, zero divergence) into a shared 16-row tile skv[16][264], software-pipelining
// the next 16 rows' device loads in registers while 16 back-to-back 8x8x8 MMAs execute on
// the current tile (2x2 key/dim split for Q*K^T, 64 dims/warp for P*V).
// Total TG memory = 16,224 B (<= 16 KB -> 2 concurrent TGs/core, padded strides avoid bank conflicts).
template <bool IS_Q8>
kernel void q4_qsa_attend_batch_mma_kernel(constant Q4Args& a [[buffer(0)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr int kQStride = 264;   // 256 + 8 half -> 4 banks mod 32
    constexpr int kKvStride = 264;  // 256 + 8 half -> 4 banks mod 32 (16-byte aligned rows)
    constexpr int kPfStride = 64;   // 64 float
    constexpr int kPhStride = 72;   // 64 + 8 half -> 4 banks mod 32

    threadgroup half sq_h[8][kQStride];                  // 4,224 B
    threadgroup uint4 skv_raw[(16 * kKvStride) / 8];     // 8,448 B -> skv[16][264] + o_tmp
    threadgroup float sp_f[8][kPfStride];                // 2,048 B
    threadgroup uint4 sp_h_raw[(8 * kPhStride) / 8];     // 1,152 B -> sp_h[8][72] + sp_tmp[2][64]
    threadgroup int scell[kQsaChunk];                    //   256 B
    threadgroup float s_m[8];                            //    32 B
    threadgroup float s_l[8];                            //    32 B
    threadgroup float s_alpha[8];                        //    32 B

    threadgroup half* skv = reinterpret_cast<threadgroup half*>(skv_raw);
    threadgroup half* sp_h = reinterpret_cast<threadgroup half*>(sp_h_raw);
    threadgroup float* sp_tmp = reinterpret_cast<threadgroup float*>(sp_h_raw);

    const int sel_cap = a.n[0];
    const int n_head = a.n[3];
    const int n_kv = a.n[4];
    const int ring = a.n[5];
    const float scale = a.f[0];

    const int kvh = int(group.x);
    const int qi = int(group.y);
    const int G = n_head / n_kv;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    device const int* sel_ids = static_cast<device const int*>(a.p[7]);
    device const int* sel_count = static_cast<device const int*>(a.p[8]);
    device float* out = static_cast<device float*>(a.p[9]);
    const int n_ids = sel_count[qi];

    device float* o_base = out + (ulong(qi) * ulong(n_head) + ulong(kvh * G)) * 256ul;
    if (n_ids <= 0) {
        for (int h = 0; h < G; ++h) {
            o_base[ulong(h) * 256ul + ulong(tid)] = 0.0f;
            o_base[ulong(h) * 256ul + ulong(tid) + 128ul] = 0.0f;
        }
        return;
    }

    device const float* q_base = static_cast<device const float*>(a.p[0]) +
                                 (ulong(qi) * ulong(n_head) + ulong(kvh * G)) * 256ul;
    for (int h = 0; h < 8; ++h) {
        if (h < G) {
            sq_h[h][tid] = half(q_base[ulong(h) * 256ul + ulong(tid)]);
            sq_h[h][tid + 128u] = half(q_base[ulong(h) * 256ul + ulong(tid) + 128ul]);
        } else {
            sq_h[h][tid] = half(0.0h);
            sq_h[h][tid + 128u] = half(0.0h);
        }
    }
    if (tid < 8u) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half* k_f16 = static_cast<device const half*>(a.p[1]);
    device const half* v_f16 = static_cast<device const half*>(a.p[2]);
    device const char* k_codes = static_cast<device const char*>(a.p[3]);
    device const half* k_scales = static_cast<device const half*>(a.p[4]);
    device const char* v_codes = static_cast<device const char*>(a.p[5]);
    device const half* v_scales = static_cast<device const half*>(a.p[6]);
    const ulong k_cs = a.kv_rs;
    const ulong k_ss = k_cs >> 5;
    const ulong v_cs = a.v_rs;
    const ulong v_ss = v_cs >> 5;
    const ulong kv_f16_rs = ulong(n_kv) * 256ul;

    // Warp-private 528-float slice inside skv (2,112 B): holds all 8 O_acc tiles (512 floats) at once.
    threadgroup float* o_tmp = reinterpret_cast<threadgroup float*>(skv + warp * 4u * uint(kKvStride));
    const uint kh = warp >> 1u;
    const uint dh = warp & 1u;

    simdgroup_float8x8 O_acc[8];
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
        O_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (int c0 = 0; c0 < n_ids; c0 += kQsaChunk) {
        const int n_here = min(kQsaChunk, n_ids - c0);
        if (int(tid) < kQsaChunk) {
            int cell = (int(tid) < n_here) ? sel_ids[ulong(qi) * ulong(sel_cap) + ulong(c0 + int(tid))] : -1;
            if (cell >= 0 && ring > 0) cell %= ring;
            scell[tid] = cell;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 1: Q (8x256) * K_chunk^T (256x64) -> sp_f (8x64), software-pipelined 16 K rows/step.
        {
            Row256Q8 kq_buf[4];
            uint4 kf_buf[4];
#pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                const int cell = scell[warp * 4u + r];
                if (IS_Q8) kq_buf[r] = prefetch_row256_q8(k_codes, k_scales, k_cs, k_ss, cell, kvh, lane);
                else       kf_buf[r] = prefetch_row256_f16(k_f16, kv_f16_rs, cell, kvh, lane);
            }

            for (int c_tile = 0; c_tile < n_here; c_tile += 16) {
#pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) {
                    threadgroup half* dst = skv + (warp * 4u + r) * uint(kKvStride);
                    if (IS_Q8) store_row256_q8(kq_buf[r], dst, lane);
                    else       store_row256_f16(kf_buf[r], dst, lane);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (c_tile + 16 < n_here) {
#pragma clang loop unroll(full)
                    for (uint r = 0u; r < 4u; ++r) {
                        const int cell = scell[uint(c_tile + 16) + warp * 4u + r];
                        if (IS_Q8) kq_buf[r] = prefetch_row256_q8(k_codes, k_scales, k_cs, k_ss, cell, kvh, lane);
                        else       kf_buf[r] = prefetch_row256_f16(k_f16, kv_f16_rs, cell, kvh, lane);
                    }
                }

                if (c_tile + int(kh) * 8 < n_here) {
                    simdgroup_float8x8 S_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    const int d_base = int(dh) * 128;
                    threadgroup half* sk_half = skv + kh * 8u * uint(kKvStride) + d_base;
#pragma clang loop unroll(full)
                    for (int d = 0; d < 128; d += 8) {
                        simdgroup_half8x8 mq, mk;
                        simdgroup_load(mq, &sq_h[0][d_base + d], kQStride, ulong2(0, 0), false);
                        simdgroup_load(mk, sk_half + d, kKvStride, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(S_acc, mq, mk, S_acc);
                    }
                    if (dh == 0u) {
                        simdgroup_store(S_acc, &sp_f[0][c_tile + int(kh) * 8], kPfStride, ulong2(0, 0), false);
                    } else {
                        simdgroup_store(S_acc, sp_tmp + kh * 64u, 8, ulong2(0, 0), false);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint mh = tid >> 4u;
                const uint mc = tid & 15u;
                if (c_tile + int(mc) < n_here) {
                    sp_f[mh][c_tile + int(mc)] += sp_tmp[(mc >> 3u) * 64u + mh * 8u + (mc & 7u)];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Phase 2: FP32 online softmax. Each of 4 warps handles 2 query heads.
        for (int hh = 0; hh < 2; ++hh) {
            const int h = int(warp) + hh * 4;
            if (h < G) {
                const float s0 = (int(lane) < n_here) ? (sp_f[h][lane] * scale) : -FLT_MAX;
                const float s1 = (int(lane) + 32 < n_here) ? (sp_f[h][lane + 32u] * scale) : -FLT_MAX;
                const float m_chunk = simd_max(max(s0, s1));
                const float m_old = s_m[h];
                const float m_new = max(m_old, m_chunk);
                const float alpha = (m_old > -FLT_MAX * 0.5f) ? exp(m_old - m_new) : 0.0f;
                const float w0 = (int(lane) < n_here) ? exp(s0 - m_new) : 0.0f;
                const float w1 = (int(lane) + 32 < n_here) ? exp(s1 - m_new) : 0.0f;
                const float l_chunk = simd_sum(w0 + w1);
                sp_h[h * kPhStride + int(lane)] = half(w0);
                sp_h[h * kPhStride + int(lane) + 32] = half(w1);
                if (lane == 0u) {
                    s_alpha[h] = alpha;
                    s_m[h] = m_new;
                    s_l[h] = fma(s_l[h], alpha, l_chunk);
                }
            } else {
                sp_h[h * kPhStride + int(lane)] = half(0.0h);
                sp_h[h * kPhStride + int(lane) + 32] = half(0.0h);
                if (lane == 0u) s_alpha[h] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: P (8x64) * V_chunk (64x256) -> O_acc[0..7] (8x64 per warp).
        if (c0 > 0) {
            bool need_rescale = false;
            for (int h = 0; h < G; ++h) {
                if (s_alpha[h] != 1.0f) need_rescale = true;
            }
            if (need_rescale) {
                const uint r0 = lane >> 3u;
                const uint r1 = (lane + 32u) >> 3u;
                const float a0 = s_alpha[r0];
                const float a1 = s_alpha[r1];
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    simdgroup_store(O_acc[j], o_tmp + uint(j) * 64u, 8, ulong2(0, 0), false);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    o_tmp[j * 64u + lane] *= a0;
                    o_tmp[j * 64u + lane + 32u] *= a1;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    simdgroup_load(O_acc[j], o_tmp + uint(j) * 64u, 8, ulong2(0, 0), false);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Software-pipelined 16 full V rows/step overlapping device prefetch with 16 back-to-back MMAs.
        {
            Row256Q8 vq_buf[4];
            uint4 vf_buf[4];
#pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                const int cell = scell[warp * 4u + r];
                if (IS_Q8) vq_buf[r] = prefetch_row256_q8(v_codes, v_scales, v_cs, v_ss, cell, kvh, lane);
                else       vf_buf[r] = prefetch_row256_f16(v_f16, kv_f16_rs, cell, kvh, lane);
            }

            const uint d_warp = warp * 64u;
            for (int k0 = 0; k0 < n_here; k0 += 16) {
#pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) {
                    threadgroup half* dst = skv + (warp * 4u + r) * uint(kKvStride);
                    if (IS_Q8) store_row256_q8(vq_buf[r], dst, lane);
                    else       store_row256_f16(vf_buf[r], dst, lane);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (k0 + 16 < n_here) {
#pragma clang loop unroll(full)
                    for (uint r = 0u; r < 4u; ++r) {
                        const int cell = scell[uint(k0 + 16) + warp * 4u + r];
                        if (IS_Q8) vq_buf[r] = prefetch_row256_q8(v_codes, v_scales, v_cs, v_ss, cell, kvh, lane);
                        else       vf_buf[r] = prefetch_row256_f16(v_f16, kv_f16_rs, cell, kvh, lane);
                    }
                }

                simdgroup_half8x8 mp0;
                simdgroup_load(mp0, sp_h + k0, kPhStride, ulong2(0, 0), false);
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, skv + d_warp + uint(j) * 8u, kKvStride, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(O_acc[j], mp0, mv, O_acc[j]);
                }
                if (k0 + 8 < n_here) {
                    simdgroup_half8x8 mp1;
                    simdgroup_load(mp1, sp_h + k0 + 8, kPhStride, ulong2(0, 0), false);
                    threadgroup half* sv1 = skv + 8u * uint(kKvStride) + d_warp;
#pragma clang loop unroll(full)
                    for (int j = 0; j < 8; ++j) {
                        simdgroup_half8x8 mv;
                        simdgroup_load(mv, sv1 + uint(j) * 8u, kKvStride, ulong2(0, 0), false);
                        simdgroup_multiply_accumulate(O_acc[j], mp1, mv, O_acc[j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Phase 4: Final output normalization O_acc[0..7] / s_l -> out (all 8 tiles at once).
    const uint r0 = lane >> 3u;
    const uint c0_l = lane & 7u;
    const uint r1 = (lane + 32u) >> 3u;
    const float inv_l0 = (int(r0) < G && s_l[r0] > 0.0f) ? (1.0f / s_l[r0]) : 0.0f;
    const float inv_l1 = (int(r1) < G && s_l[r1] > 0.0f) ? (1.0f / s_l[r1]) : 0.0f;
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
        simdgroup_store(O_acc[j], o_tmp + uint(j) * 64u, 8, ulong2(0, 0), false);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint d_base = warp * 64u + c0_l;
    if (int(r0) < G) {
#pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            o_base[ulong(r0) * 256ul + ulong(d_base + j * 8u)] = o_tmp[j * 64u + lane] * inv_l0;
        }
    }
    if (int(r1) < G) {
#pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            o_base[ulong(r1) * 256ul + ulong(d_base + j * 8u)] = o_tmp[j * 64u + lane + 32u] * inv_l1;
        }
    }
}

template [[host_name("q4_qsa_attend_batch_mma_f16_8")]] kernel decltype(q4_qsa_attend_batch_mma_kernel<false>) q4_qsa_attend_batch_mma_kernel<false>;
template [[host_name("q4_qsa_attend_batch_mma_q8_8")]] kernel decltype(q4_qsa_attend_batch_mma_kernel<true>) q4_qsa_attend_batch_mma_kernel<true>;

// ---- 4. MTP (blk.40) Input Fusion & 2D Split ----

kernel void q4_mtp_eh_concat_kernel(constant Q4Args& a [[buffer(0)]],
                                    uint b [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[8];
    const int n_embd = a.n[0];
    const int hc = a.n[1];
    const float eps = a.f[0];
    const int t = int(b) / hc;
    const int c = int(b) - t * hc;

    device const float* er = static_cast<device const float*>(a.p[0]) + ulong(t) * ulong(n_embd);
    device const float* hr = static_cast<device const float*>(a.p[1]) + (ulong(t) * ulong(hc) + ulong(c)) * ulong(n_embd);
    device const float* w_enorm = static_cast<device const float*>(a.p[2]);
    device const float* wh = static_cast<device const float*>(a.p[3]) + ulong(c) * ulong(n_embd);
    device float* dst = static_cast<device float*>(a.p[4]) + (ulong(t) * ulong(hc) + ulong(c)) * ulong(2 * n_embd);

    float sse = 0.0f, ssh = 0.0f;
    for (int d = int(tid); d < n_embd; d += 256) {
        const float ev = er[d], hv = hr[d];
        sse = fma(ev, ev, sse);
        ssh = fma(hv, hv, ssh);
    }
    const float inv_e = rsqrt(block_sum_256(sse, part, tid) / float(n_embd) + eps);
    const float inv_h = rsqrt(block_sum_256(ssh, part, tid) / float(n_embd) + eps);
    for (int d = int(tid); d < n_embd; d += 256) {
        dst[d] = er[d] * inv_e * w_enorm[d];
        dst[n_embd + d] = hr[d] * inv_h * wh[d];
    }
}

kernel void q4_split_2d_kernel(constant Q4Args& a [[buffer(0)]],
                               uint idx [[thread_position_in_grid]]) {
    const int na = a.n[0];
    const int nb = a.n[1];
    const int rows = a.n[2];
    const int width = na + nb;
    const ulong total = ulong(rows) * ulong(width);
    if (ulong(idx) >= total) return;
    const int r = int(ulong(idx) / ulong(width));
    const int c = int(ulong(idx) - ulong(r) * ulong(width));
    const float v = static_cast<device const float*>(a.p[0])[idx];
    if (c < na) static_cast<device float*>(a.p[1])[ulong(r) * ulong(na) + ulong(c)] = v;
    else static_cast<device float*>(a.p[2])[ulong(r) * ulong(nb) + ulong(c - na)] = v;
}

// ---- 5. Fused GDN Decode Kernels ----

kernel void q4_gdn_conv_l2_gates_kernel(constant Q4Args& a [[buffer(0)]],
                                        uint b [[threadgroup_position_in_grid]],
                                        uint d [[thread_index_in_threadgroup]]) {
    const int s_dim = a.n[0];
    const int v_heads = a.n[1];
    const int k_heads = a.n[2];
    const int rows = a.n[3];
    const float eps = a.f[0];
    const int conv_heads = 2 * k_heads + v_heads;

    if (int(b) == conv_heads) {
        device const float* beta_alpha = static_cast<device const float*>(a.p[1]);
        device float* alpha_out = static_cast<device float*>(a.p[5]);
        device float* beta_out = static_cast<device float*>(a.p[6]);
        device const float* dt = static_cast<device const float*>(a.p[7]);
        device const float* a_vec = static_cast<device const float*>(a.p[8]);
        const int total = rows * v_heads;
        for (int at = int(d); at < total; at += s_dim) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            device const float* ba = beta_alpha + ulong(t) * ulong(2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a_vec[h]);
            beta_out[at] = q4_sig(raw_b);
        }
        return;
    }

    threadgroup float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const int c = int(b) * s_dim + int(d);
    const bool is_q = (int(b) < k_heads);
    const bool is_qk = (int(b) < 2 * k_heads);
    const float q_scale = rsqrt(float(s_dim));

    device const float* qkv_gate = static_cast<device const float*>(a.p[0]);
    device const float* wc = static_cast<device const float*>(a.p[2]) + ulong(c) * 4ul;
    device float* st = static_cast<device float*>(a.p[3]) + ulong(c) * 3ul;
    device float* qkv_out = static_cast<device float*>(a.p[4]);
    device float* snap_past = static_cast<device float*>(a.p[13]);

    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[ulong(t) * qg_stride + ulong(c)];
        const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (device float* sp = snap_of(snap_past, a.stride, a.snaps, t)) {
            device float* dst = sp + ulong(c) * 3ul;
            dst[0] = s0;
            dst[1] = s1;
            dst[2] = s2;
        }
        float y = sum * q4_sig(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part, d);
            y *= rsqrt(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[ulong(t) * ulong(conv_dim) + ulong(c)] = y;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// 4 columns (4 simdgroups = 128 threads) per threadgroup for s_dim == 128.
kernel void q4_gdn_state_reg_128_kernel(constant Q4Args& a [[buffer(0)]],
                                        uint tg [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    const int dim = 128;
    const int n_head = a.n[1];
    const int k_heads = a.n[2];
    const int rows = a.n[3];
    const int per_head = dim / 4;   // 32 threadgroups per head
    const int h = int(tg) / per_head;
    const int hk = h % k_heads;
    const int j = (int(tg) % per_head) * 4 + int(tid >> 5u);
    const uint lane = tid & 31u;
    if (j >= dim) return;

    device const float* qkv = static_cast<device const float*>(a.p[4]);
    device const float* decay = static_cast<device const float*>(a.p[5]);
    device const float* share = static_cast<device const float*>(a.p[6]);
    device float* s = static_cast<device float*>(a.p[9]);
    device float* out = static_cast<device float*>(a.p[11]);
    device float* snap = static_cast<device float*>(a.p[13]);

    const ulong keys = ulong(dim) * ulong(k_heads);
    const ulong d_inner = ulong(dim) * ulong(n_head);
    const ulong row_n = 2ul * keys + d_inner;
    const ulong mine = (ulong(h) * ulong(dim) + ulong(j)) * ulong(dim);
    device float* col = s + mine;

    float c[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) c[k] = col[lane + uint(k) * 32u];

    for (int row = 0; row < rows; ++row) {
        device const float* x = qkv + ulong(row) * row_n;
        float q[4], kk[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            q[k] = x[ulong(hk) * ulong(dim) + lane + uint(k) * 32u];
            kk[k] = x[keys + ulong(hk) * ulong(dim) + lane + uint(k) * 32u];
        }
        const float v = x[2ul * keys + ulong(h) * ulong(dim) + ulong(j)];
        const float dc = decay[ulong(row) * ulong(n_head) + ulong(h)];
        const float sh = share[ulong(row) * ulong(n_head) + ulong(h)];

        float sk = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) sk = fma(dc * c[k], kk[k], sk);
        sk = simd_sum(sk);
        const float delta = (v - sk) * sh;

        float o = 0.0f;
        device float* m = snap_of(snap, a.stride, a.snaps, row);
        if (m) m += mine;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            const uint i = lane + uint(k) * 32u;
            const float nv = fma(dc, c[k], kk[k] * delta);
            c[k] = nv;
            if (m) m[i] = nv;
            o = fma(nv, q[k], o);
        }
        o = simd_sum(o);
        if (lane == 0u) out[ulong(row) * d_inner + ulong(h) * ulong(dim) + ulong(j)] = o;
    }
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) col[lane + uint(k) * 32u] = c[k];
}

template <bool QUANT>
kernel void q4_gdn_out_sigmoid_quant_kernel(constant Q4Args& a [[buffer(0)]],
                                            uint bh [[threadgroup_position_in_grid]],
                                            uint d [[thread_index_in_threadgroup]]) {
    threadgroup float part[4];
    const int s_dim = a.n[0];
    const int v_heads = a.n[1];
    const int conv_dim = a.n[4];
    const float eps = a.f[0];
    const int t = int(bh) / v_heads;
    const int h = int(bh) - t * v_heads;
    const int d_inner = v_heads * s_dim;
    const ulong qg_stride = ulong(conv_dim + d_inner);

    device const float* qkv_gate = static_cast<device const float*>(a.p[0]);
    device const float* o_norm = static_cast<device const float*>(a.p[10]);
    device float* out = static_cast<device float*>(a.p[11]);

    const ulong at = ulong(bh) * ulong(s_dim) + d;
    const float o = out[at];
    const float os = block_sum_128(o * o, part, d);
    const float z = qkv_gate[ulong(t) * qg_stride + ulong(conv_dim) + ulong(h * s_dim) + d];
    const float y = o * rsqrt(os / float(s_dim) + eps) * o_norm[d] * q4_sig(z);
    out[at] = y;
    if (QUANT) {
        device uchar* q_row = static_cast<device uchar*>(a.p[12]) + ulong(t) * ulong(d_inner >> 5) * 36ul;
        q8_put(q_row, h * s_dim + int(d), y);
    }
}

template [[host_name("q4_gdn_out_sigmoid_quant_0")]] kernel decltype(q4_gdn_out_sigmoid_quant_kernel<false>) q4_gdn_out_sigmoid_quant_kernel<false>;
template [[host_name("q4_gdn_out_sigmoid_quant_1")]] kernel decltype(q4_gdn_out_sigmoid_quant_kernel<true>) q4_gdn_out_sigmoid_quant_kernel<true>;

// ---- 6. Fused Shared-Expert Scalar Gate + In-Place Multiply ----

kernel void q4_shexp_gate_mul_kernel(constant Q4Args& a [[buffer(0)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[8];
    const int n_embd = a.n[0];
    device const float* wg = static_cast<device const float*>(a.p[0]);
    device const float* xn = static_cast<device const float*>(a.p[1]) + ulong(row) * ulong(n_embd);
    device float* fo = static_cast<device float*>(a.p[2]) + ulong(row) * ulong(n_embd);
    float s = 0.0f;
    for (int i = int(tid); i < n_embd; i += 256) s = fma(wg[i], xn[i], s);
    const float dot = block_sum_256(s, part, tid);
    const float g = q4_sig(dot);
    for (int i = int(tid); i < n_embd; i += 256) fo[i] *= g;
}

// ---- 7. Fused GR Up-Projection + Sigmoid Gate + HC-4 Mean + Q8_1 Quantization ----
// Supports hc == 4, hc_lr == 256, rows in 1..4, n_embd % 32 == 0.
// Grid: {n_embd / 32, 1, 1}, Threads: 512 (16 SIMD groups = 32 half-warps of 16 lanes; 1 channel per half-warp).

struct q4_block_q8_0 {
    half d;
    char qs[32];
};

struct q4_block_q4_K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

struct q4_block_q6_K {
    uchar ql[128];
    uchar qh[64];
    char scales[16];
    half d;
};

static inline uchar2 q4_k4_scale_min(int j, int k, device const uchar* q) {
    return j < 4
        ? uchar2(uchar(q[j + k] & 63u), uchar(q[j + 4 + k] & 63u))
        : uchar2(uchar((q[j + 4 + k] & 0xFu) | ((q[j - 4 + k] & 0xC0u) >> 2u)),
                 uchar((q[j + 4 + k] >> 4u) | ((q[j + k] & 0xC0u) >> 2u)));
}

template <int WTYPE, bool QUANT, int MAXR>
kernel void q4_gr_up_gate_mean_kernel(constant Q4Args& a [[buffer(0)]],
                                      uint tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup char4 sq[MAXR][64];
    threadgroup float sd[MAXR][8];
    threadgroup short sqs[MAXR][16];
    threadgroup float out_blk[MAXR][32];

    const int n_embd = a.n[0];
    const int rows = a.n[3];
    const int c0 = int(tg) * 32;

    device const uchar* w_up = static_cast<device const uchar*>(a.p[0]);
    device const uchar* lo_q8 = static_cast<device const uchar*>(a.p[1]);
    device const float* gr_xn = static_cast<device const float*>(a.p[2]);
    device float* out = static_cast<device float*>(a.p[3]);

    // Step 1: Stage quantized Q8_1 codes (char4), scales (float), and 16-elem integer sums into TG memory (~3.5 KiB for MAXR=8).
    if (tid < 256u) {
        const uint blk = tid >> 5u;
        const uint lane = tid & 31u;
        const uint piece = tid >> 4u;
        const uint p_lane = tid & 15u;
        for (int t = 0; t < MAXR; ++t) {
            if (t >= rows) break;
            device const uchar* qb = lo_q8 + (ulong(t) * 8ul + ulong(blk)) * 36ul;
            if (lane == 0u) sd[t][blk] = float(*reinterpret_cast<device const half*>(qb));
            if ((lane & 3u) == 0u) sq[t][tid >> 2u] = reinterpret_cast<device const char4*>(qb + 4)[lane >> 2u];
            if (WTYPE == 14 || WTYPE == 12) {
                int ps = int(reinterpret_cast<device const char*>(qb + 4)[lane]);
                ps += simd_shuffle_xor(ps, 8u);
                ps += simd_shuffle_xor(ps, 4u);
                ps += simd_shuffle_xor(ps, 2u);
                ps += simd_shuffle_xor(ps, 1u);
                if (p_lane == 0u) sqs[t][piece] = short(ps);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: 32 half-warps of 16 lanes compute channels c0..c0+31 across all 4 streams & 1..MAXR rows using float4 FMA.
    const uint ch = tid >> 4u;        // 0..31
    const short il = short(tid & 15u); // 0..15 (16-element piece of the 256-element row)
    const int col = c0 + int(ch);
    const uint qbase = uint(il) * 4u;
    const uint blk_idx = uint(il >> 1);

    float acc[MAXR];
    for (int t = 0; t < MAXR; ++t) acc[t] = 0.0f;
    for (int s = 0; s < 4; ++s) {
        const ulong r = ulong(s) * ulong(n_embd) + ulong(col);
        float4 wv[4];
        float k_scale = 0.0f;
        float k_min = 0.0f;

        if (WTYPE == 14) {   // Q6_K: 1 superblock (210 bytes) per output row
            device const q4_block_q6_K* b = reinterpret_cast<device const q4_block_q6_K*>(w_up) + r;
            device const ushort* ql = reinterpret_cast<device const ushort*>(b->ql) + 32 * (il / 8) + 16 * ((il / 2) & 1) + 8 * (il & 1);
            device const ushort* qh = reinterpret_cast<device const ushort*>(b->qh) + 16 * (il / 8) + 8 * (il & 1);
            const float sc = float(b->scales[(il & 1) + 2 * (il / 2)]);
            const short kk = (il / 2) & 3;
            const uint mask1 = kk > 1 ? (kk > 2 ? 0xC0C0C0C0u : 0x30303030u) : (kk > 0 ? 0x0C0C0C0Cu : 0x03030303u);
            const uint mask2 = kk > 1 ? 0xF0F0F0F0u : 0x0F0F0F0Fu;
            const uint shr_h = kk > 2 ? 2u : 0u;
            const uint shl_h = kk > 1 ? 0u : (kk > 0 ? 2u : 4u);
            const uint shr_l = kk > 1 ? 4u : 0u;
            for (int i = 0; i < 4; ++i) {
                const uint low = (uint(ql[2 * i]) | (uint(ql[2 * i + 1]) << 16u)) & mask2;
                const uint high = (uint(qh[2 * i]) | (uint(qh[2 * i + 1]) << 16u)) & mask1;
                wv[i] = float4(as_type<uchar4>(((high << shl_h) >> shr_h) | (low >> shr_l)));
            }
            k_scale = float(b->d) * sc;
        } else if (WTYPE == 8) {   // Q8_0: 8 blocks (272 bytes) per output row
            device const q4_block_q8_0* b = reinterpret_cast<device const q4_block_q8_0*>(w_up) + r * 8ul + ulong(blk_idx);
            device const ushort* q = reinterpret_cast<device const ushort*>(b->qs + 16 * (il & 1));
            for (int i = 0; i < 4; ++i) {
                const char2 c0_b = as_type<char2>(q[2 * i]);
                const char2 c1_b = as_type<char2>(q[2 * i + 1]);
                wv[i] = float4(float(c0_b.x), float(c0_b.y), float(c1_b.x), float(c1_b.y));
            }
            k_scale = float(b->d);
        } else {   // WTYPE == 12 (Q4_K): 1 superblock (144 bytes) per output row
            device const q4_block_q4_K* b = reinterpret_cast<device const q4_block_q4_K*>(w_up) + r;
            const uchar2 sc = q4_k4_scale_min((il / 4) * 2, (il & 3) / 2, b->scales);
            device const uint* q = reinterpret_cast<device const uint*>(b->qs + (il / 4) * 32 + 16 * (il & 1));
            const uint sh = (il & 2) ? 4u : 0u;
            for (int i = 0; i < 4; ++i) {
                wv[i] = float4(as_type<uchar4>((q[i] >> sh) & 0x0F0F0F0Fu));
            }
            k_scale = float(b->d) * float(sc[0]);
            k_min = float(b->dmin) * float(sc[1]);
        }

        for (int t = 0; t < MAXR; ++t) {
            if (t >= rows) break;
            const float sdot = dot(wv[0], float4(sq[t][qbase + 0u])) + dot(wv[1], float4(sq[t][qbase + 1u])) +
                               dot(wv[2], float4(sq[t][qbase + 2u])) + dot(wv[3], float4(sq[t][qbase + 3u]));
            const float dx = sd[t][blk_idx];
            float part;
            if (WTYPE == 14) {
                part = (k_scale * dx) * fma(-32.0f, float(sqs[t][il]), sdot);
            } else if (WTYPE == 8) {
                part = (k_scale * dx) * sdot;
            } else {
                part = dx * fma(k_scale, sdot, -k_min * float(sqs[t][il]));
            }
            part += simd_shuffle_xor(part, 8u);
            part += simd_shuffle_xor(part, 4u);
            part += simd_shuffle_xor(part, 2u);
            part += simd_shuffle_xor(part, 1u);
            if (il == 0) {
                const float xv = gr_xn[(ulong(t) * 4ul + ulong(s)) * ulong(n_embd) + ulong(col)];
                acc[t] = fma(xv, q4_sig(part), acc[t]);
            }
        }
    }
    if (il == 0) {
        for (int t = 0; t < MAXR; ++t) {
            if (t >= rows) break;
            out_blk[t][ch] = acc[t] * 0.25f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: First `rows` SIMD groups write out[t, c0..c0+31] and (optionally) quantize to Q8_1.
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    if (int(warp) < rows) {
        const float v = out_blk[warp][lane];
        out[ulong(warp) * ulong(n_embd) + ulong(c0) + lane] = v;
        if (QUANT) {
            device uchar* q_row = static_cast<device uchar*>(a.p[4]) + ulong(warp) * ulong(n_embd >> 5) * 36ul;
            q8_put(q_row, c0 + int(lane), v);
        }
    }
}

template [[host_name("q4_gr_up_q6_K_0")]] kernel decltype(q4_gr_up_gate_mean_kernel<14, false, 4>) q4_gr_up_gate_mean_kernel<14, false, 4>;
template [[host_name("q4_gr_up_q6_K_1")]] kernel decltype(q4_gr_up_gate_mean_kernel<14, true, 4>)  q4_gr_up_gate_mean_kernel<14, true, 4>;
template [[host_name("q4_gr_up_q8_0_0")]] kernel decltype(q4_gr_up_gate_mean_kernel<8, false, 4>)  q4_gr_up_gate_mean_kernel<8, false, 4>;
template [[host_name("q4_gr_up_q8_0_1")]] kernel decltype(q4_gr_up_gate_mean_kernel<8, true, 4>)   q4_gr_up_gate_mean_kernel<8, true, 4>;
template [[host_name("q4_gr_up_q4_K_0")]] kernel decltype(q4_gr_up_gate_mean_kernel<12, false, 4>) q4_gr_up_gate_mean_kernel<12, false, 4>;
template [[host_name("q4_gr_up_q4_K_1")]] kernel decltype(q4_gr_up_gate_mean_kernel<12, true, 4>)  q4_gr_up_gate_mean_kernel<12, true, 4>;
template [[host_name("q4_gr_up_q6_K_r8_0")]] kernel decltype(q4_gr_up_gate_mean_kernel<14, false, 8>) q4_gr_up_gate_mean_kernel<14, false, 8>;
template [[host_name("q4_gr_up_q6_K_r8_1")]] kernel decltype(q4_gr_up_gate_mean_kernel<14, true, 8>)  q4_gr_up_gate_mean_kernel<14, true, 8>;
template [[host_name("q4_gr_up_q8_0_r8_0")]] kernel decltype(q4_gr_up_gate_mean_kernel<8, false, 8>)  q4_gr_up_gate_mean_kernel<8, false, 8>;
template [[host_name("q4_gr_up_q8_0_r8_1")]] kernel decltype(q4_gr_up_gate_mean_kernel<8, true, 8>)   q4_gr_up_gate_mean_kernel<8, true, 8>;
template [[host_name("q4_gr_up_q4_K_r8_0")]] kernel decltype(q4_gr_up_gate_mean_kernel<12, false, 8>) q4_gr_up_gate_mean_kernel<12, false, 8>;
template [[host_name("q4_gr_up_q4_K_r8_1")]] kernel decltype(q4_gr_up_gate_mean_kernel<12, true, 8>)  q4_gr_up_gate_mean_kernel<12, true, 8>;
