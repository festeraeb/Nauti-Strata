// metal/src/poly/inkling_flash.metal - ink_attend_batch() on the matrix units (Metal 4's matmul2d): a prompt batch's
// attention with Inkling 2's bias by distance and sink, no score written out.  Loads K and V directly from fp16, fp8,
// q8_0, or q4_0 caches (with ring wrapping) into a reused threadgroup tile, grouping up to 4 GQA query heads per KV
// head across SIMD groups (zero kv16 copy).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Args {
    device void* p[72];
    long pos;
    ulong stride;
    int n[24];
    float f[16];
};
constant constexpr int QB = 16, KC = 32, NR = 16;

inline float e4m3_val(uchar c) {
    const uint s = uint(c >> 7) << 31;
    const uint e = (c >> 3) & 15u;
    const uint m = c & 7u;
    if (e == 0u) return as_type<float>(s) + (m ? ldexp(float(m), -9) * (s ? -1.0f : 1.0f) : 0.0f);
    if (e == 15u && m == 7u) return NAN;
    return as_type<float>(s | ((e + 120u) << 23) | (m << 20));
}

template <int D, int FMT>
inline void load_kv_tile(device const uchar* cache, threadgroup half* kv, long c0, int nc, int nkv, int kh, int ring,
                         uint tid, int nth) {
    for (int it = int(tid); it < KC * (D / 4); it += nth) {
        const int c = it >> 5, d = (it & 31) * 4;
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(kv + it * 4);
        if (c >= nc) {
            *dst = half4(0.0h);
            continue;
        }
        const long pos_k = c0 + long(c);
        const long cell = ring > 0 ? pos_k % ring : pos_k;
        if (FMT == 0) {
            *dst = *reinterpret_cast<device const half4*>(reinterpret_cast<device const half*>(cache) +
                                                          (ulong(cell) * nkv + kh) * D + d);
        } else if (FMT == 1) {
            device const uchar* row = cache + ulong(cell) * (ulong(nkv) * D + ulong(nkv) * 4);
            const float sc = reinterpret_cast<device const float*>(row + ulong(nkv) * D)[kh];
            const uchar4 u = *reinterpret_cast<device const uchar4*>(row + ulong(kh) * D + d);
            *dst = half4(e4m3_val(u.x) * sc, e4m3_val(u.y) * sc, e4m3_val(u.z) * sc, e4m3_val(u.w) * sc);
        } else if (FMT == 2) {
            device const uchar* row = cache + ulong(cell) * (ulong(nkv) * D + ulong(nkv) * D / 16);
            const float sc = float(reinterpret_cast<device const half*>(row + ulong(nkv) * D)[(ulong(kh) * D + d) >> 5]);
            const char4 q4 = *reinterpret_cast<device const char4*>(row + ulong(kh) * D + d);
            *dst = half4(float4(q4) * sc);
        } else {
            device const uchar* row = cache + ulong(cell) * (ulong(nkv) * D / 2 + ulong(nkv) * D / 16);
            const ulong blk = (ulong(kh) * D + d) >> 5;
            const int in_blk = d & 31;
            const float sc = float(reinterpret_cast<device const half*>(row + ulong(nkv) * D / 2)[blk]);
            const uint u = *reinterpret_cast<device const uint*>(row + blk * 16 + (in_blk & 15));
            const bool hi_nib = in_blk >= 16;
            const int q0 = hi_nib ? int((u >> 4) & 0xFu) : int(u & 0xFu);
            const int q1 = hi_nib ? int((u >> 12) & 0xFu) : int((u >> 8) & 0xFu);
            const int q2 = hi_nib ? int((u >> 20) & 0xFu) : int((u >> 16) & 0xFu);
            const int q3 = hi_nib ? int((u >> 28) & 0xFu) : int((u >> 24) & 0xFu);
            *dst = half4(float4(float(q0 - 8), float(q1 - 8), float(q2 - 8), float(q3 - 8)) * sc);
        }
    }
}

template <int G, int FMT>
kernel void ink_flash_128_g(constant Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int D = 128, NTH = G * 32;
    threadgroup half qs[G * QB * D];
    threadgroup uint32_t raw[(KC * D * 2) / 4];   // reused as kv[32 * 128] halves (8 KiB) and sp[G * 16 * 32] floats (<= 8 KiB)
    threadgroup half p[G * QB * KC];
    threadgroup float fac[G * QB], lsum[G * QB], mrun[G * QB];
    threadgroup half* kv = reinterpret_cast<threadgroup half*>(raw);
    threadgroup float* sp = reinterpret_cast<threadgroup float*>(raw);

    const int rows = a.n[0], heads = a.n[1], nkv = a.n[2], extent = a.n[5], window = a.n[6], ring = a.n[7];
    const int per = heads / nkv, n_gqa = (per + G - 1) / G;
    const int kh = int(tg.x) / n_gqa, gt = int(tg.x) % n_gqa, hp0 = gt * G, nh_tile = min(G, per - hp0);
    const int t0 = int(tg.y) * QB, n = min(QB, rows - t0);
    const bool active_sg = int(sg) < nh_tile;
    const int h_sg = kh * per + hp0 + int(sg);
    const long start = a.pos, last = start + t0 + n - 1;
    const long first = window > 0 ? max(0L, start + t0 - window + 1) : 0;

    device const float* q = static_cast<device const float*>(a.p[0]);
    device const float* r = static_cast<device const float*>(a.p[1]);
    device const float* rel = static_cast<device const float*>(a.p[5]);
    device const uchar* keys = static_cast<device const uchar*>(a.p[3]);
    device const uchar* vals = static_cast<device const uchar*>(a.p[4]);

    for (int i = int(tid); i < G * QB * D; i += NTH) {
        const int g_loc = i / (QB * D), rem = i % (QB * D), t = rem / D, d = rem % D;
        qs[i] = (g_loc < nh_tile && t < n) ? half(q[(ulong(t0 + t) * heads + (kh * per + hp0 + g_loc)) * D + d])
                                           : half(0.0h);
    }
    for (int i = int(tid); i < G * QB; i += NTH) {
        mrun[i] = 0.0f;
        lsum[i] = 1.0f;
        fac[i] = 0.0f;
    }

    constexpr auto dS = matmul2d_descriptor(QB, KC, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dO = matmul2d_descriptor(QB, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ_sg(qs + int(sg) * QB * D, dextents<int32_t, 2>(D, QB));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP_sg(p + int(sg) * QB * KC, dextents<int32_t, 2>(KC, QB));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tKV(kv, dextents<int32_t, 2>(D, KC));

    auto tPh = tP_sg.template slice<32, QB>(0, 0);
    auto rv0 = tKV.template slice<64, 32>(0, 0);
    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>;
    using VType = __tensor_ops_detail::__remove_addrspace_t<decltype(rv0)>;
    auto acc = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    auto tot0 = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    auto tot1 = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    for (uint16_t i = 0; i < tot0.get_capacity(); ++i)
        if (tot0.is_valid_element(i)) tot0[i] = 0.0f;
    for (uint16_t i = 0; i < tot1.get_capacity(); ++i)
        if (tot1.is_valid_element(i)) tot1[i] = 0.0f;

    auto tA0 = tQ_sg.template slice<32, QB>(0, 0);
    auto tB0 = tKV.template slice<32, KC>(0, 0);
    using AType = __tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>;
    using KType = __tensor_ops_detail::__remove_addrspace_t<decltype(tB0)>;
    auto s = opS.template get_destination_cooperative_tensor<AType, KType, float>();

    constexpr int TPR = 32 / QB, KPT = KC / TPR;   // 2 lanes per token, 16 keys per lane
    const int st = int(lane) / TPR, sj = int(lane) % TPR, sk1 = sj * KPT;
    const long sown = start + t0 + st, slo = window > 0 ? max(0L, sown - window + 1) : 0;
    const float ssink = (active_sg && st < n) ? static_cast<device const float*>(a.p[2])[ulong(t0 + st) * heads + h_sg] : 0.0f;
    const float sscale = a.f[0];
    float4 rs0 = float4(0.0f), rs1 = float4(0.0f), rs2 = float4(0.0f), rs3 = float4(0.0f);
    if (active_sg && st < n) {
        device const float4* r4 = reinterpret_cast<device const float4*>(r + (ulong(t0 + st) * heads + h_sg) * NR);
        rs0 = r4[0]; rs1 = r4[1]; rs2 = r4[2]; rs3 = r4[3];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (long c0 = first; c0 <= last; c0 += KC) {
        const int nc = int(min(long(KC), last - c0 + 1));
        load_kv_tile<D, FMT>(keys, kv, c0, nc, nkv, kh, ring, tid, NTH);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            for (uint16_t i = 0; i < s.get_capacity(); ++i)
                if (s.is_valid_element(i)) s[i] = 0.0f;
            for (int k0 = 0; k0 < D; k0 += 32) {
                auto tA = tQ_sg.template slice<32, QB>(k0, 0);
                auto tB = tKV.template slice<32, KC>(k0, 0);
                opS.run(tA, tB, s);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp + int(sg) * QB * KC, dextents<int32_t, 2>(KC, QB));
            s.store(tS);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const int sg_off = int(sg) * QB;
            const int sp_base = int(sg) * QB * KC + st * KC;
            int c1 = 0, c2 = 0;
            float m0 = 0.0f, m = 0.0f;
            if (st < n) {
                c1 = int(clamp(slo - c0, 0L, long(nc)));
                c2 = int(clamp(sown - c0 + 1, 0L, long(nc)));
                m0 = mrun[sg_off + st];
                m = m0;
                const int lo_c = max(c1, sk1), hi_c = min(c2, sk1 + KPT);
                float vreg[KPT];
                const bool any_rel = sown - (c0 + hi_c - 1) < extent;
                for (int c = lo_c; c < hi_c; ++c) {
                    float v = sp[sp_base + c] * sscale - ssink;
                    if (any_rel) {
                        const long dist = sown - (c0 + c);
                        if (dist < extent) {
                            device const float4* b4 = reinterpret_cast<device const float4*>(rel + ulong(dist) * NR);
                            const float4 b0 = b4[0], b1 = b4[1], b2 = b4[2], b3 = b4[3];
                            v += rs0.x * b0.x + rs0.y * b0.y + rs0.z * b0.z + rs0.w * b0.w;
                            v += rs1.x * b1.x + rs1.y * b1.y + rs1.z * b1.z + rs1.w * b1.w;
                            v += rs2.x * b2.x + rs2.y * b2.y + rs2.z * b2.z + rs2.w * b2.w;
                            v += rs3.x * b3.x + rs3.y * b3.y + rs3.z * b3.z + rs3.w * b3.w;
                        }
                    }
                    vreg[c - sk1] = v;
                    m = max(m, v);
                }
                m = max(m, simd_shuffle_xor(m, 1));
                for (int c = sk1; c < sk1 + KPT; ++c) {
                    const float e = c >= c1 && c < c2 ? exp(vreg[c - sk1] - m) : 0.0f;
                    sp[sp_base + c] = e;
                    p[sp_base + c] = half(e);
                }
            } else {
                for (int c = sk1; c < sk1 + KPT; ++c) p[sp_base + c] = half(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (sj == 0) {
                if (st < n) {
                    const float f = exp(m0 - m);
                    float l = lsum[sg_off + st] * f;
                    for (int c = c1; c < c2; ++c) l += sp[sp_base + c];
                    mrun[sg_off + st] = m;
                    lsum[sg_off + st] = l;
                    fac[sg_off + st] = f;
                } else {
                    fac[sg_off + st] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        load_kv_tile<D, FMT>(vals, kv, c0, nc, nkv, kh, ring, tid, NTH);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            const int sg_off = int(sg) * QB;
            for (uint16_t i = 0; i < acc.get_capacity(); ++i)
                if (acc.is_valid_element(i)) acc[i] = 0.0f;
            auto rv_0 = tKV.template slice<64, 32>(0, 0);
            opO.run(tPh, rv_0, acc);
            for (uint16_t i = 0; i < acc.get_capacity(); ++i)
                if (acc.is_valid_element(i))
                    tot0[i] = fma(tot0[i], fac[sg_off + acc.get_multidimensional_index(i)[1]], acc[i]);

            for (uint16_t i = 0; i < acc.get_capacity(); ++i)
                if (acc.is_valid_element(i)) acc[i] = 0.0f;
            auto rv_1 = tKV.template slice<64, 32>(64, 0);
            opO.run(tPh, rv_1, acc);
            for (uint16_t i = 0; i < acc.get_capacity(); ++i)
                if (acc.is_valid_element(i))
                    tot1[i] = fma(tot1[i], fac[sg_off + acc.get_multidimensional_index(i)[1]], acc[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active_sg) return;
    device float* out = static_cast<device float*>(a.p[7]);
    device const float* gate = static_cast<device const float*>(a.p[6]);
    const int sg_off = int(sg) * QB;
    for (uint16_t i = 0; i < tot0.get_capacity(); ++i)
        if (tot0.is_valid_element(i)) {
            const auto ix = tot0.get_multidimensional_index(i);
            const int t = ix[1];
            if (t < n) {
                const ulong o = (ulong(t0 + t) * heads + h_sg) * D + ix[0];
                float y = tot0[i] / lsum[sg_off + t];
                if (gate) y *= 1.0f / (1.0f + exp(-gate[o]));
                out[o] = y;
            }
        }
    for (uint16_t i = 0; i < tot1.get_capacity(); ++i)
        if (tot1.is_valid_element(i)) {
            const auto ix = tot1.get_multidimensional_index(i);
            const int t = ix[1];
            if (t < n) {
                const ulong o = (ulong(t0 + t) * heads + h_sg) * D + 64 + ix[0];
                float y = tot1[i] / lsum[sg_off + t];
                if (gate) y *= 1.0f / (1.0f + exp(-gate[o]));
                out[o] = y;
            }
        }
}

#define INK_FLASH_G_FMT(G, FMT) \
    template [[host_name("ink_flash_128_g_" #G "_" #FMT)]] kernel decltype(ink_flash_128_g<G, FMT>) ink_flash_128_g<G, FMT>;
#define INK_FLASH_G(G) INK_FLASH_G_FMT(G, 0) INK_FLASH_G_FMT(G, 1) INK_FLASH_G_FMT(G, 2) INK_FLASH_G_FMT(G, 3)
INK_FLASH_G(1) INK_FLASH_G(2) INK_FLASH_G(3) INK_FLASH_G(4)

// Direct device-half KC=64 flash kernel for fp16 layers (zero kv16 copy, zero TG copy on contiguous tiles).
template <bool RING>
kernel void ink_flash_128_direct_t(constant Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int D = 128, KC_DIR = 64, NSG = D / 64, NTH = NSG * 32;
    threadgroup half qs[QB * D];
    threadgroup float sp[NSG][QB * KC_DIR];
    threadgroup half p[QB * KC_DIR];
    threadgroup float fac[QB], lsum[QB], mrun[QB], sink[QB], rs[QB * NR];
    threadgroup half kv_wrap[RING ? KC_DIR * D : 1];
    const int rows = a.n[0], heads = a.n[1], nkv = a.n[2], extent = a.n[5], window = a.n[6], ring = a.n[7];
    const int h = int(tg.x), t0 = int(tg.y) * QB, kh = h / (heads / nkv), n = min(QB, rows - t0);
    const long start = a.pos, last = start + t0 + n - 1;
    const long first = window > 0 ? max(0L, start + t0 - window + 1) : 0;
    device const float* q = static_cast<device const float*>(a.p[0]);
    device const float* r = static_cast<device const float*>(a.p[1]);
    device const float* rel = static_cast<device const float*>(a.p[5]);
    for (int i = tid; i < QB * D; i += NTH) {
        const int t = i / D;
        qs[i] = t < n ? half(q[(ulong(t0 + t) * heads + h) * D + i % D]) : half(0.0h);
    }
    for (int i = tid; i < QB * NR; i += NTH) {
        const int t = i / NR;
        rs[i] = t < n ? r[(ulong(t0 + t) * heads + h) * NR + i % NR] : 0.0f;
    }
    if (tid < QB) {
        mrun[tid] = 0.0f;
        lsum[tid] = 1.0f;
        sink[tid] = tid < n ? static_cast<device const float*>(a.p[2])[ulong(t0 + tid) * heads + h] : 0.0f;
    }
    constexpr auto dS = matmul2d_descriptor(QB, KC_DIR, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dO = matmul2d_descriptor(QB, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(qs, dextents<int32_t, 2>(D, QB));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(KC_DIR, QB));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tKV_w(kv_wrap, dextents<int32_t, 2>(D, KC_DIR),
                                                                        array<int32_t, 2>({1, D}));
    const long kfirst = RING ? 0L : first;
    device half* kb = static_cast<device half*>(a.p[3]) + ulong(kfirst) * nkv * D;
    device half* vb = static_cast<device half*>(a.p[4]) + ulong(kfirst) * nkv * D;
    const int nkeys = RING ? ring : int(start + rows - kfirst);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(kb + kh * D, dextents<int32_t, 2>(D, nkeys),
                                                              array<int32_t, 2>({1, nkv * D}));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tV(vb + kh * D, dextents<int32_t, 2>(D, nkeys),
                                                              array<int32_t, 2>({1, nkv * D}));
    auto tPh = tP.template slice<32, QB>(0, 0);
    auto rv = tV.slice(0, 0);
    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>;
    using VType = __tensor_ops_detail::__remove_addrspace_t<decltype(rv)>;
    auto acc = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    auto tot = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i)
        if (tot.is_valid_element(i)) tot[i] = 0.0f;
    const int d0 = sg * 64;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr int TPR = NTH / QB, KPT = KC_DIR / TPR;
    const int st = tid / TPR, sj = tid % TPR, sk1 = sj * KPT;
    const long sown = start + t0 + st, slo = window > 0 ? max(0L, sown - window + 1) : 0;
    const float ssink = st < n ? sink[st] : 0.0f, sscale = a.f[0];
    threadgroup const float4* srs4 = reinterpret_cast<threadgroup const float4*>(rs + st * NR);
    const float4 rs0 = st < n ? srs4[0] : float4(0.0f), rs1 = st < n ? srs4[1] : float4(0.0f),
                 rs2 = st < n ? srs4[2] : float4(0.0f), rs3 = st < n ? srs4[3] : float4(0.0f);
    for (long c0 = first; c0 <= last; c0 += KC_DIR) {
        const int nc = int(min(long(KC_DIR), last - c0 + 1));
        const long cell0 = RING ? (c0 % ring) : 0L;
        const bool contiguous = !RING || (cell0 + KC_DIR <= ring);
        const int at = RING ? int(cell0) : int(c0 - kfirst);
        if (!contiguous) {
            for (int it = int(tid); it < KC_DIR * (D / 4); it += NTH) {
                const int c = it >> 5, d = (it & 31) * 4;
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(kv_wrap + it * 4);
                if (c < nc) {
                    const long cell = (c0 + long(c)) % ring;
                    *dst = *reinterpret_cast<device const half4*>(kb + (ulong(cell) * nkv + kh) * D + d);
                } else {
                    *dst = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        {
            auto rk = tK.slice(d0, contiguous ? at : 0);
            auto tA = tQ.template slice<32, QB>(d0, 0);
            using AType = __tensor_ops_detail::__remove_addrspace_t<decltype(tA)>;
            using KType = __tensor_ops_detail::__remove_addrspace_t<decltype(rk)>;
            auto s = opS.template get_destination_cooperative_tensor<AType, KType, float>();
            for (uint16_t i = 0; i < s.get_capacity(); ++i)
                if (s.is_valid_element(i)) s[i] = 0.0f;
            for (int k0 = d0; k0 < d0 + 64; k0 += 32) {
                tA = tQ.template slice<32, QB>(k0, 0);
                if (contiguous) {
                    auto rk_dev = tK.slice(k0, at);
                    opS.run(tA, rk_dev, s);
                } else {
                    auto rk_tg = tKV_w.slice(k0, 0);
                    opS.run(tA, rk_tg, s);
                }
            }
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp[sg], dextents<int32_t, 2>(KC_DIR, QB));
            s.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            int c1 = 0, c2 = 0;
            float m0 = 0.0f, m = 0.0f;
            if (st < n) {
                c1 = int(clamp(slo - c0, 0L, long(nc)));
                c2 = int(clamp(sown - c0 + 1, 0L, long(nc)));
                m0 = mrun[st];
                m = m0;
                const int lo_c = max(c1, sk1), hi_c = min(c2, sk1 + KPT);
                float vreg[KPT];
                const bool any_rel = sown - (c0 + hi_c - 1) < extent;
                for (int c = lo_c; c < hi_c; ++c) {
                    float v = (sp[0][st * KC_DIR + c] + sp[1][st * KC_DIR + c]) * sscale - ssink;
                    if (any_rel) {
                        const long dist = sown - (c0 + c);
                        if (dist < extent) {
                            device const float4* r4 = reinterpret_cast<device const float4*>(rel + ulong(dist) * NR);
                            const float4 b0 = r4[0], b1 = r4[1], b2 = r4[2], b3 = r4[3];
                            v += rs0.x * b0.x; v += rs0.y * b0.y; v += rs0.z * b0.z; v += rs0.w * b0.w;
                            v += rs1.x * b1.x; v += rs1.y * b1.y; v += rs1.z * b1.z; v += rs1.w * b1.w;
                            v += rs2.x * b2.x; v += rs2.y * b2.y; v += rs2.z * b2.z; v += rs2.w * b2.w;
                            v += rs3.x * b3.x; v += rs3.y * b3.y; v += rs3.z * b3.z; v += rs3.w * b3.w;
                        }
                    }
                    vreg[c - sk1] = v;
                    m = max(m, v);
                }
                for (int o = 1; o < TPR; o <<= 1) m = max(m, simd_shuffle_xor(m, ushort(o)));
                for (int c = sk1; c < sk1 + KPT; ++c) {
                    const float e = c >= c1 && c < c2 ? exp(vreg[c - sk1] - m) : 0.0f;
                    sp[0][st * KC_DIR + c] = e;
                    p[st * KC_DIR + c] = half(e);
                }
            } else {
                for (int c = sk1; c < sk1 + KPT; ++c) p[st * KC_DIR + c] = half(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (sj == 0) {
                if (st < n) {
                    const float f = exp(m0 - m);
                    float l = lsum[st] * f;
                    for (int c = c1; c < c2; ++c) l += sp[0][st * KC_DIR + c];
                    mrun[st] = m;
                    lsum[st] = l;
                    fac[st] = f;
                } else {
                    fac[st] = 0.0f;
                }
            }
        }
        if (!contiguous) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int it = int(tid); it < KC_DIR * (D / 4); it += NTH) {
                const int c = it >> 5, d = (it & 31) * 4;
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(kv_wrap + it * 4);
                if (c < nc) {
                    const long cell = (c0 + long(c)) % ring;
                    *dst = *reinterpret_cast<device const half4*>(vb + (ulong(cell) * nkv + kh) * D + d);
                } else {
                    *dst = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (int k0 = 0; k0 < KC_DIR; k0 += 32) {
            tPh = tP.template slice<32, QB>(k0, 0);
            if (contiguous) {
                auto rv_dev = tV.slice(d0, at + k0);
                opO.run(tPh, rv_dev, acc);
            } else {
                auto rv_tg = tKV_w.slice(d0, k0);
                opO.run(tPh, rv_tg, acc);
            }
        }
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) tot[i] = fma(tot[i], fac[acc.get_multidimensional_index(i)[1]], acc[i]);
        if (!contiguous) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* out = static_cast<device float*>(a.p[7]);
    device const float* gate = static_cast<device const float*>(a.p[6]);
    for (uint16_t i = 0; i < tot.get_capacity(); ++i)
        if (tot.is_valid_element(i)) {
            const auto ix = tot.get_multidimensional_index(i);
            const int t = ix[1];
            if (t < n) {
                const ulong o = (ulong(t0 + t) * heads + h) * D + d0 + ix[0];
                float y = tot[i] / lsum[t];
                if (gate) y *= 1.0f / (1.0f + exp(-gate[o]));
                out[o] = y;
            }
        }
}
template [[host_name("ink_flash_128_direct")]] kernel decltype(ink_flash_128_direct_t<false>) ink_flash_128_direct_t<false>;
template [[host_name("ink_flash_128_direct_ring")]] kernel decltype(ink_flash_128_direct_t<true>) ink_flash_128_direct_t<true>;
