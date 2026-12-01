// tools/vision/own/vit_metal_mpp.metal - the vision tower's products on the Metal 4 tensor ops (MetalPerformancePrimitives matmul2d): 16-bit operands
// read in place with their row strides, float32 accumulation.  The same contract as vk_gemm in vit_metal.metal (Y[z][r][o] = sum_k X[z][r][k] W[z](o, k)),
// chosen at start only where it compiles and a self-test against vk_gemm passes (vit_metal.mm).  The pattern follows metal/src/engine/msl/ds4_vision_mpp.metal.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct GemmArgs { uint rows, in, out, ldx, ldw, ldy; ulong sx, sw, sy; };

// TI: the operands' type (half or bfloat).  WN: W is [in][out] (o contiguous), else [out][in].  TO: Y's type (float or half).
template <int TM, int TN, int SG, typename TI, bool WN, typename TO>
kernel void vm_gemm(device const TI* X0 [[buffer(0)]], device const TI* W0 [[buffer(1)]], device TO* Y0 [[buffer(2)]], constant GemmArgs& a [[buffer(15)]],
                    uint3 tg [[threadgroup_position_in_grid]]) {
    using E2 = dextents<int32_t, 2>;
    const int M = int(a.rows), N = int(a.out), K = int(a.in);
    device TI* X = (device TI*) (X0 + a.sx * tg.z);
    device TI* W = (device TI*) (W0 + a.sw * tg.z);
    device TO* Y = Y0 + a.sy * tg.z;
    tensor<device TI, E2, tensor_inline> tA(X, E2(K, M), array<int32_t, 2>{1, int(a.ldx)});
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, !WN, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, int(tg.y) * TM);
    tensor<device TO, E2, tensor_inline> tY(Y, E2(N, M), array<int32_t, 2>{1, int(a.ldy)});
    auto mY = tY.slice(int(tg.x) * TN, int(tg.y) * TM);
    if (WN) {
        tensor<device TI, E2, tensor_inline> tB(W, E2(N, K), array<int32_t, 2>{1, int(a.ldw)});
        auto mB = tB.slice(int(tg.x) * TN, 0);
        op.run(mA, mB, mY);
    } else {
        tensor<device TI, E2, tensor_inline> tB(W, E2(K, N), array<int32_t, 2>{1, int(a.ldw)});
        auto mB = tB.slice(0, int(tg.x) * TN);
        op.run(mA, mB, mY);
    }
}

// weight products (16-bit X and W, float32 Y), 128 or 64 rows a group
template [[host_name("vm_gemm_f16_128")]] kernel decltype(vm_gemm<128, 64, 4, half, false, float>) vm_gemm<128, 64, 4, half, false, float>;
template [[host_name("vm_gemm_f16_64")]] kernel decltype(vm_gemm<64, 64, 4, half, false, float>) vm_gemm<64, 64, 4, half, false, float>;
template [[host_name("vm_gemm_bf16_128")]] kernel decltype(vm_gemm<128, 64, 4, bfloat, false, float>) vm_gemm<128, 64, 4, bfloat, false, float>;
template [[host_name("vm_gemm_bf16_64")]] kernel decltype(vm_gemm<64, 64, 4, bfloat, false, float>) vm_gemm<64, 64, 4, bfloat, false, float>;
// Gemma 4's attention scores from float32 q and k (float32 out)
template [[host_name("vm_gemm_f32_64")]] kernel decltype(vm_gemm<64, 64, 4, float, false, float>) vm_gemm<64, 64, 4, float, false, float>;
// attention: S = Q K^T (F16 out) and context = P V (V o-contiguous, float32 out)
template [[host_name("vm_gemm_s")]] kernel decltype(vm_gemm<64, 64, 4, half, false, half>) vm_gemm<64, 64, 4, half, false, half>;
template [[host_name("vm_gemm_pv")]] kernel decltype(vm_gemm<64, 64, 4, half, true, float>) vm_gemm<64, 64, 4, half, true, float>;

struct ViTFlashArgs { int N, D, H, HD; };
constant constexpr int kVitQB = 16, kVitKC = 64;

// Fused ViT attention on Metal 4 matrix units (online softmax in float32, no score matrix in memory).
// Q, K, V: [N][D] half where D = H * HD (q already carries 1/sqrt(HD) if scaled); out: [N][D] float.
// 4 simdgroups share L1/L2 K/V reads across 64 query rows when HDP == 64 (zero cross-SG barriers).
kernel void vm_flash_attn_64(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]],
                             device const half* V [[buffer(2)]], device float* out [[buffer(3)]],
                             constant ViTFlashArgs& a [[buffer(15)]], uint2 tg [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NSG = 4;
    threadgroup half qs[NSG][kVitQB * 64];
    threadgroup union { float f[kVitQB * kVitKC]; half h[kVitQB * kVitKC]; } sp[NSG];
    threadgroup float fac[NSG][kVitQB], lsum[NSG][kVitQB], mrun[NSG][kVitQB];

    const int h = int(tg.y), t0 = int(tg.x) * (NSG * kVitQB) + int(sg) * kVitQB;
    const int n = min(kVitQB, max(0, a.N - t0));
    const ushort sid = tid & 31;

    for (int i = sid; i < kVitQB * 64; i += 32) {
        const int r = i / 64, d = i % 64;
        qs[sg][i] = (r < n && d < a.HD) ? Q[(ulong(t0 + r) * a.D) + h * a.HD + d] : half(0.0h);
    }
    if (sid < kVitQB) { mrun[sg][sid] = -INFINITY; lsum[sg][sid] = 0.0f; }

    constexpr auto dS = matmul2d_descriptor(kVitQB, kVitKC, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dO = matmul2d_descriptor(kVitQB, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(qs[sg], dextents<int32_t, 2>(64, kVitQB));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(sp[sg].h, dextents<int32_t, 2>(kVitKC, kVitQB));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK((device half*) (K + h * a.HD), dextents<int32_t, 2>(a.HD, a.N), array<int32_t, 2>({1, a.D}));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tV((device half*) (V + h * a.HD), dextents<int32_t, 2>(a.HD, a.N), array<int32_t, 2>({1, a.D}));

    auto tPh = tP.template slice<32, kVitQB>(0, 0);
    auto rv = tV.slice(0, 0);
    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>;
    using VType = __tensor_ops_detail::__remove_addrspace_t<decltype(rv)>;
    auto acc = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    auto tot = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) if (tot.is_valid_element(i)) tot[i] = 0.0f;

    simdgroup_barrier(mem_flags::mem_threadgroup);

    const int r = int(sid) >> 1, j = int(sid) & 1, k1 = j * 32;
    for (int c0 = 0; c0 < a.N; c0 += kVitKC) {
        const int nc = min(kVitKC, a.N - c0);
        {
            auto rk = tK.slice(0, c0);
            auto tA = tQ.template slice<32, kVitQB>(0, 0);
            using AType = __tensor_ops_detail::__remove_addrspace_t<decltype(tA)>;
            using KType = __tensor_ops_detail::__remove_addrspace_t<decltype(rk)>;
            auto s = opS.template get_destination_cooperative_tensor<AType, KType, float>();
            for (uint16_t i = 0; i < s.get_capacity(); ++i) if (s.is_valid_element(i)) s[i] = 0.0f;
            for (int k0 = 0; k0 < min(64, a.HD); k0 += 32) {
                tA = tQ.template slice<32, kVitQB>(k0, 0);
                rk = tK.slice(k0, c0);
                opS.run(tA, rk, s);
            }
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp[sg].f, dextents<int32_t, 2>(kVitKC, kVitQB));
            s.store(tS);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float vals[32];
        for (int c = 0; c < 32; ++c) vals[c] = sp[sg].f[r * kVitKC + k1 + c];
        float m0 = mrun[sg][r], m = m0;
        if (r < n) {
            for (int c = 0; c < 32; ++c)
                if (k1 + c < nc) m = max(m, vals[c]);
            m = max(m, simd_shuffle_xor(m, 1));
        }
        float l_part = 0.0f;
        half p_vals[32];
        for (int c = 0; c < 32; ++c) {
            const float e = (r < n && k1 + c < nc) ? exp(vals[c] - m) : 0.0f;
            l_part += e;
            p_vals[c] = half(e);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = 0; c < 32; ++c) sp[sg].h[r * kVitKC + k1 + c] = p_vals[c];
        const float l_row = l_part + simd_shuffle_xor(l_part, 1);
        if (j == 0) {
            if (r < n) {
                const float f = m == -INFINITY ? 1.0f : exp(m0 - m);
                lsum[sg][r] = lsum[sg][r] * f + l_row;
                mrun[sg][r] = m;
                fac[sg][r] = f;
            } else {
                fac[sg][r] = 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (int k0 = 0; k0 < nc; k0 += 32) {
            tPh = tP.template slice<32, kVitQB>(k0, 0);
            rv = tV.slice(0, c0 + k0);
            opO.run(tPh, rv, acc);
        }
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) tot[i] = fma(tot[i], fac[sg][acc.get_multidimensional_index(i)[1]], acc[i]);
    }
    for (uint16_t i = 0; i < tot.get_capacity(); ++i)
        if (tot.is_valid_element(i)) {
            const auto ix = tot.get_multidimensional_index(i);
            const int rr = ix[1], dd = ix[0];
            if (rr < n && dd < a.HD) out[ulong(t0 + rr) * a.D + h * a.HD + dd] = tot[i] / lsum[sg][rr];
        }
}

template <int HDP>
kernel void vm_flash_attn(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]],
                          device const half* V [[buffer(2)]], device float* out [[buffer(3)]],
                          constant ViTFlashArgs& a [[buffer(15)]], uint2 tg [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NSG = HDP / 64, NTH = NSG * 32;
    threadgroup half qs[kVitQB * HDP];
    threadgroup float sp[NSG][kVitQB * kVitKC];
    threadgroup half p[kVitQB * kVitKC];
    threadgroup float fac[kVitQB], lsum[kVitQB], mrun[kVitQB];

    const int h = int(tg.y), t0 = int(tg.x) * kVitQB, n = min(kVitQB, a.N - t0);
    if (n <= 0) return;

    for (int i = tid; i < kVitQB * HDP; i += NTH) {
        const int r = i / HDP, d = i % HDP;
        qs[i] = (r < n && d < a.HD) ? Q[(ulong(t0 + r) * a.D) + h * a.HD + d] : half(0.0h);
    }
    if (tid < kVitQB) { mrun[tid] = -INFINITY; lsum[tid] = 0.0f; }

    constexpr auto dS = matmul2d_descriptor(kVitQB, kVitKC, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dO = matmul2d_descriptor(kVitQB, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(qs, dextents<int32_t, 2>(HDP, kVitQB));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(kVitKC, kVitQB));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK((device half*) (K + h * a.HD), dextents<int32_t, 2>(a.HD, a.N), array<int32_t, 2>({1, a.D}));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tV((device half*) (V + h * a.HD), dextents<int32_t, 2>(a.HD, a.N), array<int32_t, 2>({1, a.D}));

    auto tPh = tP.template slice<32, kVitQB>(0, 0);
    auto rv = tV.slice(0, 0);
    using PType = __tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>;
    using VType = __tensor_ops_detail::__remove_addrspace_t<decltype(rv)>;
    auto acc = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    auto tot = opO.template get_destination_cooperative_tensor<PType, VType, float>();
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) if (tot.is_valid_element(i)) tot[i] = 0.0f;

    const int d0 = int(sg) * 64;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int c0 = 0; c0 < a.N; c0 += kVitKC) {
        const int nc = min(kVitKC, a.N - c0);
        {
            auto rk = tK.slice(d0, c0);
            auto tA = tQ.template slice<32, kVitQB>(d0, 0);
            using AType = __tensor_ops_detail::__remove_addrspace_t<decltype(tA)>;
            using KType = __tensor_ops_detail::__remove_addrspace_t<decltype(rk)>;
            auto s = opS.template get_destination_cooperative_tensor<AType, KType, float>();
            for (uint16_t i = 0; i < s.get_capacity(); ++i) if (s.is_valid_element(i)) s[i] = 0.0f;
            for (int k0 = d0; k0 < min(d0 + 64, a.HD); k0 += 32) {
                tA = tQ.template slice<32, kVitQB>(k0, 0);
                rk = tK.slice(k0, c0);
                opS.run(tA, rk, s);
            }
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp[sg], dextents<int32_t, 2>(kVitKC, kVitQB));
            s.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            constexpr int TPR = NTH / kVitQB, KPT = kVitKC / TPR;
            const int r = int(tid) / TPR, j = int(tid) % TPR, k1 = j * KPT;
            float m0 = 0.0f, m = 0.0f;
            if (r < n) {
                m0 = mrun[r];
                m = m0;
                for (int c = k1; c < min(nc, k1 + KPT); ++c) {
                    float v = 0.0f;
                    for (int g = 0; g < NSG; ++g) v += sp[g][r * kVitKC + c];
                    sp[0][r * kVitKC + c] = v;
                    m = max(m, v);
                }
                for (int o = 1; o < TPR; o <<= 1) m = max(m, simd_shuffle_xor(m, ushort(o)));
                for (int c = k1; c < k1 + KPT; ++c) {
                    const float e = c < nc ? exp(sp[0][r * kVitKC + c] - m) : 0.0f;
                    sp[0][r * kVitKC + c] = e;
                    p[r * kVitKC + c] = half(e);
                }
            } else {
                for (int c = k1; c < k1 + KPT; ++c) p[r * kVitKC + c] = half(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (j == 0) {
                if (r < n) {
                    const float f = m == -INFINITY ? 1.0f : exp(m0 - m);
                    float l = lsum[r] * f;
                    for (int c = 0; c < nc; ++c) l += sp[0][r * kVitKC + c];
                    mrun[r] = m; lsum[r] = l; fac[r] = f;
                } else fac[r] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (int k0 = 0; k0 < nc; k0 += 32) {
            tPh = tP.template slice<32, kVitQB>(k0, 0);
            rv = tV.slice(d0, c0 + k0);
            opO.run(tPh, rv, acc);
        }
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) tot[i] = fma(tot[i], fac[acc.get_multidimensional_index(i)[1]], acc[i]);
    }
    for (uint16_t i = 0; i < tot.get_capacity(); ++i)
        if (tot.is_valid_element(i)) {
            const auto ix = tot.get_multidimensional_index(i);
            const int r = ix[1], d = d0 + ix[0];
            if (r < n && d < a.HD) out[ulong(t0 + r) * a.D + h * a.HD + d] = tot[i] / lsum[r];
        }
}
template [[host_name("vm_flash_attn_128")]] kernel decltype(vm_flash_attn<128>) vm_flash_attn<128>;
