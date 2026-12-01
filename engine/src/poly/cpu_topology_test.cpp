#include "strata/poly/cpu_topology.hpp"

#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

using namespace strata::poly;

namespace {

int failed = 0;
#define CHECK(x)                                                                             \
    do {                                                                                     \
        if (!(x)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);                \
            ++failed;                                                                        \
        }                                                                                    \
    } while (0)

void test_synthetic_hybrid_and_uniform_topologies() {
    // 8P/16T + 12E (28 logical CPUs) -> 13 threads (matches optimal P-core sweet spot without E-core barrier lag).
    std::vector<CpuCoreDesc> h14700;
    for (int i = 0; i < 8; ++i) h14700.push_back({1, 2, true});
    for (int i = 0; i < 12; ++i) h14700.push_back({0, 1, false});
    const CpuTopologySummary s1 = summarize_cpu_topology(h14700);
    CHECK(s1.is_hybrid);
    CHECK(s1.total_logical == 28);
    CHECK(s1.p_cores == 8 && s1.p_threads == 16);
    CHECK(s1.e_cores == 12 && s1.e_threads == 12);
    CHECK(recommend_poly_threads(s1) == 13);

    // 8P/8T + 12E (20 logical CPUs, no P-SMT) -> min(14, 13) = 13.
    std::vector<CpuCoreDesc> u265;
    for (int i = 0; i < 8; ++i) u265.push_back({1, 1, false});
    for (int i = 0; i < 12; ++i) u265.push_back({0, 1, false});
    const CpuTopologySummary s2 = summarize_cpu_topology(u265);
    CHECK(s2.is_hybrid);
    CHECK(s2.total_logical == 20);
    CHECK(recommend_poly_threads(s2) == 13);

    // 8P/16T + 16E (32 logical CPUs) -> min(22, 15) = 15.
    std::vector<CpuCoreDesc> h14900;
    for (int i = 0; i < 8; ++i) h14900.push_back({1, 2, true});
    for (int i = 0; i < 16; ++i) h14900.push_back({0, 1, false});
    const CpuTopologySummary s3 = summarize_cpu_topology(h14900);
    CHECK(recommend_poly_threads(s3) == 15);

    // 8P/16T + 8E (24 logical CPUs, e_cores <= p_cores) -> min(17, 16) = 16.
    std::vector<CpuCoreDesc> h13700;
    for (int i = 0; i < 8; ++i) h13700.push_back({1, 2, true});
    for (int i = 0; i < 8; ++i) h13700.push_back({0, 1, false});
    const CpuTopologySummary s4 = summarize_cpu_topology(h13700);
    CHECK(recommend_poly_threads(s4) == 16);

    // 3-tier hybrid (P=2, E=1, LP-E=0): only max efficiency class counts as P-cores.
    std::vector<CpuCoreDesc> three_tier;
    for (int i = 0; i < 6; ++i) three_tier.push_back({2, 2, true});
    for (int i = 0; i < 8; ++i) three_tier.push_back({1, 1, false});
    for (int i = 0; i < 2; ++i) three_tier.push_back({0, 1, false});
    const CpuTopologySummary s5 = summarize_cpu_topology(three_tier);
    CHECK(s5.is_hybrid);
    CHECK(s5.p_cores == 6 && s5.p_threads == 12);
    CHECK(s5.e_cores == 10 && s5.e_threads == 10);
    CHECK(recommend_poly_threads(s5) == 10);

    // Uniform 16C/32T CPU -> !is_hybrid, 70% rule = 22.
    std::vector<CpuCoreDesc> uniform32(16, CpuCoreDesc{0, 2, true});
    const CpuTopologySummary su = summarize_cpu_topology(uniform32);
    CHECK(!su.is_hybrid);
    CHECK(su.p_cores == 16 && su.e_cores == 0);
    CHECK(recommend_poly_threads(su) == 22);

    // Quota override always wins.
    CHECK(recommend_poly_threads(s1, true, 12) == 12);
    // Empty topology falls back safely to 1.
    CHECK(recommend_poly_threads(CpuTopologySummary{}) == 1);
}

#if defined(_WIN32)
void append_core_record(std::vector<uint8_t>& buf, uint8_t eff_class, uint8_t flags,
                        const std::vector<std::pair<WORD, KAFFINITY>>& groups) {
    const size_t proc_off = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor);
    const size_t gm_off = proc_off + offsetof(PROCESSOR_RELATIONSHIP, GroupMask);
    const size_t rec_size = gm_off + groups.size() * sizeof(GROUP_AFFINITY);
    const size_t base = buf.size();
    buf.resize(base + rec_size, 0);
    auto* info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + base);
    info->Relationship = RelationProcessorCore;
    info->Size = (DWORD) rec_size;
    info->Processor.Flags = flags;
    info->Processor.EfficiencyClass = eff_class;
    info->Processor.GroupCount = (WORD) groups.size();
    for (size_t i = 0; i < groups.size(); ++i) {
        info->Processor.GroupMask[i].Group = groups[i].first;
        info->Processor.GroupMask[i].Mask = groups[i].second;
    }
}

void test_win32_parser_and_priority() {
    std::vector<uint8_t> buf;
    for (int i = 0; i < 8; ++i) {
        const KAFFINITY mask = (KAFFINITY) (0x3ULL << (i * 2));
        append_core_record(buf, 1, LTP_PC_SMT, {{0, mask}});
    }
    for (int i = 0; i < 12; ++i) {
        const KAFFINITY mask = (KAFFINITY) (1ULL << (16 + i));
        append_core_record(buf, 0, 0, {{0, mask}});
    }
    const CpuTopologySummary parsed = parse_win32_processor_info_ex(buf.data(), buf.size(), 0);
    CHECK(parsed.is_hybrid && parsed.total_logical == 28);
    CHECK(parsed.p_cores == 8 && parsed.p_threads == 16);
    CHECK(parsed.e_cores == 12 && parsed.e_threads == 12);
    CHECK(recommend_poly_threads(parsed) == 13);

    // Single-group process affinity mask restricting to first 8 P-core CPUs (bits 0..15).
    const CpuTopologySummary clamped = parse_win32_processor_info_ex(buf.data(), buf.size(), 0xFFFFULL);
    CHECK(!clamped.is_hybrid);
    CHECK(clamped.total_logical == 16 && clamped.p_cores == 8);

    // Malformed / truncated buffers must not crash or over-read.
    uint8_t zero_size[16] = {};
    CHECK(parse_win32_processor_info_ex(zero_size, sizeof(zero_size)).total_logical == 0);
    CHECK(parse_win32_processor_info_ex(buf.data(), 4).total_logical == 0);

    // Live Windows topology check.
    const CpuTopologySummary live = detect_win32_cpu_topology();
    CHECK(live.total_logical >= 1);
    CHECK(live.p_cores >= 1);
    CHECK(recommend_poly_threads(live) >= 1 && recommend_poly_threads(live) <= live.total_logical);

    // Verify lower_background_thread_priority() sets THREAD_PRIORITY_BELOW_NORMAL on worker thread.
    int got_prio = THREAD_PRIORITY_ERROR_RETURN;
    std::thread th([&] {
        lower_background_thread_priority();
        got_prio = GetThreadPriority(GetCurrentThread());
    });
    th.join();
    CHECK(got_prio == THREAD_PRIORITY_BELOW_NORMAL);
}
#endif

}  // namespace

int main() {
    test_synthetic_hybrid_and_uniform_topologies();
#if defined(_WIN32)
    test_win32_parser_and_priority();
#endif
    if (failed) {
        std::fprintf(stderr, "poly_cpu_topology_test: %d failed\n", failed);
        return 1;
    }
    std::printf("poly_cpu_topology_test: ok\n");
    return 0;
}
