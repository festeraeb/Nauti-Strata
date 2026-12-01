// metal/include/strata/gpu/metal.hpp - what the Metal kernel library needs beyond include/strata/gpu/runtime.hpp.
//
// The host code never includes this: it sees only runtime.hpp and the strata::kernels::* headers.  The Metal
// implementations of those kernel headers (metal/src/kernels/*) turn their `void* stream` into a gpu::Stream and call
// dispatch(): encoded now, or recorded when the stream is being captured (the Metal "graph").
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

#include "strata/gpu/runtime.hpp"

namespace MTL {
class Device;
class ComputePipelineState;
}  // namespace MTL

namespace strata::gpu::metal {

MTL::Device* device();
void set_optimize(bool enabled);
bool optimize();
/// Submit pending commands without a host wait; graph capture records the boundary.
Error submit(Stream s);
/// Dispatches between parallel_begin() and parallel_end() have no data dependencies on each other and may run
/// concurrently without intervening memory barriers (recorded by graph capture).
Error parallel_begin(Stream s);
Error parallel_end(Stream s);
struct ParallelScope {
    Stream s = nullptr;
    bool active = false;
    explicit ParallelScope(Stream st, bool on = true) : s(st), active(on) {
        if (active) parallel_begin(s);
    }
    ~ParallelScope() {
        if (active) parallel_end(s);
    }
    ParallelScope(const ParallelScope&) = delete;
    ParallelScope& operator=(const ParallelScope&) = delete;
};
void set_scoped_residency(bool enabled);
#if defined(STRATA_METAL_TESTING)
namespace testing {
void fail_next_completion();
void fail_allocation_after(int count);
size_t allocated_bytes();
size_t last_residency_bytes();
}
#endif
/// Access mode for a buffer pointer passed in Resources.
enum class Access : uint8_t { RW = 0, R = 1, W = 2 };

/// Explicit direct buffers and optional pointer-table dependencies; no argument scanning.
struct Resources {
    const void* const* pointers = nullptr;
    size_t count = 0;
    bool complete = false;
    const void* indirect_table = nullptr;
    const Access* modes = nullptr;      // optional per-pointer access mode (defaults to RW)
    const size_t* sizes = nullptr;      // optional per-pointer byte span (0 => [offset, alloc->bytes))
    bool indirect_readonly = true;      // pointer-table targets are read-only by default (weight tables)
};
Error register_indirect(const void* table, const void* const* pointers, size_t count);


/// Compile MSL source at run time (the Command Line Tools have no offline `metal` compiler) and return the pipeline
/// of `function`.  Cached by (source name, function name); nullptr and `err` on failure.
MTL::ComputePipelineState* pipeline(const char* source_name, const char* source, const char* function, std::string& err);
uint32_t max_threads(MTL::ComputePipelineState* p);

struct Grid {
    uint32_t x = 1, y = 1, z = 1;
};

/// One compute dispatch: `args` (<= 4 KiB, copied now, as a CUDA kernel's arguments are at launch/capture) is bound at
/// buffer index 0; the kernel reads its device pointers (gpuAddress values) from it.  `threadgroups` x `threads`
/// like a CUDA <<<grid, block, shared>>>.  Dispatches on one stream are ordered (each one sees the previous one's
/// writes), as kernels on one CUDA stream are.
Error dispatch(Stream s, MTL::ComputePipelineState* p, const void* args, size_t arg_bytes, Grid threadgroups, Grid threads,
               size_t threadgroup_bytes = 0, Resources resources = {});

/// Counters for tests and the dispatch-cost budget.
struct Stats {
    uint64_t dispatches = 0, command_buffers = 0, blits = 0, host_syncs = 0;
};
Stats stats();

/// Opt-in fine-grained profiling (gated by STRATA_METAL_PROF=1|2 and STRATA_METAL_PROF_JSON).
enum class ProfCat : uint8_t {
    GemmPrefill = 0,
    GemvDecode,
    Quantize,
    KvCopy,
    Attention,
    GdnScan,
    GdnOther,
    ConvMix,
    NormElem,
    DraftDs,
    Other,
    Count
};

struct ProfHint {
    ProfCat cat = ProfCat::Other;
    uint64_t bytes = 0;
    uint64_t flops = 0;
};

int prof_level();
void prof_push_hint(ProfHint h);
void prof_reset();
void prof_report(FILE* out = nullptr);

}  // namespace strata::gpu::metal
