// src/platform/memory.cpp - see include/strata/platform/memory.hpp.
#include "strata/platform/memory.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <dxgi1_4.h>
#include <cstring>
#include <mutex>
#else
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::platform {

#if defined(_WIN32)
namespace {

bool raise_working_set_with_backoff(HANDLE self, uint64_t bytes, std::string& note_out) {
    SIZE_T min_ws = 0, max_ws = 0;
    DWORD flags = 0;
    if (!GetProcessWorkingSetSizeEx(self, &min_ws, &max_ws, &flags)) {
        note_out = "GetProcessWorkingSetSizeEx failed (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    // Locked pages count against the minimum working set, so raise it once for the requested bytes plus a margin.
    // Back off the margin gracefully under tight commit/WS quotas before falling back to best-effort VirtualLock.
    const SIZE_T margins[] = {(SIZE_T) 512 << 20, (SIZE_T) 128 << 20, (SIZE_T) 16 << 20};
    DWORD last_err = 0;
    SIZE_T last_min = 0;
    for (const SIZE_T margin : margins) {
        const SIZE_T new_min = min_ws + (SIZE_T) bytes + margin;
        const SIZE_T new_max = max_ws > new_min + margin ? max_ws : new_min + margin;
        if (SetProcessWorkingSetSizeEx(self, new_min, new_max,
                                       QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)) {
            return true;
        }
        last_err = GetLastError();
        last_min = new_min;
    }
    note_out = "SetProcessWorkingSetSizeEx(" + std::to_string((unsigned long long) (last_min >> 20)) +
               " MiB) failed (error " + std::to_string(last_err) + "), trying best-effort VirtualLock";
    return false;
}

bool lock_region_chunked(uint8_t* base, uint64_t bytes, uint64_t total_bytes, LockResult& r,
                         const std::string& ws_note) {
    constexpr uint64_t kChunk = 64ull << 20;
    constexpr uint64_t kFallbackChunk = 4ull << 20;
    for (uint64_t off = 0; off < bytes;) {
        const uint64_t n = bytes - off < kChunk ? bytes - off : kChunk;
        if (VirtualLock(base + off, (SIZE_T) n)) {
            r.locked_bytes += n;
            off += n;
            continue;
        }
        // Retry remaining bytes at finer 4 MiB granularity on first failure to retain partial headroom.
        for (uint64_t sub = off; sub < bytes;) {
            const uint64_t sn = bytes - sub < kFallbackChunk ? bytes - sub : kFallbackChunk;
            if (!VirtualLock(base + sub, (SIZE_T) sn)) {
                const DWORD err = GetLastError();
                r.note = "VirtualLock stopped after " + std::to_string((unsigned long long) (r.locked_bytes >> 20)) +
                         " of " + std::to_string((unsigned long long) (total_bytes >> 20)) + " MiB (error " +
                         std::to_string(err) + ")";
                if (!ws_note.empty()) r.note += "; " + ws_note;
                r.ok = r.locked_bytes > 0;
                return false;
            }
            r.locked_bytes += sn;
            sub += sn;
        }
        break;
    }
    return true;
}

}  // namespace

LockResult lock_resident(void* p, uint64_t bytes) {
    LockResult r;
    if (p == nullptr || bytes == 0) { r.note = "nothing to lock"; return r; }
    std::string ws_note;
    raise_working_set_with_backoff(GetCurrentProcess(), bytes, ws_note);
    if (!lock_region_chunked((uint8_t*) p, bytes, bytes, r, ws_note)) return r;
    r.ok = true;
    r.note = "locked " + std::to_string((unsigned long long) (bytes >> 20)) + " MiB via working-set minimum + VirtualLock";
    if (!ws_note.empty()) r.note += " (" + ws_note + ")";
    return r;
}

LockResult lock_resident_ranges(const std::vector<std::pair<void*, uint64_t>>& regions) {
    LockResult r;
    uint64_t total = 0;
    size_t valid_regions = 0;
    for (const auto& g : regions) {
        if (g.first == nullptr || g.second == 0) continue;
        total += g.second;
        ++valid_regions;
    }
    if (total == 0) { r.note = "nothing to lock"; return r; }
    std::string ws_note;
    raise_working_set_with_backoff(GetCurrentProcess(), total, ws_note);
    for (const auto& g : regions) {
        if (g.first == nullptr || g.second == 0) continue;
        if (!lock_region_chunked((uint8_t*) g.first, g.second, total, r, ws_note)) return r;
    }
    r.ok = r.locked_bytes > 0;
    r.note = "locked " + std::to_string((unsigned long long) (total >> 20)) + " MiB in " +
             std::to_string(valid_regions) + " regions via working-set minimum + VirtualLock";
    if (!ws_note.empty()) r.note += " (" + ws_note + ")";
    return r;
}

void unlock_resident(void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0) return;
    const uint64_t chunk = 64ull << 20;
    for (uint64_t off = 0; off < bytes; off += chunk)
        VirtualUnlock((uint8_t*) p + off, (SIZE_T) (bytes - off < chunk ? bytes - off : chunk));
}

namespace {

struct DxgiAdapterEntry {
    uint8_t luid[8] = {};
    IDXGIAdapter3* adapter = nullptr;
};

struct DxgiCache {
    std::mutex mu;
    HMODULE dxgi = nullptr;
    IDXGIFactory1* factory = nullptr;
    std::vector<DxgiAdapterEntry> adapters;

    void clear_adapters_locked() {
        for (DxgiAdapterEntry& e : adapters) {
            if (e.adapter != nullptr) e.adapter->Release();
        }
        adapters.clear();
        if (factory != nullptr) {
            factory->Release();
            factory = nullptr;
        }
    }

    bool ensure_factory_locked(std::string& why) {
        if (factory != nullptr && !factory->IsCurrent()) {
            clear_adapters_locked();
        }
        if (factory != nullptr) return true;
        if (dxgi == nullptr) {
            dxgi = LoadLibraryA("dxgi.dll");
            if (dxgi == nullptr) {
                why = "dxgi.dll not found";
                return false;
            }
        }
        using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
        const auto create = (CreateFactory) (void*) GetProcAddress(dxgi, "CreateDXGIFactory1");
        if (create == nullptr || FAILED(create(__uuidof(IDXGIFactory1), (void**) &factory)) || factory == nullptr) {
            factory = nullptr;
            why = "CreateDXGIFactory1 failed";
            return false;
        }
        return true;
    }

    IDXGIAdapter3* find_adapter_locked(const void* luid, bool force_refresh, std::string& why) {
        if (luid == nullptr) {
            why = "no CUDA device LUID";
            return nullptr;
        }
        if (force_refresh) clear_adapters_locked();
        if (!ensure_factory_locked(why)) return nullptr;

        for (const DxgiAdapterEntry& e : adapters) {
            if (std::memcmp(e.luid, luid, sizeof e.luid) == 0) return e.adapter;
        }

        why = "no DXGI adapter has the CUDA device's LUID";
        for (UINT i = 0;; ++i) {
            IDXGIAdapter1* a = nullptr;
            if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND || a == nullptr) break;
            DXGI_ADAPTER_DESC1 d{};
            if (SUCCEEDED(a->GetDesc1(&d)) && std::memcmp(&d.AdapterLuid, luid, sizeof d.AdapterLuid) == 0) {
                IDXGIAdapter3* a3 = nullptr;
                if (SUCCEEDED(a->QueryInterface(__uuidof(IDXGIAdapter3), (void**) &a3)) && a3 != nullptr) {
                    DxgiAdapterEntry entry{};
                    std::memcpy(entry.luid, &d.AdapterLuid, sizeof entry.luid);
                    entry.adapter = a3;
                    adapters.push_back(entry);
                    a->Release();
                    return a3;
                }
                why = "QueryInterface(IDXGIAdapter3) failed";
                a->Release();
                return nullptr;
            }
            a->Release();
        }
        return nullptr;
    }
};

DxgiCache& dxgi_cache() {
    // Process-lifetime singleton avoids COM Release() under loader lock during ExitProcess.
    static auto* cache = new DxgiCache();
    return *cache;
}

}  // namespace

static bool gpu_memory_budget(const void* luid, DXGI_MEMORY_SEGMENT_GROUP segment, uint64_t& budget, uint64_t& usage,
                              std::string& why) {
    budget = usage = 0;
    DxgiCache& cache = dxgi_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    for (int attempt = 0; attempt < 2; ++attempt) {
        IDXGIAdapter3* a3 = cache.find_adapter_locked(luid, attempt > 0, why);
        if (a3 == nullptr) return false;
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        const HRESULT hr = a3->QueryVideoMemoryInfo(0, segment, &info);
        if (SUCCEEDED(hr)) {
            budget = info.Budget;
            usage = info.CurrentUsage;
            const bool ok = budget > 0;
            why = ok ? ""
                     : (segment == DXGI_MEMORY_SEGMENT_GROUP_LOCAL ? "the adapter reports no local-memory budget"
                                                                  : "the adapter reports no shared-memory budget");
            return ok;
        }
        why = "QueryVideoMemoryInfo failed";
        if (attempt == 0) continue;
    }
    return false;
}

bool gpu_shared_memory_budget(const void* luid, uint64_t& budget, uint64_t& usage, std::string& why) {
    return gpu_memory_budget(luid, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, budget, usage, why);
}

bool gpu_local_memory_budget(const void* luid, uint64_t& budget, uint64_t& usage, std::string& why) {
    return gpu_memory_budget(luid, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, budget, usage, why);
}

uint64_t total_physical_memory() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? (uint64_t) ms.ullTotalPhys : 0;
}

bool read_ahead_enabled() { return false; }
void advise_willneed(const void*, uint64_t) {}
void advise_willneed(int, uint64_t, uint64_t) {}
#else
namespace {

std::pair<void*, size_t> posix_page_aligned(const void* p, uint64_t bytes) {
    const long ps = sysconf(_SC_PAGESIZE);
    const uint64_t page = ps > 0 ? (uint64_t) ps : 4096;
    const auto [lo, len] = page_align_range(p, bytes, page);
    return {(void*) lo, (size_t) len};
}

}  // namespace

LockResult lock_resident(void* p, uint64_t bytes) {
    LockResult r;
    if (p == nullptr || bytes == 0) { r.note = "nothing to lock"; return r; }
    const auto [ap, alen] = posix_page_aligned(p, bytes);
    if (alen == 0 || mlock(ap, alen) != 0) { r.note = "mlock failed (raise ulimit -l)"; return r; }
    r.ok = true;
    r.locked_bytes = bytes;
    r.note = "mlock";
    return r;
}

LockResult lock_resident_ranges(const std::vector<std::pair<void*, uint64_t>>& regions) {
    LockResult r;
    for (const auto& g : regions) {
        if (g.first == nullptr || g.second == 0) continue;
        const auto [ap, alen] = posix_page_aligned(g.first, g.second);
        if (alen == 0 || mlock(ap, alen) != 0) {
            r.note = "mlock failed (raise ulimit -l)";
            r.ok = r.locked_bytes > 0;
            return r;
        }
        r.locked_bytes += g.second;
    }
    r.ok = r.locked_bytes > 0;
    r.note = r.ok ? "mlock of " + std::to_string(regions.size()) + " regions" : "nothing to lock";
    return r;
}

void unlock_resident(void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0) return;
    const auto [ap, alen] = posix_page_aligned(p, bytes);
    if (alen > 0) munlock(ap, alen);
}

bool gpu_shared_memory_budget(const void*, uint64_t& budget, uint64_t& usage, std::string& why) {
    budget = usage = 0;
    why = "DXGI is Windows-only";
    return false;
}

bool gpu_local_memory_budget(const void*, uint64_t& budget, uint64_t& usage, std::string& why) {
    budget = usage = 0;
    why = "DXGI is Windows-only";
    return false;
}

uint64_t total_physical_memory() {
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && page > 0 ? (uint64_t) pages * (uint64_t) page : 0;
}

namespace {
constexpr uint64_t kAdviseStep = 128ull << 10;
}

bool read_ahead_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_READ_AHEAD");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

void advise_willneed(const void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0 || !read_ahead_enabled()) return;
    const long ps = sysconf(_SC_PAGE_SIZE);
    const uintptr_t pg = ps > 0 ? (uintptr_t) ps : 4096, end = (uintptr_t) p + bytes;
    for (uintptr_t a = (uintptr_t) p & ~(pg - 1); a < end; a += kAdviseStep)
        (void) madvise((void*) a, (size_t) std::min<uintptr_t>(kAdviseStep, end - a), MADV_WILLNEED);
}

void advise_willneed(int fd, uint64_t offset, uint64_t bytes) {
    if (fd < 0 || !read_ahead_enabled()) return;
    for (uint64_t at = 0; at < bytes; at += kAdviseStep)
#if defined(__APPLE__)   // macOS: F_RDADVISE is the read-ahead hint
    {
        radvisory ra{(off_t) (offset + at), (int) std::min(kAdviseStep, bytes - at)};
        (void) fcntl(fd, F_RDADVISE, &ra);
    }
#else
        (void) posix_fadvise(fd, (off_t) (offset + at), (off_t) std::min(kAdviseStep, bytes - at), POSIX_FADV_WILLNEED);
#endif
}
#endif

ProcIo proc_io_sample() {
    ProcIo r;
#if defined(__linux__)
    if (std::FILE* f = std::fopen("/proc/self/io", "r")) {
        char key[64];
        unsigned long long v;
        while (std::fscanf(f, "%63[^:]: %llu\n", key, &v) == 2)
            if (std::strcmp(key, "read_bytes") == 0) { r.read_bytes = v; r.valid = true; }
        std::fclose(f);
    }
    if (std::FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[1024];
        const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
        buf[n] = 0;
        std::fclose(f);
        if (const char* p = std::strrchr(buf, ')')) {   // fields after the command: state ppid ... minflt cminflt majflt
            unsigned long long minflt = 0, cminflt = 0, majflt = 0;
            if (std::sscanf(p + 2, "%*c %*d %*d %*d %*d %*d %*u %llu %llu %llu", &minflt, &cminflt, &majflt) == 3)
                r.major_faults = majflt;
        }
    }
#endif
    return r;
}

}  // namespace strata::platform
