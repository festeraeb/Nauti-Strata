// metal/src/poly/dflash2_poly.cpp - Metal stub for strata::poly::DFlash2Drafter.
// Keeps strata-poly compiling cleanly on Apple Silicon until native Metal DFlash2 kernels are ported.
#include "dflash2_poly.hpp"

#include <stdexcept>

namespace strata::poly {

struct DFlash2Drafter::Impl {
    Config cfg;
};

DFlash2Drafter::DFlash2Drafter() : impl_(new Impl()) {}
DFlash2Drafter::~DFlash2Drafter() { delete impl_; }

bool DFlash2Drafter::load(const std::string&, int, std::string& err, const LoadOptions&) {
    err = "dflash2_poly: DFlash2 drafter is not yet implemented on Metal";
    return false;
}

bool DFlash2Drafter::validate_taps(int target_n_layer, std::string& err) const {
    if (!impl_ || impl_->cfg.tap_layers.empty()) {
        err = "dflash2_poly: tap_layers is empty";
        return false;
    }
    for (int t : impl_->cfg.tap_layers) {
        if (t < 0 || (target_n_layer > 0 && t >= target_n_layer)) {
            err = "dflash2_poly: tap layer " + std::to_string(t) + " out of range [0, " +
                  std::to_string(target_n_layer) + ")";
            return false;
        }
    }
    return true;
}

bool DFlash2Drafter::bind_device_embed(const void*, uint32_t, int64_t, std::string& err) {
    err = "dflash2_poly: not available on Metal";
    return false;
}

bool DFlash2Drafter::bind_embed_fn(EmbedFn, std::string& err) {
    err = "dflash2_poly: not available on Metal";
    return false;
}

bool DFlash2Drafter::bind_host_embed(HostEmbedFn, std::string& err) {
    err = "dflash2_poly: not available on Metal";
    return false;
}

bool DFlash2Drafter::bind_head(const void*, uint32_t, int64_t, const std::vector<int32_t>&, std::string& err, float) {
    err = "dflash2_poly: not available on Metal";
    return false;
}

void DFlash2Drafter::reset() {}

bool DFlash2Drafter::context(const float*, int64_t, int64_t, std::string& err) {
    err = "dflash2_poly: not available on Metal";
    return false;
}

bool DFlash2Drafter::context_async(const float*, int64_t, int64_t, std::string& err) {
    err = "dflash2_poly: not available on Metal";
    return false;
}

bool DFlash2Drafter::context_wait(std::string& err) {
    err = "dflash2_poly: not available on Metal";
    return false;
}

bool DFlash2Drafter::prepare(const float*, std::string& err) {
    err = "dflash2_poly: not available on Metal";
    return false;
}

bool DFlash2Drafter::draft(const float*, int, int64_t, int32_t, int32_t*, float*, std::string& err) {
    err = "dflash2_poly: not available on Metal";
    return false;
}

bool DFlash2Drafter::draft_launch(const float*, int, int64_t, int32_t, std::string& err) {
    err = "dflash2_poly: not available on Metal";
    return false;
}

bool DFlash2Drafter::draft_finish(int32_t*, float*, std::string& err) {
    err = "dflash2_poly: not available on Metal";
    return false;
}

void DFlash2Drafter::set_max_drafts(int) {}
int DFlash2Drafter::max_drafts() const { return 0; }
void DFlash2Drafter::set_graphs_enabled(bool) {}

bool DFlash2Drafter::loaded() const { return false; }
bool DFlash2Drafter::bound() const { return false; }
const DFlash2Drafter::Config& DFlash2Drafter::config() const { return impl_->cfg; }
DFlash2Drafter::WeightQuant DFlash2Drafter::weight_quant() const { return WeightQuant::kAuto; }
const char* DFlash2Drafter::weight_quant_name() const { return "none"; }
bool DFlash2Drafter::codebook_q4() const { return false; }
int DFlash2Drafter::device() const { return -1; }
uint64_t DFlash2Drafter::vram_bytes() const { return 0; }
float* DFlash2Drafter::landing() const { return nullptr; }
void* DFlash2Drafter::stream() const { return nullptr; }

bool DFlash2Drafter::debug_final_hidden(std::vector<float>&, std::string& err) {
    err = "dflash2_poly: not available on Metal";
    return false;
}

bool DFlash2Drafter::debug_topk(std::vector<int32_t>&, std::vector<float>&, std::string& err) {
    err = "dflash2_poly: not available on Metal";
    return false;
}

void DFlash2Drafter::tap_hc_mean(const float*, float*, int64_t, int, int, int, void*) {
    throw std::invalid_argument("Metal has no DFlash2Drafter::tap_hc_mean");
}

void DFlash2Drafter::tap_copy_rows(const float*, int64_t, float*, int64_t, int, int, void*) {
    throw std::invalid_argument("Metal has no DFlash2Drafter::tap_copy_rows");
}

}  // namespace strata::poly
