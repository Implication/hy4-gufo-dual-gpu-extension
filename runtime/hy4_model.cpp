// Hy4 Flash GGUF loading: configuration, resident weights and the Engram
// table mapping.

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <type_traits>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <string>

#include "kernels/rocm/hy4_kernels.h"
#include "runtime/hy4_config.hpp"
#include "runtime/hy4_engram.hpp"
#include "runtime/hy4_internal.hpp"
#include "runtime/hy4_requant.hpp"
#include "runtime/hy4_runtime.hpp"

namespace gufo::models::hy4_flash {

namespace {

constexpr std::string_view kEngramTable = "per_layer_token_embd.weight";

// Exact x % d for any uint64_t x and uint32_t d >= 2 using precomputed
// inv = floor(2^64 / d).
inline std::uint64_t FastMod64(std::uint64_t x, std::uint32_t d,
                               std::uint64_t inv) noexcept {
  const auto q = static_cast<std::uint64_t>(
      (static_cast<unsigned __int128>(x) * inv) >> 64);
  std::uint64_t r = x - q * d;
  if (r >= d)
    r -= d;
  return r;
}

}  // namespace

Model::~Model() {
  if (dual_gpu_ && route_counts_ && !hot_profile_out_.empty()) {
    (void)hipSetDevice(core_dev_);
    (void)hipStreamSynchronize(stream_);
    const std::size_t total =
        std::size_t{config_.n_layer} * std::max<std::uint32_t>(1, config_.n_expert);
    std::vector<std::uint32_t> counts(total, 0);
    if (hipMemcpy(counts.data(), route_counts_, total * sizeof(std::uint32_t),
                  hipMemcpyDeviceToHost) == hipSuccess) {
      std::ofstream out(hot_profile_out_);
      if (out) {
        for (std::uint32_t il = 0; il < config_.n_layer; ++il) {
          std::vector<std::uint32_t> ord(config_.n_expert);
          std::iota(ord.begin(), ord.end(), 0);
          const std::uint32_t* row =
              counts.data() + std::size_t{il} * config_.n_expert;
          std::sort(ord.begin(), ord.end(),
                    [&](std::uint32_t a, std::uint32_t b) {
                      return row[a] > row[b];
                    });
          for (std::uint32_t k = 0; k < config_.n_expert; ++k) {
            if (k) out << ' ';
            out << ord[k] << ':' << row[ord[k]];
          }
          out << '\n';
        }
        std::fprintf(stderr, "hy4: wrote routing profile to %s\n",
                     hot_profile_out_.c_str());
      }
    }
  }
  if (dual_gpu_) {
    (void)hipSetDevice(halo_dev_);
    if (halo_stream_)
      (void)hipStreamSynchronize(halo_stream_);
    if (halo_stage_) {
      (void)hipSetDevice(core_dev_);
      if (stream_) (void)hipStreamSynchronize(stream_);
      (void)hipHostFree(halo_stage_);
      (void)hipSetDevice(halo_dev_);
    }
    for (hipEvent_t& e : ev_to_core_) {
      if (e) {
        (void)hipEventDestroy(e);
        e = nullptr;
      }
    }
    for (auto& layer : profile_layers_)
      for (auto& event : layer.halo)
        if (event) (void)hipEventDestroy(event);
    if (halo_stream_) {
      (void)hipStreamDestroy(halo_stream_);
      halo_stream_ = nullptr;
    }
    for (void* p : halo_allocations_) (void)hipFree(p);
    halo_allocations_.clear();
    (void)hipSetDevice(core_dev_);
    for (hipEvent_t& e : ev_to_halo_) {
      if (e) {
        (void)hipEventDestroy(e);
        e = nullptr;
      }
    }
    for (auto& layer : profile_layers_)
      for (auto& event : layer.core)
        if (event) (void)hipEventDestroy(event);
  }
  if (side_stream_)
    (void)hipStreamSynchronize(side_stream_);
  if (blas_) (void)hipblasDestroy(static_cast<hipblasHandle_t>(blas_));
  scratch_.reset();
  for (void* p : allocations_) (void)hipFree(p);
  if (side_done_)
    (void)hipEventDestroy(side_done_);
  if (side_start_)
    (void)hipEventDestroy(side_start_);
  if (side_stream_)
    (void)hipStreamDestroy(side_stream_);
  if (stream_) (void)hipStreamDestroy(stream_);
}

std::string Model::Exl3Identity() const {
  return shards_ && shards_->exl3_pack ? shards_->exl3_pack->Identity()
                                       : std::string{};
}

std::unique_ptr<Model> Model::Load(const std::string& trunk_path,
                                   std::string* error,
                                   std::uint32_t max_context) {
  std::error_code ec;
  if (std::filesystem::is_directory(trunk_path, ec)) {
    if (std::filesystem::exists(std::filesystem::path(trunk_path) / "halotq.json", ec)) {
      return LoadHaloTq(trunk_path, error, max_context);
    }
    return LoadExl3(trunk_path, error, max_context);
  }
  std::unique_ptr<Model> m(new Model());
  m->max_chunk_ =
      max_context != 0 && max_context <= kWideContext ? kMaxChunk : 4096;
  m->shards_ = std::make_unique<Shards>();
  // Opening the first shard maps the whole split model; the FP8 Engram table
  // is a type core cannot size, so it is accepted unsized and stays mapped.
  core::GgufOpenOptions opts;
  opts.allow_unsized_tensors = true;
  m->shards_->trunk = core::GgufReader::OpenFile(trunk_path, error, opts);
  if (!m->shards_->trunk) return nullptr;
  const core::GgufReader& r = *m->shards_->trunk;
  if (!ReadConfig(r, &m->config_, error)) return nullptr;
  const Config& c = m->config_;
  const auto* unsized = r.FirstUnsizedTensor();
  if (unsized && unsized->name != kEngramTable) {
    *error = r.UnsizedTensorError();
    return nullptr;
  }

  if (!c.engram_layers.empty()) {
    const auto* t = r.FindTensor(kEngramTable);
    if (!t || t->dimensions.size() != 2 || t->dimensions[0] != c.engram_dim || !t->data) {
      *error = "missing per_layer_token_embd.weight (the Engram shard)";
      return nullptr;
    }
    const int etype = static_cast<int>(t->type);
    std::uint32_t row_bytes = 0;
    if (etype == HY4_TYPE_F8_E4M3) {
      row_bytes = c.engram_dim;
    } else if (etype == HY4_TYPE_Q5_0 && c.engram_dim % 32 == 0) {
      row_bytes = (c.engram_dim / 32) * 22;
    } else {
      *error = "hy4: unsupported per_layer_token_embd.weight type " +
               std::to_string(etype);
      return nullptr;
    }
    // Every hashed row must fall inside the table.
    std::uint64_t rows = 0;
    for (std::size_t i = 0; i < c.engram_primes.size(); ++i) {
      rows = std::max<std::uint64_t>(rows, std::uint64_t{c.engram_offsets[i]} + c.engram_primes[i]);
    }
    if (rows > t->dimensions[1] ||
        t->size_bytes < t->dimensions[1] * row_bytes) {
      *error = "Engram table is smaller than its hash ranges";
      return nullptr;
    }
    // The table's rows are read from its shard file, not through the mapping.
    const auto* data = static_cast<const std::uint8_t*>(t->data);
    const core::GgufMappedRegion* shard = nullptr;
    for (const auto& region : r.GetMappedRegions()) {
      const auto* first = static_cast<const std::uint8_t*>(region.data);
      if (first && data >= first &&
          data + t->dimensions[1] * row_bytes <= first + region.size)
        shard = &region;
    }
    if (!shard || !platform::FileValid(shard->file_descriptor)) {
      *error = "hy4: the Engram table's shard has no file to read";
      return nullptr;
    }
    m->engram_type_ = etype;
    m->engram_row_bytes_ = row_bytes;
    m->engram_reader_ = EngramReader::Open(
        shard->file_descriptor,
        static_cast<std::uint64_t>(
            data - static_cast<const std::uint8_t*>(shard->data)),
        t->dimensions[1], row_bytes, error);
    if (!m->engram_reader_)
      return nullptr;
    m->engram_prime_inv_.resize(c.engram_primes.size(), 0);
    for (std::size_t i = 0; i < c.engram_primes.size(); ++i) {
      if (c.engram_primes[i] >= 2) {
        m->engram_prime_inv_[i] = static_cast<std::uint64_t>(
            (static_cast<unsigned __int128>(1) << 64) / c.engram_primes[i]);
      }
    }
  }

  // Optional Dual-GPU mode: Core + KV + Drafter on discrete eGPU (core_dev_),
  // routed MoE experts on integrated Strix Halo (halo_dev_).
  const char* dual_env = std::getenv("HY4_DUAL_GPU");
  if (dual_env && std::string_view(dual_env) == "1") {
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) == hipSuccess && ndev >= 2) {
      int found_halo = -1;
      int found_core = -1;
      for (int d = 0; d < ndev; ++d) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, d) != hipSuccess) continue;
        if (prop.integrated != 0 && found_halo < 0) found_halo = d;
        if (prop.integrated == 0 && found_core < 0) found_core = d;
      }
      if (found_halo >= 0 && found_core >= 0) {
        m->dual_gpu_ = true;
        m->halo_dev_ = found_halo;
        m->core_dev_ = found_core;
        std::uint32_t prefill_chunk = 2048;
        if (const char* ce = std::getenv("HY4_DUAL_PREFILL_CHUNK")) {
          const int v = std::atoi(ce);
          if (v >= static_cast<int>(kVecMax) && v <= 4096)
            prefill_chunk = static_cast<std::uint32_t>(v);
        }
        m->max_chunk_ = prefill_chunk;
        std::uint32_t core_exp_layers = 0;
        if (const char* le = std::getenv("HY4_DUAL_CORE_EXPERT_LAYERS")) {
          const int v = std::atoi(le);
          if (v >= 0 && v <= 64) core_exp_layers = static_cast<std::uint32_t>(v);
        }
        std::uint32_t hot_k = 80;
        if (const char* he = std::getenv("HY4_DUAL_HOT_EXPERTS")) {
          const int v = std::atoi(he);
          if (v >= 0 && v <= static_cast<int>(c.n_expert))
            hot_k = static_cast<std::uint32_t>(v);
        }
        m->hot_experts_per_layer_ = hot_k;
        if (const char* po = std::getenv("HY4_DUAL_HOT_PROFILE_OUT")) {
          if (po[0] != '\0') m->hot_profile_out_ = po;
        }
        m->layer_experts_on_core_.assign(c.n_layer, false);
        for (std::uint32_t il = c.n_dense_lead;
             il < c.n_layer && (il - c.n_dense_lead) < core_exp_layers; ++il) {
          m->layer_experts_on_core_[il] = true;
        }
        int can_c2h = 0, can_h2c = 0;
        (void)hipDeviceCanAccessPeer(&can_c2h, found_core, found_halo);
        (void)hipDeviceCanAccessPeer(&can_h2c, found_halo, found_core);
        (void)hipSetDevice(found_core);
        hipError_t e1 = hipDeviceEnablePeerAccess(found_halo, 0);
        if (e1 == hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
        (void)hipSetDevice(found_halo);
        hipError_t e2 = hipDeviceEnablePeerAccess(found_core, 0);
        if (e2 == hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
        std::fprintf(stderr,
                     "hy4: DUAL-GPU enabled (core_dev=%d, halo_dev=%d, "
                     "peer=%d/%d, max_chunk=%u, core_expert_layers=%u, "
                     "hot_experts=%u)\n",
                     found_core, found_halo, can_c2h, can_h2c, m->max_chunk_,
                     core_exp_layers, hot_k);
      }
    }
  }

  if (m->dual_gpu_) {
    (void)hipSetDevice(m->core_dev_);
  }
  if (hipStreamCreateWithFlags(&m->stream_, hipStreamNonBlocking) != hipSuccess) {
    *error = "hipStreamCreate failed";
    return nullptr;
  }

  auto is_halo_expert = [&](std::string_view name) -> bool {
    if (!m->dual_gpu_) return false;
    if (!(name.ends_with(".ffn_gate_exps.weight") ||
          name.ends_with(".ffn_up_exps.weight") ||
          name.ends_with(".ffn_down_exps.weight")))
      return false;
    // Parse "blk.<il>." prefix to check if this layer's experts stay on core_dev_.
    if (name.starts_with("blk.")) {
      const std::size_t dot = name.find('.', 4);
      if (dot != std::string_view::npos) {
        std::uint32_t il = 0;
        for (std::size_t p = 4; p < dot; ++p) {
          if (name[p] < '0' || name[p] > '9') return true;
          il = il * 10 + static_cast<std::uint32_t>(name[p] - '0');
        }
        if (il < m->layer_experts_on_core_.size() &&
            m->layer_experts_on_core_[il])
          return false;
      }
    }
    return true;
  };

  // Resident upload of every trunk tensor. The Engram table is read from its
  // shard, and a quant's draft layers stay on disk: DFly2 has its own
  // checkpoint, so uploading them would only take memory.
  std::uint64_t total = 0, halo_total = 0, core_total = 0, draft_bytes = 0;
  for (const auto& t : r.GetTensors()) {
    if (t.name == kEngramTable)
      continue;
    if (!BackboneTensor(t.name, c)) {
      draft_bytes += t.size_bytes;
      continue;
    }
    total += t.size_bytes;
    if (is_halo_expert(t.name))
      halo_total += t.size_bytes;
    else
      core_total += t.size_bytes;
  }
  if (draft_bytes != 0) {
    std::fprintf(stderr,
                 "hy4: the %u nextn draft layer%s stay%s on disk (%.2f GiB)\n",
                 c.n_nextn, c.n_nextn == 1 ? "" : "s",
                 c.n_nextn == 1 ? "s" : "", draft_bytes / 1073741824.0);
  }
  if (m->dual_gpu_) {
    (void)hipSetDevice(m->halo_dev_);
  }
  gufo::hip::WeightAllocator alloc(m->dual_gpu_ ? halo_total : total);
  auto upload = gufo::hip::WeightUpload::Create(r.GetMappedRegions(), error);
  if (!upload) return nullptr;
  if (m->dual_gpu_) {
    std::fprintf(stderr,
                 "hy4: dual-gpu uploading %.2f GiB experts to halo_dev=%d (%s) "
                 "+ %.2f GiB core to core_dev=%d\n",
                 halo_total / 1073741824.0, m->halo_dev_,
                 alloc.placement() == gufo::hip::Placement::kMalloc
                     ? "device heap"
                     : "managed",
                 core_total / 1073741824.0, m->core_dev_);
  } else {
    std::fprintf(stderr, "hy4: uploading %.2f GiB of weights (%s)\n",
                 total / 1073741824.0,
                 alloc.placement() == gufo::hip::Placement::kMalloc
                     ? "device heap"
                     : "managed");
  }

  // Pinned host staging buffer for fast USB4 DMA upload to core_dev_ (avoids
  // 4KB page-faulting mmap copies over USB4).
  constexpr std::size_t kCoreStageBytes = 64ULL << 20;
  void* core_stage = nullptr;
  struct FreeCoreStage {
    void*& p;
    ~FreeCoreStage() {
      if (p) (void)hipHostFree(p);
    }
  } free_core_stage{core_stage};
  if (m->dual_gpu_) {
    (void)hipSetDevice(m->core_dev_);
    if (hipHostMalloc(&core_stage, kCoreStageBytes, hipHostMallocDefault) !=
        hipSuccess) {
      core_stage = nullptr;
    }
    (void)hipSetDevice(m->halo_dev_);
  }

  const CoreRequantMode core_requant =
      m->dual_gpu_ ? ParseCoreRequantMode(std::getenv("HY4_DUAL_CORE_REQUANT"))
                   : CoreRequantMode::kOff;
  std::uint32_t requant_count = 0;
  std::uint64_t requant_src_bytes = 0;
  std::uint64_t requant_dst_bytes = 0;

  auto get = [&](const std::string& name, bool required, Tensor* out) -> bool {
    const auto* t = r.FindTensor(name);
    if (!t) {
      if (required) *error = "missing tensor " + name;
      return !required;
    }
    if (m->dual_gpu_ && !is_halo_expert(name)) {
      if (hipSetDevice(m->core_dev_) != hipSuccess) {
        *error = "hipSetDevice(core_dev) failed for " + name;
        return false;
      }
      const int orig_type = static_cast<int>(t->type);
      const int dst_type =
          CoreRequantTargetType(core_requant, name, orig_type, t->dimensions);
      std::vector<std::uint8_t> requant_buf;
      const void* upload_ptr = t->data;
      std::size_t upload_bytes = t->size_bytes;
      if (dst_type != orig_type) {
        requant_buf = RequantizeQ8_0(t->data, t->size_bytes, dst_type);
        upload_ptr = requant_buf.data();
        upload_bytes = requant_buf.size();
        ++requant_count;
        requant_src_bytes += t->size_bytes;
        requant_dst_bytes += upload_bytes;
      }
      void* dev = nullptr;
      if (hipMalloc(&dev, upload_bytes) != hipSuccess) {
        *error = "core_dev out of memory for " + name;
        return false;
      }
      m->allocations_.push_back(dev);
      if (core_stage) {
        const auto* src = static_cast<const std::uint8_t*>(upload_ptr);
        auto* dst = static_cast<std::uint8_t*>(dev);
        std::size_t off = 0;
        while (off < upload_bytes) {
          const std::size_t chunk =
              std::min<std::size_t>(kCoreStageBytes, upload_bytes - off);
          std::memcpy(core_stage, src + off, chunk);
          if (hipMemcpy(dst + off, core_stage, chunk, hipMemcpyHostToDevice) !=
              hipSuccess) {
            *error = "core_dev staged hipMemcpy failed for " + name;
            return false;
          }
          off += chunk;
        }
      } else if (hipMemcpy(dev, upload_ptr, upload_bytes,
                           hipMemcpyHostToDevice) != hipSuccess) {
        *error = "core_dev hipMemcpy failed for " + name;
        return false;
      }
      m->resident_bytes_ += upload_bytes;
      out->data = dev;
      out->type = dst_type;
      out->dims = t->dimensions;
      return true;
    }
    if (m->dual_gpu_) {
      (void)hipSetDevice(m->halo_dev_);
    }
    void* dev = nullptr;
    if (alloc.Allocate(&dev, t->size_bytes) != hipSuccess) {
      *error = "out of memory for " + name;
      return false;
    }
    if (m->dual_gpu_)
      m->halo_allocations_.push_back(dev);
    else
      m->allocations_.push_back(dev);
    if (!upload->CopyMapped(t->data, t->size_bytes, dev, error)) return false;
    m->resident_bytes_ += t->size_bytes;
    out->data = dev;
    out->type = static_cast<int>(t->type);
    out->dims = t->dimensions;
    return true;
  };
  auto blk = [](std::uint32_t i, const char* name) { return "blk." + std::to_string(i) + "." + name; };

  Weights& w = m->weights_;
  bool ok = get("token_embd.weight", true, &w.tok_embd) && get("output.weight", true, &w.output) &&
            get("output_norm.weight", true, &w.output_norm) &&
            get("output_hc_fn.weight", true, &w.hc_head_fn) &&
            get("output_hc_base.weight", true, &w.hc_head_base) &&
            get("output_hc_scale.weight", true, &w.hc_head_scale);
  w.layers.resize(c.n_layer);
  for (std::uint32_t i = 0; ok && i < c.n_layer; ++i) {
    Layer& l = w.layers[i];
    ok = get(blk(i, "attn_norm.weight"), true, &l.attn_norm) &&
         get(blk(i, "attn_sinks.weight"), true, &l.attn_sinks) &&
         get(blk(i, "attn_q_a.weight"), true, &l.wq_a) &&
         get(blk(i, "attn_q_a_norm.weight"), true, &l.q_a_norm) &&
         get(blk(i, "attn_q_b.weight"), true, &l.wq_b) &&
         get(blk(i, "attn_kv_a_mqa.weight"), true, &l.wkv_a) &&
         get(blk(i, "attn_kv_a_norm.weight"), true, &l.kv_a_norm) &&
         get(blk(i, "attn_k_b.weight"), true, &l.wk_b) && get(blk(i, "attn_v_b.weight"), true, &l.wv_b) &&
         get(blk(i, "attn_output.weight"), true, &l.wo) && get(blk(i, "attn_gate.weight"), true, &l.attn_gate) &&
         get(blk(i, "post_attention_norm.weight"), true, &l.attn_post_norm) &&
         get(blk(i, "hc_attn_fn.weight"), true, &l.hc_attn_fn) &&
         get(blk(i, "hc_attn_base.weight"), true, &l.hc_attn_base) &&
         get(blk(i, "hc_attn_scale.weight"), true, &l.hc_attn_scale) &&
         get(blk(i, "hc_ffn_fn.weight"), true, &l.hc_ffn_fn) &&
         get(blk(i, "hc_ffn_base.weight"), true, &l.hc_ffn_base) &&
         get(blk(i, "hc_ffn_scale.weight"), true, &l.hc_ffn_scale) &&
         get(blk(i, "ffn_norm.weight"), true, &l.ffn_norm) &&
         get(blk(i, "post_ffw_norm.weight"), true, &l.ffn_post_norm);
    if (!ok) break;
    if (i < c.n_dense_lead) {
      ok = get(blk(i, "ffn_gate.weight"), true, &l.ffn_gate) && get(blk(i, "ffn_up.weight"), true, &l.ffn_up) &&
           get(blk(i, "ffn_down.weight"), true, &l.ffn_down);
    } else {
      ok = get(blk(i, "ffn_gate_inp.weight"), true, &l.gate_inp) &&
           get(blk(i, "exp_probs_b.bias"), false, &l.exp_bias) &&
           get(blk(i, "ffn_routed_down.weight"), true, &l.routed_down) &&
           get(blk(i, "ffn_routed_up.weight"), true, &l.routed_up) &&
           get(blk(i, "ffn_gate_exps.weight"), true, &l.gate_exps) &&
           get(blk(i, "ffn_up_exps.weight"), true, &l.up_exps) &&
           get(blk(i, "ffn_down_exps.weight"), true, &l.down_exps) &&
           get(blk(i, "ffn_gate_shexp.weight"), true, &l.gate_shexp) &&
           get(blk(i, "ffn_up_shexp.weight"), true, &l.up_shexp) &&
           get(blk(i, "ffn_down_shexp.weight"), true, &l.down_shexp);
    }
    if (ok && c.has_indexer[i]) {
      ok = get(blk(i, "indexer.attn_k.weight"), true, &l.idx_k) &&
           get(blk(i, "indexer.k_norm.weight"), true, &l.idx_k_norm) &&
           get(blk(i, "indexer_compressor_value.weight"), true, &l.idx_value) &&
           get(blk(i, "indexer_compressor_gate.weight"), true, &l.idx_gate) &&
           get(blk(i, "indexer_compressor_ape.weight"), true, &l.idx_ape) &&
           get(blk(i, "indexer_compressor_norm.weight"), true, &l.idx_comp_norm) &&
           get(blk(i, "indexer.attn_q_b.weight"), true, &l.idx_q_b) &&
           get(blk(i, "indexer.proj.weight"), true, &l.idx_proj);
    }
    if (ok && c.EngramIndex(i) >= 0) {
      ok = get(blk(i, "engram_kv.weight"), true, &l.engram_kv) &&
           get(blk(i, "engram_kv_b.weight"), true, &l.engram_kv_b) &&
           get(blk(i, "engram_gate.weight"), true, &l.engram_gate) &&
           get(blk(i, "engram_lookup_norm.weight"), true, &l.engram_lookup_norm) &&
           get(blk(i, "engram_pre_gamma.weight"), true, &l.engram_pre_gamma) &&
           get(blk(i, "engram_hc_scale.weight"), true, &l.engram_hc_scale);
    }
  }
  std::string finish_error;
  if (m->dual_gpu_) {
    (void)hipSetDevice(m->halo_dev_);
  }
  const bool finished = upload->Finish(&finish_error);
  if (!ok) return nullptr;
  if (!finished) {
    *error = finish_error;
    return nullptr;
  }
  if (requant_count > 0) {
    std::fprintf(stderr,
                 "hy4: dual-gpu core requant=%s converted %u Q8_0 tensors "
                 "(%.2f GiB -> %.2f GiB, saved %.2f GiB)\n",
                 CoreRequantModeName(core_requant), requant_count,
                 requant_src_bytes / 1073741824.0,
                 requant_dst_bytes / 1073741824.0,
                 (requant_src_bytes - requant_dst_bytes) / 1073741824.0);
  }
  for (const auto& l : w.layers) {
    if (l.engram_gate && l.engram_gate.type != 0) {
      *error = "quantized engram_gate is not supported";
      return nullptr;
    }
  }
  if (m->dual_gpu_) {
    // Allocate Halo MoE decode scratch + stream + cross-GPU event ring pools.
    (void)hipSetDevice(m->halo_dev_);
    if (hipStreamCreateWithFlags(&m->halo_stream_, hipStreamNonBlocking) !=
        hipSuccess) {
      *error = "hy4: halo_stream creation failed";
      return nullptr;
    }
    for (hipEvent_t& e : m->ev_to_core_) {
      if (hipEventCreateWithFlags(&e, hipEventDisableTiming) != hipSuccess) {
        *error = "hy4: ev_to_core creation failed";
        return nullptr;
      }
    }
    auto halo_alloc = [&](auto** ptr, std::size_t count) -> bool {
      using T = std::remove_pointer_t<std::remove_reference_t<decltype(*ptr)>>;
      const std::size_t bytes = std::max<std::size_t>(count, 1) * sizeof(T);
      void* v = nullptr;
      if (hipMalloc(&v, bytes) != hipSuccess || hipMemset(v, 0, bytes) != hipSuccess)
        return false;
      m->halo_allocations_.push_back(v);
      *ptr = static_cast<T*>(v);
      return true;
    };
    const std::size_t max_n = std::max<std::size_t>(kVecMax, m->max_chunk_);
    const std::size_t slots = max_n * std::max<std::size_t>(1, c.n_expert_used);
    m->halo_max_tiles_ =
        hy4_f16_routed_max_tiles(static_cast<std::uint32_t>(slots), c.n_expert);
    const std::size_t plan_ints = std::max<std::size_t>(
        hy4_expert_plan_ints(),
        slots + (c.n_expert + 1) + m->halo_max_tiles_);
    const std::size_t ffn_a_elems =
        slots * std::max<std::size_t>(c.n_ff_exp, c.n_latent);
    const std::size_t ffn_c_elems = slots * c.n_ff_exp;
    if (!halo_alloc(&m->halo_latent_, max_n * c.n_latent) ||
        !halo_alloc(&m->halo_ids_, slots) ||
        !halo_alloc(&m->halo_route_w_, slots) ||
        !halo_alloc(&m->halo_route_plan_, plan_ints) ||
        !halo_alloc(&m->halo_ffn_a_, ffn_a_elems) ||
        !halo_alloc(&m->halo_ffn_c_, ffn_c_elems) ||
        !halo_alloc(&m->halo_moe_, max_n * c.n_latent) ||
        hipDeviceSynchronize() != hipSuccess) {
      *error = "hy4: halo MoE scratch allocation failed";
      return nullptr;
    }
    (void)hipSetDevice(m->core_dev_);
    const char* stage = std::getenv("HY4_HALO_STAGE");
    if (stage && stage[0] == '1' && stage[1] == '\0' && m->max_chunk_ >= 256) {
      const std::size_t bytes = max_n * c.n_latent * sizeof(std::uint16_t);
      if (hipHostMalloc(&m->halo_stage_, bytes, hipHostMallocPortable) != hipSuccess) {
        *error = "hy4: pinned Halo return allocation failed";
        return nullptr;
      }
      std::fprintf(stderr, "hy4: pinned Halo return bytes=%zu min_rows=256\n", bytes);
    }
    for (hipEvent_t& e : m->ev_to_halo_) {
      if (e) {
        (void)hipEventDestroy(e);
        e = nullptr;
      }
      if (hipEventCreateWithFlags(&e, hipEventDisableTiming) != hipSuccess) {
        *error = "hy4: ev_to_halo creation failed";
        return nullptr;
      }
    }
    // Intra-layer hot-expert cache on core_dev_ (R9700).
    if (m->hot_experts_per_layer_ > 0 && c.n_expert > 0) {
      const std::uint32_t K =
          std::min(m->hot_experts_per_layer_, c.n_expert);
      // Load optional calibrated hot-expert profile (one line per layer: "id:cnt ...").
      std::vector<std::vector<std::uint32_t>> hot_ids(c.n_layer);
      if (const char* pf = std::getenv("HY4_DUAL_HOT_PROFILE")) {
        std::ifstream in(pf);
        std::string line;
        std::uint32_t il = 0;
        while (il < c.n_layer && std::getline(in, line)) {
          std::istringstream iss(line);
          std::string tok;
          while (hot_ids[il].size() < K && (iss >> tok)) {
            const std::size_t col = tok.find(':');
            const std::uint32_t id = static_cast<std::uint32_t>(
                std::strtoul(tok.substr(0, col).c_str(), nullptr, 10));
            if (id < c.n_expert) hot_ids[il].push_back(id);
          }
          ++il;
        }
        std::fprintf(stderr, "hy4: loaded hot-expert profile from %s\n", pf);
      }
      auto core_alloc = [&](auto** ptr, std::size_t count) -> bool {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*ptr)>>;
        const std::size_t bytes = std::max<std::size_t>(count, 1) * sizeof(T);
        void* v = nullptr;
        if (hipMalloc(&v, bytes) != hipSuccess ||
            hipMemset(v, 0, bytes) != hipSuccess)
          return false;
        m->allocations_.push_back(v);
        *ptr = static_cast<T*>(v);
        return true;
      };
      if (!core_alloc(&m->core_hot_ids_, slots) ||
          !core_alloc(&m->core_hot_w_, slots) ||
          !core_alloc(&m->core_hot_moe_, max_n * c.n_latent)) {
        *error = "hy4: core hot-expert scratch allocation failed";
        return nullptr;
      }
      if (!m->hot_profile_out_.empty()) {
        if (!core_alloc(&m->route_counts_,
                        std::size_t{c.n_layer} * c.n_expert)) {
          *error = "hy4: route_counts allocation failed";
          return nullptr;
        }
      }
      auto upload_hot_tensor = [&](const std::string& name,
                                   const std::vector<std::uint32_t>& ids,
                                   Tensor* out) -> bool {
        const auto* t = r.FindTensor(name);
        if (!t || t->dimensions.size() < 3 || t->dimensions[2] < c.n_expert)
          return false;
        const std::size_t exp_bytes = t->size_bytes / t->dimensions[2];
        const std::size_t hot_bytes = exp_bytes * ids.size();
        void* dev = nullptr;
        if (hipMalloc(&dev, hot_bytes) != hipSuccess) return false;
        m->allocations_.push_back(dev);
        const auto* src_base = static_cast<const std::uint8_t*>(t->data);
        auto* dst_base = static_cast<std::uint8_t*>(dev);
        if (core_stage && exp_bytes <= kCoreStageBytes) {
          const std::size_t batch = kCoreStageBytes / exp_bytes;
          std::size_t i = 0;
          while (i < ids.size()) {
            const std::size_t take = std::min(batch, ids.size() - i);
            auto* stg = static_cast<std::uint8_t*>(core_stage);
            for (std::size_t b = 0; b < take; ++b) {
              std::memcpy(stg + b * exp_bytes,
                          src_base + std::size_t{ids[i + b]} * exp_bytes,
                          exp_bytes);
            }
            if (hipMemcpy(dst_base + i * exp_bytes, core_stage,
                          take * exp_bytes, hipMemcpyHostToDevice) !=
                hipSuccess)
              return false;
            i += take;
          }
        } else {
          for (std::size_t i = 0; i < ids.size(); ++i) {
            if (hipMemcpy(dst_base + i * exp_bytes,
                          src_base + std::size_t{ids[i]} * exp_bytes,
                          exp_bytes, hipMemcpyHostToDevice) != hipSuccess)
              return false;
          }
        }
        out->data = dev;
        out->type = static_cast<int>(t->type);
        out->dims = t->dimensions;
        out->dims[2] = ids.size();
        return true;
      };
      std::uint64_t hot_total_bytes = 0;
      for (std::uint32_t il = c.n_dense_lead; il < c.n_layer; ++il) {
        if (m->layer_experts_on_core_[il]) continue;
        auto& ids = hot_ids[il];
        if (ids.size() < K) {
          std::vector<bool> used_id(c.n_expert, false);
          for (std::uint32_t id : ids) used_id[id] = true;
          for (std::uint32_t e = 0; e < c.n_expert && ids.size() < K; ++e) {
            if (!used_id[e]) ids.push_back(e);
          }
        }
        std::vector<std::int32_t> hmap(c.n_expert, -1);
        for (std::uint32_t li = 0; li < ids.size(); ++li) {
          hmap[ids[li]] = static_cast<std::int32_t>(li);
        }
        Layer& l = w.layers[il];
        if (!core_alloc(&l.hot_map, c.n_expert) ||
            hipMemcpy(l.hot_map, hmap.data(),
                      c.n_expert * sizeof(std::int32_t),
                      hipMemcpyHostToDevice) != hipSuccess ||
            !upload_hot_tensor(blk(il, "ffn_gate_exps.weight"), ids,
                               &l.hot_gate_exps) ||
            !upload_hot_tensor(blk(il, "ffn_up_exps.weight"), ids,
                               &l.hot_up_exps) ||
            !upload_hot_tensor(blk(il, "ffn_down_exps.weight"), ids,
                               &l.hot_down_exps)) {
          *error = "hy4: hot-expert upload failed at layer " +
                   std::to_string(il);
          return nullptr;
        }
        const auto* tg = r.FindTensor(blk(il, "ffn_gate_exps.weight"));
        const auto* tu = r.FindTensor(blk(il, "ffn_up_exps.weight"));
        const auto* td = r.FindTensor(blk(il, "ffn_down_exps.weight"));
        if (tg && tu && td) {
          hot_total_bytes +=
              (tg->size_bytes + tu->size_bytes + td->size_bytes) * K /
              c.n_expert;
        }
      }
      std::fprintf(stderr,
                   "hy4: cached %u hot experts/layer on core_dev=%d (%.2f GiB)\n",
                   K, m->core_dev_, hot_total_bytes / 1073741824.0);
    }
  }
  if (!m->AllocScratch(error)) return nullptr;
  std::fprintf(stderr, "hy4: %.2f GiB resident\n", m->resident_bytes_ / 1073741824.0);
  return m;
}

void Model::EngramRows(std::span<const std::int32_t> history,
                       std::span<const std::int32_t> tokens, std::uint32_t pos0,
                       std::uint32_t module, std::uint64_t* rows,
                       float* valid) const {
  const Config& c = config_;
  const std::uint32_t n_gram = c.engram_ngram;
  const std::uint32_t n_head = c.engram_heads_per_ngram;
  const std::uint32_t cols = c.EngramCols();
  const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
  constexpr std::int64_t kDead = -1;
  auto cid = [&](std::int64_t t) -> std::int64_t {
    // An image row hashes as padding and gets no Engram delta (decision 19).
    return t < 0 || t >= static_cast<std::int64_t>(c.engram_token_map.size()) ||
                   t == image_token_
               ? kDead
               : c.engram_token_map[t];
  };
  const std::int64_t pad = c.engram_token_map[c.engram_pad];
  // The token at absolute position p, from the history or this chunk.
  auto token_at = [&](std::int64_t p) -> std::int64_t {
    if (p < pos0)
      return history[static_cast<std::size_t>(p)];
    return tokens[static_cast<std::size_t>(p - pos0)];
  };
  std::vector<std::uint64_t> toks(n_gram);
  const std::uint64_t* mult =
      c.engram_mult.data() + std::size_t{module} * n_gram;
  const std::uint32_t* primes =
      c.engram_primes.data() + std::size_t{module} * cols;
  const std::uint64_t* pinv =
      engram_prime_inv_.data() + std::size_t{module} * cols;
  const std::uint32_t* offs =
      c.engram_offsets.data() + std::size_t{module} * cols;
  for (std::uint32_t i = 0; i < n; ++i) {
    const std::int64_t p = static_cast<std::int64_t>(pos0) + i;
    std::int64_t id = cid(tokens[i]);
    const bool dead = id == kDead;
    toks[0] = static_cast<std::uint64_t>(dead ? pad : id);
    for (std::uint32_t s = 1; s < n_gram; ++s) {
      id = p - s < 0 ? kDead : cid(token_at(p - s));
      toks[s] = static_cast<std::uint64_t>(id == kDead ? pad : id);
    }
    std::uint64_t rolling = toks[0] * mult[0];
    for (std::uint32_t o = 1; o < n_gram; ++o) {
      rolling ^= toks[o] * mult[o];
      for (std::uint32_t h = 0; h < n_head; ++h) {
        const std::uint32_t col = (o - 1) * n_head + h;
        const std::size_t at = std::size_t{i} * cols + col;
        const std::uint64_t rem =
            pinv[col] ? FastMod64(rolling, primes[col], pinv[col])
                      : rolling % primes[col];
        rows[at] = rem + offs[col];
        valid[at] = dead ? 0.0f : 1.0f;
      }
    }
  }
}

void Model::EngramRowsLookahead(std::span<const std::int32_t> history,
                                std::span<const std::int32_t> cur_tokens,
                                std::span<const std::int32_t> next_tokens,
                                std::uint32_t pos0, std::uint32_t module,
                                std::uint64_t* rows) const {
  const Config& c = config_;
  const std::uint32_t n_gram = c.engram_ngram;
  const std::uint32_t n_head = c.engram_heads_per_ngram;
  const std::uint32_t cols = c.EngramCols();
  const std::uint32_t cur_n = static_cast<std::uint32_t>(cur_tokens.size());
  const std::uint32_t n = static_cast<std::uint32_t>(next_tokens.size());
  constexpr std::int64_t kDead = -1;
  auto cid = [&](std::int64_t t) -> std::int64_t {
    return t < 0 || t >= static_cast<std::int64_t>(c.engram_token_map.size()) ||
                   t == image_token_
               ? kDead
               : c.engram_token_map[t];
  };
  const std::int64_t pad = c.engram_token_map[c.engram_pad];
  const std::int64_t next_pos0 = static_cast<std::int64_t>(pos0) + cur_n;
  auto token_at = [&](std::int64_t p) -> std::int64_t {
    if (p < pos0)
      return history[static_cast<std::size_t>(p)];
    if (p < next_pos0)
      return cur_tokens[static_cast<std::size_t>(p - pos0)];
    return next_tokens[static_cast<std::size_t>(p - next_pos0)];
  };
  std::vector<std::uint64_t> toks(n_gram);
  const std::uint64_t* mult =
      c.engram_mult.data() + std::size_t{module} * n_gram;
  const std::uint32_t* primes =
      c.engram_primes.data() + std::size_t{module} * cols;
  const std::uint64_t* pinv =
      engram_prime_inv_.data() + std::size_t{module} * cols;
  const std::uint32_t* offs =
      c.engram_offsets.data() + std::size_t{module} * cols;
  for (std::uint32_t i = 0; i < n; ++i) {
    const std::int64_t p = next_pos0 + i;
    std::int64_t id = cid(next_tokens[i]);
    const bool dead = id == kDead;
    toks[0] = static_cast<std::uint64_t>(dead ? pad : id);
    for (std::uint32_t s = 1; s < n_gram; ++s) {
      id = p - s < 0 ? kDead : cid(token_at(p - s));
      toks[s] = static_cast<std::uint64_t>(id == kDead ? pad : id);
    }
    std::uint64_t rolling = toks[0] * mult[0];
    for (std::uint32_t o = 1; o < n_gram; ++o) {
      rolling ^= toks[o] * mult[o];
      for (std::uint32_t h = 0; h < n_head; ++h) {
        const std::uint32_t col = (o - 1) * n_head + h;
        const std::uint64_t rem =
            pinv[col] ? FastMod64(rolling, primes[col], pinv[col])
                      : rolling % primes[col];
        rows[std::size_t{i} * cols + col] = rem + offs[col];
      }
    }
  }
}

}  // namespace gufo::models::hy4_flash
