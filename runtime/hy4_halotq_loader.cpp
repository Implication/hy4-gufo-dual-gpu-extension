// Hy4 Flash HaloTQ zero-repack checkpoint loader:
//   - Reads halotq.json manifest (canonical GGUF tensor names)
//   - Reads the model config from config.json, and the Engram hash tables from
//     engram_index.safetensors
//   - Opens the disk-backed Engram table from engram_gguf, a path relative to
//     the checkpoint directory or absolute (zero resident RAM)
//   - Uploads pre-packed run-group-contiguous .htq shards via Gufo's O_DIRECT
//     pinned async WeightUpload pipeline (zero repacking)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <type_traits>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/fs.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/sha256.hpp>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "exl3/pack.hpp"
#include "halotq/format.hpp"
#include "kernels/rocm/hy4_kernels.h"
#include "runtime/hy4_config.hpp"
#include "runtime/hy4_engram.hpp"
#include "runtime/hy4_internal.hpp"
#include "runtime/hy4_runtime.hpp"

namespace gufo::models::hy4_flash {
namespace {

constexpr std::string_view kEngramTable = "per_layer_token_embd.weight";
constexpr std::string_view kEngramIndex = "engram_index.safetensors";

bool Fail(std::string* error, const std::string& what) {
  if (error) *error = what;
  return false;
}

/// Hashes a file's size and its first, middle and last 4 KiB.
void HashSample(crypto::Sha256Hasher& hash, const std::uint8_t* data,
                std::size_t size) {
  constexpr std::size_t kSampleBytes = 4096;
  const std::uint64_t size64 = size;
  hash.Update({reinterpret_cast<const std::uint8_t*>(&size64), sizeof(size64)});
  if (!data || size == 0)
    return;
  hash.Update({data, std::min(kSampleBytes, size)});
  if (size > kSampleBytes * 2)
    hash.Update({data + (size / 2 - kSampleBytes / 2), kSampleBytes});
  if (size > kSampleBytes)
    hash.Update({data + (size - kSampleBytes), kSampleBytes});
}

bool RequireU64(const json::Value& obj, const char* field,
                const std::string& tensor, std::uint64_t* out,
                std::string* error) {
  const json::Value* v = obj.find(field);
  if (!v || !v->is_number()) {
    return Fail(error, "hy4 halotq: tensor '" + tensor +
                           "' missing numeric field '" + field + "'");
  }
  const double d = v->as_double();
  if (!std::isfinite(d) || d < 0.0 || std::floor(d) != d ||
      d > static_cast<double>(std::numeric_limits<std::uint64_t>::max())) {
    return Fail(error, "hy4 halotq: tensor '" + tensor +
                           "' invalid integer field '" + field + "'");
  }
  *out = static_cast<std::uint64_t>(d);
  return true;
}

bool RequireU32(const json::Value& obj, const char* field,
                const std::string& tensor, std::uint32_t* out,
                std::string* error) {
  std::uint64_t v = 0;
  if (!RequireU64(obj, field, tensor, &v, error)) return false;
  if (v > std::numeric_limits<std::uint32_t>::max()) {
    return Fail(error, "hy4 halotq: tensor '" + tensor + "' field '" + field +
                           "' overflows uint32");
  }
  *out = static_cast<std::uint32_t>(v);
  return true;
}

bool MulU64(std::uint64_t a, std::uint64_t b, std::uint64_t* out) {
  if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) return false;
  *out = a * b;
  return true;
}

bool AddU64(std::uint64_t a, std::uint64_t b, std::uint64_t* out) {
  if (a > std::numeric_limits<std::uint64_t>::max() - b) return false;
  *out = a + b;
  return true;
}

bool ExpectedGgmlBytes(int ggml_type, const std::vector<std::uint64_t>& dims,
                       const std::string& tensor, std::uint64_t* out_bytes,
                       std::string* error) {
  if (dims.empty()) {
    return Fail(error, "hy4 halotq: raw tensor '" + tensor + "' has empty dims");
  }
  std::uint64_t block = 0;
  std::uint64_t type_bytes = 0;
  switch (ggml_type) {
    case HY4_TYPE_F32: block = 1; type_bytes = 4; break;
    case HY4_TYPE_F16: block = 1; type_bytes = 2; break;
    case HY4_TYPE_BF16: block = 1; type_bytes = 2; break;
    case HY4_TYPE_F8_E4M3: block = 1; type_bytes = 1; break;
    case HY4_TYPE_Q5_0: block = 32; type_bytes = 22; break;
    case HY4_TYPE_Q8_0: block = 32; type_bytes = 34; break;
    case HY4_TYPE_Q4_K: block = 256; type_bytes = 144; break;
    case HY4_TYPE_Q5_K: block = 256; type_bytes = 176; break;
    case HY4_TYPE_Q6_K: block = 256; type_bytes = 210; break;
    default:
      return Fail(error, "hy4 halotq: raw tensor '" + tensor +
                             "' unsupported ggml_type " +
                             std::to_string(ggml_type));
  }
  for (std::uint64_t d : dims) {
    if (d == 0) {
      return Fail(error, "hy4 halotq: raw tensor '" + tensor +
                             "' has zero dimension");
    }
  }
  if ((dims[0] % block) != 0) {
    return Fail(error, "hy4 halotq: raw tensor '" + tensor + "' dim[0]=" +
                           std::to_string(dims[0]) +
                           " not divisible by block size " +
                           std::to_string(block));
  }
  std::uint64_t total = 0;
  if (!MulU64(dims[0] / block, type_bytes, &total)) {
    return Fail(error, "hy4 halotq: raw tensor '" + tensor +
                           "' byte size overflows uint64");
  }
  for (std::size_t i = 1; i < dims.size(); ++i) {
    if (!MulU64(total, dims[i], &total)) {
      return Fail(error, "hy4 halotq: raw tensor '" + tensor +
                             "' byte size overflows uint64");
    }
  }
  *out_bytes = total;
  return true;
}

bool ExpectedHaloTqBytes(int v, int step_bits, std::uint32_t experts,
                         std::uint32_t out_dim, std::uint32_t in_dim,
                         const std::string& tensor, std::uint64_t* codes_bytes,
                         std::uint64_t* scales_bytes, std::string* error) {
  if (!halotq::ValidMode(v, step_bits)) {
    return Fail(error, "hy4 halotq: tensor '" + tensor +
                           "' invalid mode (v=" + std::to_string(v) +
                           ", step_bits=" + std::to_string(step_bits) + ")");
  }
  if (experts == 0 || out_dim == 0 || in_dim == 0 ||
      (out_dim % halotq::kRunRows) != 0 ||
      (in_dim % halotq::kHadamardSize) != 0) {
    return Fail(error, "hy4 halotq: tensor '" + tensor +
                           "' invalid dimensions (experts=" +
                           std::to_string(experts) + ", out=" +
                           std::to_string(out_dim) + ", in=" +
                           std::to_string(in_dim) + ")");
  }
  std::uint64_t expert_words = 0, c_bytes = 0, s_bytes = 0;
  const std::uint64_t b = halotq::BytesPerColTile(v, step_bits);
  if (!MulU64(out_dim / halotq::kRunRows, in_dim, &expert_words) ||
      !MulU64(expert_words, 4U * b, &expert_words) ||
      !MulU64(experts, expert_words, &c_bytes) ||
      !MulU64(c_bytes, 4U, &c_bytes) ||
      !MulU64(experts, out_dim, &s_bytes) ||
      !MulU64(s_bytes, 4U, &s_bytes)) {
    return Fail(error, "hy4 halotq: tensor '" + tensor +
                           "' byte calculation overflows uint64");
  }
  *codes_bytes = c_bytes;
  *scales_bytes = s_bytes;
  return true;
}

struct ShardRange {
  std::uint64_t start = 0;
  std::uint64_t end = 0;
  std::string label;
};

struct TensorEntry {
  std::string name;
  std::string shard;
  bool is_halotq = false;
  // For halotq
  int v = 0;
  int step_bits = 0;
  std::uint32_t experts = 1;
  std::uint32_t out = 0;
  std::uint32_t in = 0;
  std::uint64_t codes_offset = 0;
  std::uint64_t codes_bytes = 0;
  std::uint64_t scales_offset = 0;
  std::uint64_t scales_bytes = 0;
  // For raw ggml
  int ggml_type = 0;
  std::vector<std::uint64_t> dims;
  std::uint64_t offset = 0;
  std::uint64_t bytes = 0;
};

}  // namespace

std::unique_ptr<Model> Model::LoadHaloTq(const std::string& dir_path,
                                         std::string* error,
                                         std::uint32_t max_context) {
  const std::filesystem::path dir(dir_path);
  const std::filesystem::path manifest_path = dir / "halotq.json";
  std::ifstream mf(manifest_path);
  if (!mf) {
    Fail(error, "hy4 halotq: cannot open " + manifest_path.string());
    return nullptr;
  }
  std::stringstream ss;
  ss << mf.rdbuf();
  const std::string manifest_text = ss.str();
  json::Value manifest;
  try {
    manifest = json::parse(manifest_text);
  } catch (const std::exception& e) {
    Fail(error, std::string("hy4 halotq: invalid halotq.json: ") + e.what());
    return nullptr;
  }
  if (!manifest.is_object()) {
    Fail(error, "hy4 halotq: halotq.json root must be an object");
    return nullptr;
  }
  const std::string format = manifest.member_str("format");
  if (format != "halotq-v1") {
    Fail(error, "hy4 halotq: unsupported manifest format '" + format + "'");
    return nullptr;
  }

  const std::string engram_gguf = manifest.member_str("engram_gguf");
  const json::Value* tensors_val = manifest.find("tensors");
  if (!tensors_val || !tensors_val->is_object()) {
    Fail(error, "hy4 halotq: halotq.json missing tensors");
    return nullptr;
  }

  std::unique_ptr<Model> m(new Model());
  m->max_chunk_ =
      max_context != 0 && max_context <= kWideContext ? kMaxChunk : 4096;
  m->shards_ = std::make_unique<Shards>();

  std::string index_error;
  const auto index = exl3::Pack::Open(dir, &index_error, kEngramIndex);
  if (!index) {
    Fail(error, "hy4 halotq: " + index_error);
    return nullptr;
  }
  if (!ReadConfigFromExl3(*index, &m->config_, &index_error)) {
    Fail(error, "hy4 halotq: " + index_error);
    return nullptr;
  }
  const Config& c = m->config_;

  // Open the disk-backed Engram table.
  std::string engram_identity;
  if (!c.engram_layers.empty()) {
    if (engram_gguf.empty()) {
      Fail(error, "hy4 halotq: halotq.json missing engram_gguf");
      return nullptr;
    }
    // operator/ keeps an absolute engram_gguf as it is.
    const std::filesystem::path engram_path = dir / engram_gguf;
    std::error_code ec;
    if (!std::filesystem::exists(engram_path, ec)) {
      Fail(error, "hy4 halotq: no Engram table at " + engram_path.string() +
                      "; put the GGUF shard with " + std::string(kEngramTable) +
                      " there, or set engram_gguf in halotq.json to its path");
      return nullptr;
    }
    // Parsed from the mapping: GgufReader::OpenFile would also want the other
    // shards of a split GGUF, and only this one is needed.
    std::string map_error;
    const auto engram =
        platform::ReadOnlyMappedFile::Open(engram_path, &map_error);
    if (!engram.valid()) {
      Fail(error,
           "hy4 halotq: cannot map " + engram_path.string() + ": " + map_error);
      return nullptr;
    }
    core::GgufOpenOptions opts;
    opts.allow_unsized_tensors = true;
    const auto er =
        core::GgufReader::OpenMemory(engram.data(), engram.size(), error, opts);
    if (!er)
      return nullptr;
    const auto* t = er->FindTensor(kEngramTable);
    if (!t || t->dimensions.size() != 2 || t->dimensions[0] != c.engram_dim ||
        !t->data) {
      Fail(error, "hy4 halotq: missing per_layer_token_embd.weight");
      return nullptr;
    }
    {
      crypto::Sha256Hasher hash;
      HashSample(hash, engram.data(), engram.size());
      engram_identity = hash.FinishHex();
    }
    const int etype = static_cast<int>(t->type);
    std::uint32_t row_bytes = 0;
    if (etype == HY4_TYPE_F8_E4M3) {
      row_bytes = c.engram_dim;
    } else if (etype == HY4_TYPE_Q5_0 && c.engram_dim % 32 == 0) {
      row_bytes = (c.engram_dim / 32) * 22;
    } else {
      Fail(error,
           "hy4 halotq: unsupported Engram type " + std::to_string(etype));
      return nullptr;
    }
    const auto* data = static_cast<const std::uint8_t*>(t->data);
    const std::uint64_t engram_offset =
        static_cast<std::uint64_t>(data - engram.data());
    if (t->dimensions[1] > (engram.size() - engram_offset) / row_bytes) {
      Fail(error, "hy4 halotq: truncated Engram table " + engram_path.string());
      return nullptr;
    }
    m->engram_type_ = etype;
    m->engram_row_bytes_ = row_bytes;
    m->engram_reader_ =
        EngramReader::Open(engram.PlatformHandle(), engram_offset,
                           t->dimensions[1], row_bytes, error);
    if (!m->engram_reader_) return nullptr;
    m->engram_prime_inv_.resize(c.engram_primes.size(), 0);
    for (std::size_t i = 0; i < c.engram_primes.size(); ++i) {
      if (c.engram_primes[i] >= 2) {
        m->engram_prime_inv_[i] = static_cast<std::uint64_t>(
            (static_cast<unsigned __int128>(1) << 64) / c.engram_primes[i]);
      }
    }
  }

  // Optional Dual-GPU mode: Core + KV + Drafter + hot experts on discrete
  // core_dev_ (e.g. R9700 gfx1201), cold routed MoE experts on integrated
  // Strix Halo (halo_dev_ gfx1151).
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
          if (v >= 0 && v <= 64)
            core_exp_layers = static_cast<std::uint32_t>(v);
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
                     "hy4 halotq: DUAL-GPU enabled (core_dev=%d, halo_dev=%d, "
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
    Fail(error, "hy4 halotq: hipStreamCreate failed");
    return nullptr;
  }

  auto is_halo_expert = [&](std::string_view name) -> bool {
    if (!m->dual_gpu_) return false;
    if (!(name.ends_with(".ffn_gate_exps.weight") ||
          name.ends_with(".ffn_up_exps.weight") ||
          name.ends_with(".ffn_down_exps.weight")))
      return false;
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

  // Parse and strictly validate manifest tensor table BEFORE mapping or
  // allocating any GPU memory.
  std::unordered_map<std::string, TensorEntry> table;
  std::unordered_map<std::string, std::uint32_t> shard_index;
  std::vector<std::string> shard_names;
  std::vector<std::vector<ShardRange>> shard_ranges;
  std::uint64_t total_bytes = 0;

  for (const auto& [name, val] : tensors_val->members()) {
    if (!val.is_object()) {
      Fail(error, "hy4 halotq: tensor '" + name + "' entry must be an object");
      return nullptr;
    }
    TensorEntry e;
    e.name = name;
    e.shard = val.member_str("shard");
    if (e.shard.empty()) {
      Fail(error, "hy4 halotq: tensor '" + name + "' missing shard name");
      return nullptr;
    }
    auto [sit, inserted] =
        shard_index.emplace(e.shard, static_cast<std::uint32_t>(shard_names.size()));
    if (inserted) {
      shard_names.push_back(e.shard);
      shard_ranges.emplace_back();
    }
    const std::uint32_t sidx = sit->second;
    const std::string kind = val.member_str("kind");
    if (kind == "halotq") {
      e.is_halotq = true;
      std::uint32_t v_u32 = 0, sb_u32 = 0;
      if (!RequireU32(val, "v", name, &v_u32, error) ||
          !RequireU32(val, "step_bits", name, &sb_u32, error) ||
          !RequireU32(val, "experts", name, &e.experts, error) ||
          !RequireU32(val, "out", name, &e.out, error) ||
          !RequireU32(val, "in", name, &e.in, error) ||
          !RequireU64(val, "codes_offset", name, &e.codes_offset, error) ||
          !RequireU64(val, "codes_bytes", name, &e.codes_bytes, error) ||
          !RequireU64(val, "scales_offset", name, &e.scales_offset, error) ||
          !RequireU64(val, "scales_bytes", name, &e.scales_bytes, error)) {
        return nullptr;
      }
      e.v = static_cast<int>(v_u32);
      e.step_bits = static_cast<int>(sb_u32);
      std::uint64_t exp_codes = 0, exp_scales = 0;
      if (!ExpectedHaloTqBytes(e.v, e.step_bits, e.experts, e.out, e.in, name,
                               &exp_codes, &exp_scales, error)) {
        return nullptr;
      }
      if (e.codes_bytes != exp_codes) {
        Fail(error, "hy4 halotq: tensor '" + name + "' codes_bytes mismatch: expected " +
                        std::to_string(exp_codes) + ", got " +
                        std::to_string(e.codes_bytes));
        return nullptr;
      }
      if (e.scales_bytes != exp_scales) {
        Fail(error, "hy4 halotq: tensor '" + name + "' scales_bytes mismatch: expected " +
                        std::to_string(exp_scales) + ", got " +
                        std::to_string(e.scales_bytes));
        return nullptr;
      }
      if ((e.codes_offset & 3U) != 0 || (e.scales_offset & 3U) != 0) {
        Fail(error, "hy4 halotq: tensor '" + name + "' offsets must be 4-byte aligned");
        return nullptr;
      }
      if (e.codes_offset > std::numeric_limits<std::uint64_t>::max() - e.codes_bytes ||
          e.scales_offset > std::numeric_limits<std::uint64_t>::max() - e.scales_bytes) {
        Fail(error, "hy4 halotq: tensor '" + name + "' offset+bytes overflow");
        return nullptr;
      }
      shard_ranges[sidx].push_back(
          {e.codes_offset, e.codes_offset + e.codes_bytes, name + ":codes"});
      shard_ranges[sidx].push_back(
          {e.scales_offset, e.scales_offset + e.scales_bytes, name + ":scales"});
      if (!AddU64(total_bytes, e.codes_bytes, &total_bytes) ||
          !AddU64(total_bytes, e.scales_bytes, &total_bytes)) {
        Fail(error, "hy4 halotq: total resident bytes overflow uint64");
        return nullptr;
      }
    } else if (kind == "raw") {
      e.is_halotq = false;
      std::uint32_t gt_u32 = 0;
      if (!RequireU32(val, "ggml_type", name, &gt_u32, error) ||
          !RequireU64(val, "offset", name, &e.offset, error) ||
          !RequireU64(val, "bytes", name, &e.bytes, error)) {
        return nullptr;
      }
      e.ggml_type = static_cast<int>(gt_u32);
      const json::Value* dims_v = val.find("dims");
      if (!dims_v || !dims_v->is_array() || dims_v->items().empty()) {
        Fail(error, "hy4 halotq: raw tensor '" + name + "' missing dims array");
        return nullptr;
      }
      for (const auto& d : dims_v->items()) {
        if (!d.is_number() || d.as_double() <= 0.0 ||
            std::floor(d.as_double()) != d.as_double()) {
          Fail(error, "hy4 halotq: raw tensor '" + name + "' invalid dim value");
          return nullptr;
        }
        e.dims.push_back(static_cast<std::uint64_t>(d.as_double()));
      }
      std::uint64_t exp_bytes = 0;
      if (!ExpectedGgmlBytes(e.ggml_type, e.dims, name, &exp_bytes, error)) {
        return nullptr;
      }
      if (e.bytes != exp_bytes) {
        Fail(error, "hy4 halotq: raw tensor '" + name + "' bytes mismatch: expected " +
                        std::to_string(exp_bytes) + ", got " +
                        std::to_string(e.bytes));
        return nullptr;
      }
      if (e.offset > std::numeric_limits<std::uint64_t>::max() - e.bytes) {
        Fail(error, "hy4 halotq: raw tensor '" + name + "' offset+bytes overflow");
        return nullptr;
      }
      shard_ranges[sidx].push_back({e.offset, e.offset + e.bytes, name});
      if (!AddU64(total_bytes, e.bytes, &total_bytes)) {
        Fail(error, "hy4 halotq: total resident bytes overflow uint64");
        return nullptr;
      }
    } else {
      Fail(error, "hy4 halotq: tensor '" + name + "' unknown kind '" + kind + "'");
      return nullptr;
    }
    if (!table.emplace(name, std::move(e)).second) {
      Fail(error, "hy4 halotq: duplicate tensor '" + name + "'");
      return nullptr;
    }
  }
  if (total_bytes == 0) {
    Fail(error, "hy4 halotq: invalid total resident bytes");
    return nullptr;
  }

  // Open every .htq shard via ReadOnlyMappedFile, validate shard bounds and
  // range non-overlap, and compute a content-bound prompt-cache identity.
  std::vector<platform::ReadOnlyMappedFile> mapped_shards;
  std::vector<core::GgufMappedRegion> regions;
  mapped_shards.reserve(shard_names.size());
  regions.reserve(shard_names.size());
  const json::Value* manifest_shards = manifest.find("shards");

  for (std::size_t sidx = 0; sidx < shard_names.size(); ++sidx) {
    const std::string& sname = shard_names[sidx];
    const std::filesystem::path spath = dir / sname;
    std::string map_err;
    auto mapped = platform::ReadOnlyMappedFile::Open(spath, &map_err);
    if (!mapped.valid()) {
      Fail(error, "hy4 halotq: cannot map " + spath.string() + ": " + map_err);
      return nullptr;
    }
    const std::uint64_t ssize = static_cast<std::uint64_t>(mapped.size());
    if (manifest_shards && manifest_shards->is_object()) {
      if (const json::Value* sm = manifest_shards->find(sname);
          sm && sm->is_object() && sm->find("bytes")) {
        std::uint64_t expected_sz = 0;
        if (!RequireU64(*sm, "bytes", sname, &expected_sz, error)) {
          return nullptr;
        }
        if (expected_sz != ssize) {
          Fail(error, "hy4 halotq: shard '" + sname + "' size mismatch: expected " +
                          std::to_string(expected_sz) + ", got " +
                          std::to_string(ssize));
          return nullptr;
        }
      }
    }
    auto& ranges = shard_ranges[sidx];
    std::sort(ranges.begin(), ranges.end(),
              [](const ShardRange& a, const ShardRange& b) {
                return a.start < b.start;
              });
    for (std::size_t r_i = 0; r_i < ranges.size(); ++r_i) {
      if (ranges[r_i].end > ssize) {
        Fail(error, "hy4 halotq: range '" + ranges[r_i].label +
                        "' exceeds shard '" + sname + "' bounds (" +
                        std::to_string(ranges[r_i].end) + " > " +
                        std::to_string(ssize) + ")");
        return nullptr;
      }
      if (r_i > 0 && ranges[r_i].start < ranges[r_i - 1].end) {
        Fail(error, "hy4 halotq: overlapping ranges in shard '" + sname +
                        "': '" + ranges[r_i - 1].label + "' and '" +
                        ranges[r_i].label + "'");
        return nullptr;
      }
    }
    core::GgufMappedRegion reg;
    reg.data = mapped.data();
    reg.size = mapped.size();
    reg.file_descriptor = mapped.PlatformHandle();
    reg.source_path = spath;
    mapped_shards.push_back(std::move(mapped));
    regions.push_back(std::move(reg));
  }

  // Content-bound identity: hashes manifest text + config.json + Engram index
  // and table + sorted per-shard metadata/samples so changing weights with
  // identical layout always invalidates disk prompt caches without rereading
  // ~75 GiB at startup.
  {
    crypto::Sha256Hasher id_hash;
    auto feed_str = [&](const std::string& s) {
      const std::uint64_t len = s.size();
      id_hash.Update({reinterpret_cast<const std::uint8_t*>(&len), sizeof(len)});
      id_hash.Update({reinterpret_cast<const std::uint8_t*>(s.data()), s.size()});
    };
    feed_str("halotq-identity-v3");
    feed_str(manifest_text);
    feed_str(index->Identity());
    feed_str(engram_identity);
    std::vector<std::size_t> order(shard_names.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return shard_names[a] < shard_names[b];
    });
    for (std::size_t sidx : order) {
      const std::string& sname = shard_names[sidx];
      const auto* base = static_cast<const std::uint8_t*>(regions[sidx].data);
      const std::size_t sz = regions[sidx].size;
      feed_str(sname);
      if (manifest_shards && manifest_shards->is_object()) {
        if (const json::Value* sm = manifest_shards->find(sname);
            sm && sm->is_object()) {
          feed_str(sm->member_str("sha256"));
        }
      }
      HashSample(id_hash, base, sz);
    }
    m->halotq_identity_ = id_hash.FinishHex();
  }

  std::uint64_t halo_total = 0;
  std::uint64_t core_total = 0;
  for (const auto& [tname, te] : table) {
    const std::uint64_t tb =
        te.is_halotq ? (te.codes_bytes + te.scales_bytes) : te.bytes;
    if (is_halo_expert(tname))
      halo_total += tb;
    else
      core_total += tb;
  }
  if (m->dual_gpu_) {
    (void)hipSetDevice(m->halo_dev_);
  }
  gufo::hip::WeightAllocator alloc(m->dual_gpu_ ? halo_total : total_bytes);
  auto upload = gufo::hip::WeightUpload::Create(regions, error);
  if (!upload) return nullptr;
  if (m->dual_gpu_) {
    std::fprintf(stderr,
                 "hy4 halotq: dual-gpu uploading %.2f GiB experts to halo_dev=%d "
                 "(%s) + %.2f GiB core to core_dev=%d\n",
                 halo_total / 1073741824.0, m->halo_dev_,
                 alloc.placement() == gufo::hip::Placement::kMalloc
                     ? "device heap"
                     : "managed",
                 core_total / 1073741824.0, m->core_dev_);
  } else {
    std::fprintf(stderr, "hy4 halotq: uploading %.2f GiB from %s (%s)\n",
                 total_bytes / 1073741824.0, dir_path.c_str(),
                 alloc.placement() == gufo::hip::Placement::kMalloc
                     ? "device heap"
                     : "managed");
  }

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

  auto copy_to_core = [&](const void* src_ptr, std::size_t bytes,
                          void** out_dev, const std::string& label) -> bool {
    if (hipSetDevice(m->core_dev_) != hipSuccess)
      return Fail(error, "hy4 halotq: hipSetDevice(core_dev) failed for " + label);
    void* dev = nullptr;
    if (hipMalloc(&dev, std::max<std::size_t>(bytes, 64)) != hipSuccess)
      return Fail(error, "hy4 halotq: core_dev OOM for " + label);
    m->allocations_.push_back(dev);
    if (core_stage) {
      const auto* src = static_cast<const std::uint8_t*>(src_ptr);
      auto* dst = static_cast<std::uint8_t*>(dev);
      std::size_t off = 0;
      while (off < bytes) {
        const std::size_t chunk =
            std::min<std::size_t>(kCoreStageBytes, bytes - off);
        std::memcpy(core_stage, src + off, chunk);
        if (hipMemcpy(dst + off, core_stage, chunk, hipMemcpyHostToDevice) !=
            hipSuccess)
          return Fail(error, "hy4 halotq: core_dev staged hipMemcpy failed for " + label);
        off += chunk;
      }
    } else if (hipMemcpy(dev, src_ptr, bytes, hipMemcpyHostToDevice) !=
               hipSuccess) {
      return Fail(error, "hy4 halotq: core_dev hipMemcpy failed for " + label);
    }
    m->resident_bytes_ += bytes;
    *out_dev = dev;
    return true;
  };

  auto alloc_dev = [&](void** out, std::size_t bytes) -> bool {
    if (m->dual_gpu_) (void)hipSetDevice(m->halo_dev_);
    if (alloc.Allocate(out, std::max<std::size_t>(bytes, 64)) != hipSuccess)
      return Fail(error, "hy4 halotq: device out of memory");
    if (m->dual_gpu_)
      m->halo_allocations_.push_back(*out);
    else
      m->allocations_.push_back(*out);
    m->resident_bytes_ += bytes;
    return true;
  };

  auto get = [&](const std::string& name, bool required, Tensor* out) -> bool {
    const auto it = table.find(name);
    if (it == table.end()) {
      if (required) Fail(error, "hy4 halotq: missing tensor " + name);
      return !required;
    }
    const TensorEntry& e = it->second;
    const std::uint32_t sidx = shard_index.at(e.shard);
    const auto* region_base =
        static_cast<const std::uint8_t*>(regions[sidx].data);
    const bool to_core = m->dual_gpu_ && !is_halo_expert(name);
    if (e.is_halotq) {
      if (!halotq::ValidMode(e.v, e.step_bits))
        return Fail(error, "hy4 halotq: invalid mode on " + name);
      void* d_codes = nullptr;
      void* d_scales = nullptr;
      if (to_core) {
        if (!copy_to_core(region_base + e.codes_offset, e.codes_bytes, &d_codes,
                          name + ".codes") ||
            !copy_to_core(region_base + e.scales_offset, e.scales_bytes,
                          &d_scales, name + ".scales"))
          return false;
      } else {
        if (!alloc_dev(&d_codes, e.codes_bytes) ||
            !alloc_dev(&d_scales, e.scales_bytes))
          return false;
        if (!upload->Copy(sidx, e.codes_offset, e.codes_bytes, d_codes,
                          error) ||
            !upload->Copy(sidx, e.scales_offset, e.scales_bytes, d_scales,
                          error))
          return false;
      }
      out->type = kTypeHaloTq;
      out->data = nullptr;
      if (e.experts > 1) {
        out->dims = {e.in, e.out, e.experts};
      } else {
        out->dims = {e.in, e.out};
      }
      out->halotq = {static_cast<const std::uint32_t*>(d_codes),
                     static_cast<const float*>(d_scales),
                     e.in,
                     e.out,
                     e.experts,
                     e.v,
                     e.step_bits};
      return true;
    }
    void* dev = nullptr;
    if (to_core) {
      if (!copy_to_core(region_base + e.offset, e.bytes, &dev, name))
        return false;
    } else {
      if (!alloc_dev(&dev, e.bytes)) return false;
      if (!upload->Copy(sidx, e.offset, e.bytes, dev, error)) return false;
    }
    out->data = dev;
    out->type = e.ggml_type;
    out->dims = e.dims;
    return true;
  };

  auto check_moe_exps = [&](const Tensor& t, const std::string& name) -> bool {
    if (t.type == kTypeHaloTq) {
      if (t.halotq.experts != c.n_expert || t.halotq.in != c.n_ff_exp ||
          t.halotq.out != c.n_ff_exp) {
        return Fail(error, "hy4 halotq: MoE tensor '" + name +
                               "' shape mismatch (got experts=" +
                               std::to_string(t.halotq.experts) + ", out=" +
                               std::to_string(t.halotq.out) + ", in=" +
                               std::to_string(t.halotq.in) + ", expected " +
                               std::to_string(c.n_expert) + "x" +
                               std::to_string(c.n_ff_exp) + "x" +
                               std::to_string(c.n_ff_exp) + ")");
      }
    }
    return true;
  };

  auto blk = [](std::uint32_t i, const char* name) {
    return "blk." + std::to_string(i) + "." + name;
  };

  Weights& w = m->weights_;
  bool ok = get("token_embd.weight", true, &w.tok_embd) &&
            get("output.weight", true, &w.output) &&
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
         get(blk(i, "attn_k_b.weight"), true, &l.wk_b) &&
         get(blk(i, "attn_v_b.weight"), true, &l.wv_b) &&
         get(blk(i, "attn_output.weight"), true, &l.wo) &&
         get(blk(i, "attn_gate.weight"), true, &l.attn_gate) &&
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
      ok = get(blk(i, "ffn_gate.weight"), true, &l.ffn_gate) &&
           get(blk(i, "ffn_up.weight"), true, &l.ffn_up) &&
           get(blk(i, "ffn_down.weight"), true, &l.ffn_down);
    } else {
      ok = get(blk(i, "ffn_gate_inp.weight"), true, &l.gate_inp) &&
           get(blk(i, "exp_probs_b.bias"), false, &l.exp_bias) &&
           get(blk(i, "ffn_routed_down.weight"), true, &l.routed_down) &&
           get(blk(i, "ffn_routed_up.weight"), true, &l.routed_up) &&
           get(blk(i, "ffn_gate_exps.weight"), true, &l.gate_exps) &&
           check_moe_exps(l.gate_exps, blk(i, "ffn_gate_exps.weight")) &&
           get(blk(i, "ffn_up_exps.weight"), true, &l.up_exps) &&
           check_moe_exps(l.up_exps, blk(i, "ffn_up_exps.weight")) &&
           get(blk(i, "ffn_down_exps.weight"), true, &l.down_exps) &&
           check_moe_exps(l.down_exps, blk(i, "ffn_down_exps.weight")) &&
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
           get(blk(i, "indexer_compressor_norm.weight"), true,
               &l.idx_comp_norm) &&
           get(blk(i, "indexer.attn_q_b.weight"), true, &l.idx_q_b) &&
           get(blk(i, "indexer.proj.weight"), true, &l.idx_proj);
    }
    if (ok && c.EngramIndex(i) >= 0) {
      ok = get(blk(i, "engram_kv.weight"), true, &l.engram_kv) &&
           get(blk(i, "engram_kv_b.weight"), true, &l.engram_kv_b) &&
           get(blk(i, "engram_gate.weight"), true, &l.engram_gate) &&
           get(blk(i, "engram_lookup_norm.weight"), true,
               &l.engram_lookup_norm) &&
           get(blk(i, "engram_pre_gamma.weight"), true, &l.engram_pre_gamma) &&
           get(blk(i, "engram_hc_scale.weight"), true, &l.engram_hc_scale);
    }
  }

  std::string finish_err;
  if (m->dual_gpu_) {
    (void)hipSetDevice(m->halo_dev_);
  }
  const bool finished = upload->Finish(&finish_err);
  upload.reset();
  if (!ok) return nullptr;
  if (!finished) {
    Fail(error, finish_err);
    return nullptr;
  }

  if (m->dual_gpu_) {
    (void)hipSetDevice(m->halo_dev_);
    if (hipStreamCreateWithFlags(&m->halo_stream_, hipStreamNonBlocking) !=
        hipSuccess)
      return Fail(error, "hy4 halotq: halo_stream creation failed"), nullptr;
    for (hipEvent_t& e : m->ev_to_core_) {
      if (hipEventCreateWithFlags(&e, hipEventDisableTiming) != hipSuccess)
        return Fail(error, "hy4 halotq: ev_to_core creation failed"), nullptr;
    }
    auto halo_alloc = [&](auto** ptr, std::size_t count) -> bool {
      using T = std::remove_pointer_t<std::remove_reference_t<decltype(*ptr)>>;
      const std::size_t bytes = std::max<std::size_t>(count, 1) * sizeof(T);
      void* v = nullptr;
      if (hipMalloc(&v, bytes) != hipSuccess ||
          hipMemset(v, 0, bytes) != hipSuccess)
        return false;
      m->halo_allocations_.push_back(v);
      *ptr = static_cast<T*>(v);
      return true;
    };
    const std::size_t max_n = std::max<std::size_t>(kVecMax, m->max_chunk_);
    const std::size_t slots =
        max_n * std::max<std::size_t>(1, c.n_expert_used);
    m->halo_max_tiles_ =
        hy4_f16_routed_max_tiles(static_cast<std::uint32_t>(slots), c.n_expert);
    const std::size_t plan_ints = std::max<std::size_t>(
        hy4_expert_plan_ints(),
        slots + (c.n_expert + 1) + m->halo_max_tiles_);
    const std::size_t ffn_a_elems =
        slots * std::max<std::size_t>(c.n_ff_exp, c.n_latent);
    const std::size_t ffn_b_elems = slots * c.n_ff_exp;
    const std::size_t ffn_c_elems =
        slots * std::max<std::size_t>(c.n_ff_exp, c.n_latent);
    if (!halo_alloc(&m->halo_latent_, max_n * c.n_latent) ||
        !halo_alloc(&m->halo_ids_, slots) ||
        !halo_alloc(&m->halo_route_w_, slots) ||
        !halo_alloc(&m->halo_route_plan_, plan_ints) ||
        !halo_alloc(&m->halo_ffn_a_, ffn_a_elems) ||
        !halo_alloc(&m->halo_ffn_b_, ffn_b_elems) ||
        !halo_alloc(&m->halo_ffn_c_, ffn_c_elems) ||
        !halo_alloc(&m->halo_moe_, max_n * c.n_latent) ||
        hipDeviceSynchronize() != hipSuccess) {
      Fail(error, "hy4 halotq: halo MoE scratch allocation failed");
      return nullptr;
    }
    (void)hipSetDevice(m->core_dev_);
    const char* stage = std::getenv("HY4_HALO_STAGE");
    if (stage && stage[0] == '1' && stage[1] == '\0' && m->max_chunk_ >= 256) {
      const std::size_t bytes = max_n * c.n_latent * sizeof(std::uint16_t);
      if (hipHostMalloc(&m->halo_stage_, bytes, hipHostMallocPortable) != hipSuccess)
        return Fail(error, "hy4: pinned Halo return allocation failed"), nullptr;
      std::fprintf(stderr, "hy4: pinned Halo return bytes=%zu min_rows=256\n", bytes);
    }
    for (hipEvent_t& e : m->ev_to_halo_) {
      if (e) {
        (void)hipEventDestroy(e);
        e = nullptr;
      }
      if (hipEventCreateWithFlags(&e, hipEventDisableTiming) != hipSuccess)
        return Fail(error, "hy4 halotq: ev_to_halo creation failed"), nullptr;
    }
    // Intra-layer HaloTQ hot-expert cache on core_dev_ (R9700).
    if (m->hot_experts_per_layer_ > 0 && c.n_expert > 0) {
      const std::uint32_t K =
          std::min(m->hot_experts_per_layer_, c.n_expert);
      std::vector<std::vector<std::uint32_t>> hot_ids(c.n_layer);
      std::vector<std::vector<std::pair<std::uint32_t, std::uint64_t>>>
          prof_entries(c.n_layer);
      bool has_profile_counts = false;
      if (const char* pf = std::getenv("HY4_DUAL_HOT_PROFILE")) {
        std::ifstream in(pf);
        std::string line;
        std::uint32_t il = 0;
        while (il < c.n_layer && std::getline(in, line)) {
          std::istringstream iss(line);
          std::string tok;
          while (iss >> tok) {
            const std::size_t col = tok.find(':');
            const std::uint32_t id = static_cast<std::uint32_t>(
                std::strtoul(tok.substr(0, col).c_str(), nullptr, 10));
            std::uint64_t cnt = 0;
            if (col != std::string::npos) {
              cnt = std::strtoull(tok.substr(col + 1).c_str(), nullptr, 10);
              if (cnt > 0) has_profile_counts = true;
            }
            if (id < c.n_expert) prof_entries[il].emplace_back(id, cnt);
          }
          ++il;
        }
        std::fprintf(stderr, "hy4 halotq: loaded hot-expert profile from %s\n",
                     pf);
      }
      const bool adaptive = [&]() {
        const char* ad = std::getenv("HY4_DUAL_HOT_ADAPTIVE");
        return ad && ad[0] != '\0' && ad[0] != '0' && has_profile_counts;
      }();
      std::vector<std::uint32_t> target_k(c.n_layer, K);
      if (adaptive) {
        std::uint32_t moe_layers = 0;
        std::vector<double> layer_tot(c.n_layer, 0.0);
        for (std::uint32_t il = c.n_dense_lead; il < c.n_layer; ++il) {
          if (m->layer_experts_on_core_[il]) continue;
          ++moe_layers;
          for (const auto& [id, cnt] : prof_entries[il])
            layer_tot[il] += static_cast<double>(cnt);
        }
        const std::uint32_t min_k = std::min<std::uint32_t>(16, K);
        for (std::uint32_t il = c.n_dense_lead; il < c.n_layer; ++il)
          target_k[il] = m->layer_experts_on_core_[il] ? 0 : min_k;
        struct Cand {
          double p;
          std::uint32_t il;
        };
        std::vector<Cand> cands;
        cands.reserve(std::size_t{moe_layers} * c.n_expert);
        double uniform_hit = 0.0;
        for (std::uint32_t il = c.n_dense_lead; il < c.n_layer; ++il) {
          if (m->layer_experts_on_core_[il] || layer_tot[il] <= 0.0) continue;
          const auto& pe = prof_entries[il];
          for (std::size_t i = 0; i < pe.size(); ++i) {
            const double p = static_cast<double>(pe[i].second) / layer_tot[il];
            if (i < K) uniform_hit += p;
            if (i >= min_k) cands.push_back({p, il});
          }
        }
        std::sort(cands.begin(), cands.end(),
                  [](const Cand& a, const Cand& b) { return a.p > b.p; });
        std::uint64_t rem =
            std::uint64_t{moe_layers} * (K > min_k ? K - min_k : 0);
        for (const Cand& cand : cands) {
          if (rem == 0) break;
          if (target_k[cand.il] < c.n_expert) {
            ++target_k[cand.il];
            --rem;
          }
        }
        double adapt_hit = 0.0;
        std::uint32_t kmin = c.n_expert, kmax = 0;
        for (std::uint32_t il = c.n_dense_lead; il < c.n_layer; ++il) {
          if (m->layer_experts_on_core_[il]) continue;
          kmin = std::min(kmin, target_k[il]);
          kmax = std::max(kmax, target_k[il]);
          if (layer_tot[il] > 0.0) {
            const auto& pe = prof_entries[il];
            for (std::size_t i = 0; i < pe.size() && i < target_k[il]; ++i)
              adapt_hit += static_cast<double>(pe[i].second) / layer_tot[il];
          }
        }
        if (moe_layers > 0) {
          std::fprintf(stderr,
                       "hy4 halotq: adaptive hot-expert budget (avg K=%u, "
                       "range [%u..%u], est hit %.1f%% -> %.1f%%)\n",
                       K, kmin, kmax, 100.0 * uniform_hit / moe_layers,
                       100.0 * adapt_hit / moe_layers);
        }
      }
      for (std::uint32_t il = c.n_dense_lead; il < c.n_layer; ++il) {
        if (m->layer_experts_on_core_[il]) continue;
        const std::uint32_t lk = target_k[il];
        for (const auto& [id, cnt] : prof_entries[il]) {
          if (hot_ids[il].size() >= lk) break;
          hot_ids[il].push_back(id);
        }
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
        Fail(error, "hy4 halotq: core hot-expert scratch allocation failed");
        return nullptr;
      }
      if (!m->hot_profile_out_.empty()) {
        if (!core_alloc(&m->route_counts_,
                        std::size_t{c.n_layer} * c.n_expert)) {
          Fail(error, "hy4 halotq: route_counts allocation failed");
          return nullptr;
        }
      }
      std::uint64_t hot_bytes_total = 0;
      auto upload_hot_halotq = [&](const std::string& tname,
                                   const std::vector<std::uint32_t>& ids,
                                   Tensor* out) -> bool {
        const auto it = table.find(tname);
        if (it == table.end() || !it->second.is_halotq)
          return Fail(error, "hy4 halotq: missing hot tensor " + tname);
        const TensorEntry& te = it->second;
        const std::uint32_t sidx = shard_index.at(te.shard);
        const auto* base = static_cast<const std::uint8_t*>(regions[sidx].data);
        const std::size_t exp_code_bytes = te.codes_bytes / te.experts;
        const std::size_t exp_scale_bytes = te.scales_bytes / te.experts;
        const std::size_t total_code_bytes = ids.size() * exp_code_bytes;
        const std::size_t total_scale_bytes = ids.size() * exp_scale_bytes;
        std::vector<std::uint8_t> h_codes(total_code_bytes);
        std::vector<std::uint8_t> h_scales(total_scale_bytes);
        for (std::size_t k = 0; k < ids.size(); ++k) {
          const std::size_t eid = ids[k];
          std::memcpy(h_codes.data() + k * exp_code_bytes,
                      base + te.codes_offset + eid * exp_code_bytes,
                      exp_code_bytes);
          std::memcpy(h_scales.data() + k * exp_scale_bytes,
                      base + te.scales_offset + eid * exp_scale_bytes,
                      exp_scale_bytes);
        }
        void* d_codes = nullptr;
        void* d_scales = nullptr;
        if (!copy_to_core(h_codes.data(), total_code_bytes, &d_codes,
                          tname + ".hot_codes") ||
            !copy_to_core(h_scales.data(), total_scale_bytes, &d_scales,
                          tname + ".hot_scales"))
          return false;
        hot_bytes_total += total_code_bytes + total_scale_bytes;
        out->type = kTypeHaloTq;
        out->data = nullptr;
        out->dims = {te.in, te.out, static_cast<std::uint64_t>(ids.size())};
        out->halotq = {static_cast<const std::uint32_t*>(d_codes),
                       static_cast<const float*>(d_scales),
                       te.in,
                       te.out,
                       static_cast<std::uint32_t>(ids.size()),
                       te.v,
                       te.step_bits};
        return true;
      };
      for (std::uint32_t il = c.n_dense_lead; il < c.n_layer; ++il) {
        if (m->layer_experts_on_core_[il]) continue;
        std::vector<std::uint32_t>& ids = hot_ids[il];
        const std::uint32_t lk = target_k[il];
        std::vector<bool> seen(c.n_expert, false);
        for (std::uint32_t id : ids) seen[id] = true;
        for (std::uint32_t id = 0; id < c.n_expert && ids.size() < lk; ++id) {
          if (!seen[id]) {
            ids.push_back(id);
            seen[id] = true;
          }
        }
        std::vector<std::int32_t> hmap(c.n_expert, -1);
        for (std::uint32_t k = 0; k < ids.size(); ++k)
          hmap[ids[k]] = static_cast<std::int32_t>(k);
        Layer& l = w.layers[il];
        if (!core_alloc(&l.hot_map, c.n_expert) ||
            hipMemcpy(l.hot_map, hmap.data(),
                      c.n_expert * sizeof(std::int32_t),
                      hipMemcpyHostToDevice) != hipSuccess) {
          Fail(error, "hy4 halotq: hot_map upload failed");
          return nullptr;
        }
        if (!upload_hot_halotq(blk(il, "ffn_gate_exps.weight"), ids,
                               &l.hot_gate_exps) ||
            !upload_hot_halotq(blk(il, "ffn_up_exps.weight"), ids,
                               &l.hot_up_exps) ||
            !upload_hot_halotq(blk(il, "ffn_down_exps.weight"), ids,
                               &l.hot_down_exps))
          return nullptr;
      }
      std::fprintf(stderr,
                   "hy4 halotq: cached %u hot experts/layer on core_dev=%d "
                   "(%.2f GiB)\n",
                   K, m->core_dev_, hot_bytes_total / 1073741824.0);
    }
  }

  if (!m->AllocScratch(error)) return nullptr;
  std::fprintf(stderr, "hy4 halotq: %.2f GiB resident\n",
               m->resident_bytes_ / 1073741824.0);
  return m;
}

}  // namespace gufo::models::hy4_flash
