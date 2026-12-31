#ifndef HY4FLASH_RUNTIME_HY4_REQUANT_HPP_
#define HY4FLASH_RUNTIME_HY4_REQUANT_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <thread>
#include <vector>

#include "kernels/rocm/hy4_kernels.h"

namespace gufo::models::hy4_flash {

enum class CoreRequantMode {
  kOff,
  kQ6K,
  kQ5K,
  kMixed,  // Q5_K on large attn projections (gate/output/q_b), Q6_K on core FFN/LoRA
};

inline CoreRequantMode ParseCoreRequantMode(const char* env) {
  if (!env || !*env)
    return CoreRequantMode::kOff;
  const std::string_view s(env);
  if (s == "q6_k" || s == "Q6_K" || s == "q6k")
    return CoreRequantMode::kQ6K;
  if (s == "q5_k" || s == "Q5_K" || s == "q5k")
    return CoreRequantMode::kQ5K;
  if (s == "mixed" || s == "MIXED" || s == "smart" || s == "1")
    return CoreRequantMode::kMixed;
  return CoreRequantMode::kOff;
}

inline const char* CoreRequantModeName(CoreRequantMode m) {
  switch (m) {
    case CoreRequantMode::kQ6K:
      return "q6_k";
    case CoreRequantMode::kQ5K:
      return "q5_k";
    case CoreRequantMode::kMixed:
      return "mixed(q5_k+q6_k)";
    case CoreRequantMode::kOff:
    default:
      return "off";
  }
}

/// Returns target HY4_TYPE_* (HY4_TYPE_Q6_K or HY4_TYPE_Q5_K) if this core
/// Q8_0 tensor should be re-quantized at load time, or HY4_TYPE_Q8_0 to keep.
inline int CoreRequantTargetType(CoreRequantMode mode, std::string_view name,
                                 int src_type,
                                 const std::vector<std::uint64_t>& dims) {
  if (mode == CoreRequantMode::kOff || src_type != HY4_TYPE_Q8_0)
    return src_type;
  if (dims.size() < 2 || dims[0] == 0 || (dims[0] % 256) != 0)
    return src_type;
  // Never touch embeddings, LM head, wk_b/wv_b (must be Q8_0), indexer, or engram.
  if (!name.starts_with("blk."))
    return src_type;
  const auto dot2 = name.find('.', 4);
  if (dot2 == std::string_view::npos)
    return src_type;
  const std::string_view suf = name.substr(dot2 + 1);

  const bool large_attn = (suf == "attn_gate.weight" ||
                           suf == "attn_output.weight" ||
                           suf == "attn_q_b.weight");
  const bool other_core =
      (suf == "attn_q_a.weight" || suf == "attn_kv_a_mqa.weight" ||
       suf == "ffn_gate_shexp.weight" || suf == "ffn_up_shexp.weight" ||
       suf == "ffn_down_shexp.weight" || suf == "ffn_routed_down.weight" ||
       suf == "ffn_routed_up.weight" || suf == "ffn_gate.weight" ||
       suf == "ffn_up.weight" || suf == "ffn_down.weight");

  if (!large_attn && !other_core)
    return src_type;
  if (mode == CoreRequantMode::kQ6K)
    return HY4_TYPE_Q6_K;
  if (mode == CoreRequantMode::kQ5K)
    return HY4_TYPE_Q5_K;
  // Mixed: Q5_K on the huge attention projections, Q6_K on LoRA + shared FFN.
  return large_attn ? HY4_TYPE_Q5_K : HY4_TYPE_Q6_K;
}

namespace detail {

inline float F16ToF32(std::uint16_t h) {
  _Float16 f;
  std::memcpy(&f, &h, sizeof(f));
  return static_cast<float>(f);
}

inline std::uint16_t F32ToF16(float x) {
  const _Float16 f = static_cast<_Float16>(x);
  std::uint16_t h;
  std::memcpy(&h, &f, sizeof(h));
  return h;
}

inline void Decode8xQ8_0(const std::uint8_t* src, float out[256]) {
  for (int b = 0; b < 8; ++b) {
    const std::uint8_t* p = src + b * 34;
    std::uint16_t d_bits;
    std::memcpy(&d_bits, p, 2);
    const float d = F16ToF32(d_bits);
    const auto* q = reinterpret_cast<const std::int8_t*>(p + 2);
    float* dst = out + b * 32;
    for (int i = 0; i < 32; ++i)
      dst[i] = d * static_cast<float>(q[i]);
  }
}

inline void QuantizeBlockQ6K(const float x[256], std::uint8_t out[210]) {
  std::memset(out, 0, 210);
  float sb_scale[16];
  float max_sb = 0.0f;
  for (int ib = 0; ib < 16; ++ib) {
    float amax = 0.0f;
    for (int j = 0; j < 16; ++j)
      amax = std::max(amax, std::fabs(x[ib * 16 + j]));
    sb_scale[ib] = amax / 31.0f;
    max_sb = std::max(max_sb, sb_scale[ib]);
  }
  const float d_f32 = max_sb / 127.0f;
  const std::uint16_t d_bits = F32ToF16(d_f32);
  const float d_eff = F16ToF32(d_bits);
  std::memcpy(out + 208, &d_bits, 2);

  std::uint8_t q[256];
  auto* sc = reinterpret_cast<std::int8_t*>(out + 192);
  for (int ib = 0; ib < 16; ++ib) {
    int isc = (d_eff > 0.0f)
                  ? static_cast<int>(std::lrintf(sb_scale[ib] / d_eff))
                  : 0;
    isc = std::clamp(isc, -127, 127);
    sc[ib] = static_cast<std::int8_t>(isc);
    const float eff = d_eff * static_cast<float>(isc);
    const float inv = (eff != 0.0f) ? (1.0f / eff) : 0.0f;
    for (int j = 0; j < 16; ++j) {
      int v = static_cast<int>(std::lrintf(x[ib * 16 + j] * inv)) + 32;
      q[ib * 16 + j] = static_cast<std::uint8_t>(std::clamp(v, 0, 63));
    }
  }

  std::uint8_t* ql = out;
  std::uint8_t* qh = out + 128;
  for (int n = 0; n < 2; ++n) {
    const std::uint8_t* qn = q + n * 128;
    std::uint8_t* qln = ql + n * 64;
    std::uint8_t* qhn = qh + n * 32;
    for (int l = 0; l < 32; ++l) {
      const std::uint8_t q1 = qn[l + 0];
      const std::uint8_t q2 = qn[l + 32];
      const std::uint8_t q3 = qn[l + 64];
      const std::uint8_t q4 = qn[l + 96];
      qln[l] = static_cast<std::uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
      qln[l + 32] =
          static_cast<std::uint8_t>((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4));
      qhn[l] = static_cast<std::uint8_t>(((q1 >> 4) & 3u) |
                                         (((q2 >> 4) & 3u) << 2) |
                                         (((q3 >> 4) & 3u) << 4) |
                                         (((q4 >> 4) & 3u) << 6));
    }
  }
}

inline void QuantizeBlockQ5K(const float x[256], std::uint8_t out[176]) {
  std::memset(out, 0, 176);
  float sb_sc[8];
  float sb_mn[8];
  float max_sc = 0.0f;
  float max_mn = 0.0f;
  for (int j = 0; j < 8; ++j) {
    float vmin = 0.0f;
    float vmax = 0.0f;
    for (int l = 0; l < 32; ++l) {
      const float v = x[j * 32 + l];
      vmin = std::min(vmin, v);
      vmax = std::max(vmax, v);
    }
    sb_mn[j] = -vmin;
    sb_sc[j] = (vmax - vmin) / 31.0f;
    max_sc = std::max(max_sc, sb_sc[j]);
    max_mn = std::max(max_mn, sb_mn[j]);
  }
  const std::uint16_t d_bits = F32ToF16(max_sc / 63.0f);
  const std::uint16_t dmin_bits = F32ToF16(max_mn / 63.0f);
  const float d_eff = F16ToF32(d_bits);
  const float dmin_eff = F16ToF32(dmin_bits);
  std::memcpy(out + 0, &d_bits, 2);
  std::memcpy(out + 2, &dmin_bits, 2);

  std::uint8_t qsc[8];
  std::uint8_t qmn[8];
  for (int j = 0; j < 8; ++j) {
    int s = (d_eff > 0.0f) ? static_cast<int>(std::lrintf(sb_sc[j] / d_eff)) : 0;
    int m = (dmin_eff > 0.0f)
                ? static_cast<int>(std::lrintf(sb_mn[j] / dmin_eff))
                : 0;
    qsc[j] = static_cast<std::uint8_t>(std::clamp(s, 0, 63));
    qmn[j] = static_cast<std::uint8_t>(std::clamp(m, 0, 63));
  }
  std::uint8_t* scales = out + 4;
  for (int j = 0; j < 4; ++j) {
    scales[j] = qsc[j];
    scales[j + 4] = qmn[j];
  }
  for (int j = 4; j < 8; ++j) {
    scales[j + 4] =
        static_cast<std::uint8_t>((qsc[j] & 0x0Fu) | ((qmn[j] & 0x0Fu) << 4));
    scales[j - 4] |= static_cast<std::uint8_t>((qsc[j] >> 4) << 6);
    scales[j] |= static_cast<std::uint8_t>((qmn[j] >> 4) << 6);
  }

  std::uint8_t* qh = out + 16;
  std::uint8_t* qs = out + 48;
  for (int j = 0; j < 8; ++j) {
    const float eff_sc = d_eff * static_cast<float>(qsc[j]);
    const float eff_mn = dmin_eff * static_cast<float>(qmn[j]);
    const float inv = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
    const int pair = j / 2;
    const int shift = 4 * (j % 2);
    for (int l = 0; l < 32; ++l) {
      int v = static_cast<int>(std::lrintf((x[j * 32 + l] + eff_mn) * inv));
      const std::uint8_t q = static_cast<std::uint8_t>(std::clamp(v, 0, 31));
      qs[pair * 32 + l] |= static_cast<std::uint8_t>((q & 0x0Fu) << shift);
      if (q & 0x10u)
        qh[l] |= static_cast<std::uint8_t>(1u << j);
    }
  }
}

}  // namespace detail

/// Re-quantizes a Q8_0 tensor (multiple of 256 values) into Q6_K or Q5_K in
/// parallel across CPU threads.
inline std::vector<std::uint8_t> RequantizeQ8_0(const void* src_ptr,
                                                std::size_t src_bytes,
                                                int dst_type) {
  const std::size_t n_super = src_bytes / (8u * 34u);
  const std::size_t dst_block = (dst_type == HY4_TYPE_Q5_K) ? 176u : 210u;
  std::vector<std::uint8_t> dst(n_super * dst_block);
  const auto* src = static_cast<const std::uint8_t*>(src_ptr);

  const unsigned hw = std::thread::hardware_concurrency();
  const std::size_t n_threads =
      std::min<std::size_t>(std::max<unsigned>(1u, hw),
                            std::max<std::size_t>(1u, n_super / 2048u));

  auto worker = [&](std::size_t first, std::size_t last) {
    float buf[256];
    for (std::size_t b = first; b < last; ++b) {
      detail::Decode8xQ8_0(src + b * (8u * 34u), buf);
      if (dst_type == HY4_TYPE_Q5_K)
        detail::QuantizeBlockQ5K(buf, dst.data() + b * 176u);
      else
        detail::QuantizeBlockQ6K(buf, dst.data() + b * 210u);
    }
  };

  if (n_threads <= 1) {
    worker(0, n_super);
  } else {
    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    const std::size_t chunk = (n_super + n_threads - 1) / n_threads;
    for (std::size_t t = 0; t < n_threads; ++t) {
      const std::size_t lo = t * chunk;
      const std::size_t hi = std::min(n_super, lo + chunk);
      if (lo < hi)
        threads.emplace_back(worker, lo, hi);
    }
    for (auto& th : threads)
      th.join();
  }
  return dst;
}

}  // namespace gufo::models::hy4_flash

#endif  // HY4FLASH_RUNTIME_HY4_REQUANT_HPP_
