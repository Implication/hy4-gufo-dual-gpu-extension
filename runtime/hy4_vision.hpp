#ifndef HY4FLASH_RUNTIME_HY4_VISION_HPP_
#define HY4FLASH_RUNTIME_HY4_VISION_HPP_

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace gufo::models::hy4_flash {

/// Device rows [rows][width] of FP32 language-model input embeddings.
class DeviceRows {
public:
  DeviceRows(float* data, std::uint32_t rows, std::uint32_t width)
      : data_(data), rows_(rows), width_(width) {}
  ~DeviceRows();
  DeviceRows(const DeviceRows&) = delete;
  DeviceRows& operator=(const DeviceRows&) = delete;
  [[nodiscard]] const float* data() const { return data_; }
  [[nodiscard]] std::uint32_t rows() const { return rows_; }
  [[nodiscard]] std::uint32_t width() const { return width_; }

private:
  float* data_;
  std::uint32_t rows_;
  std::uint32_t width_;
};

/// Hy4 Flash's vision tower and merger from the `mmproj` BF16 GGUF
/// (docs/PLAN.md, decision 19), with FP16 operands and FP32 sums and residual:
/// an image whose sides are multiples of kFactor becomes
/// (h / kFactor) * (w / kFactor + 1) rows.
class VisionEncoder {
public:
  static constexpr std::uint32_t kPatch = 16;
  static constexpr std::uint32_t kMerge = 2;
  static constexpr std::uint32_t kFactor = kPatch * kMerge;

  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  /// `out_width` is the language model's hidden size; work runs on `stream`.
  /// In dual-GPU mode, pass `device` (e.g. Halo gfx1151) and `core_device` so
  /// the gfx11-only vision kernels run on `device` and encoded rows are copied
  /// back to `core_device`.
  [[nodiscard]] static std::unique_ptr<VisionEncoder> Load(
      const std::string& path, std::uint32_t out_width, hipStream_t stream,
      std::string* error, int device = -1, int core_device = -1);
  /// SHA-256 (hex) of the GGUF file, computed once.
  [[nodiscard]] const std::string& Identity() const;
  [[nodiscard]] std::uint64_t ResidentBytes() const { return resident_bytes_; }

  /// Encodes RGB8 pixels [height][width][3]; both sides multiples of
  /// kFactor. Calls are serialized by the caller.
  [[nodiscard]] std::shared_ptr<const DeviceRows> Encode(
      const std::uint8_t* rgb, std::uint32_t width, std::uint32_t height,
      std::string* error);

private:
  // A projection's FP16 fragments and FP32 bias (kernels/rocm/hy4_vision.hpp).
  struct Projection {
    std::uint16_t* weight = nullptr;
    float* bias = nullptr;
  };
  struct Norm {
    float* weight = nullptr;
    float* bias = nullptr;
  };
  struct Layer {
    Norm attention_norm, ffn_norm;
    Projection qkv, out, up, down;
  };
  VisionEncoder() = default;

  std::string path_;
  mutable std::once_flag identity_once_;
  mutable std::string identity_;
  std::uint32_t out_width_ = 0;
  hipStream_t stream_ = nullptr;
  int device_ = -1;
  int core_device_ = -1;
  bool owns_stream_ = false;
  Projection patch_, merge_, project_;
  std::vector<Layer> layers_;
  float* positions_ = nullptr;   // [grid][grid][hidden]
  std::uint32_t grid_ = 0;       // learned position grid side
  float* merge_norm_ = nullptr;  // [hidden]
  float* newline_ = nullptr;     // [out_width]
  void* weights_ = nullptr;      // the allocation all of them are in
  std::uint64_t resident_bytes_ = 0;
};

}  // namespace gufo::models::hy4_flash

#endif  // HY4FLASH_RUNTIME_HY4_VISION_HPP_
