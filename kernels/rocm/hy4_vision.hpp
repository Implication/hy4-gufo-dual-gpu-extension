#ifndef HY4FLASH_KERNELS_ROCM_HY4_VISION_HPP_
#define HY4FLASH_KERNELS_ROCM_HY4_VISION_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

// The kernels of Hy4 Flash's vision tower and merger (runtime/hy4_vision.cpp).
// They work on whole tiles of 64 rows and also compute the rows that pad an
// image, whose values nothing depends on: these must only be finite. Launch
// errors stay in hipGetLastError().
namespace gufo::models::hy4_flash::vision {

constexpr std::uint32_t kHidden = 1152;
constexpr std::uint32_t kHeads = 16;
constexpr std::uint32_t kHeadDim = 72;
constexpr std::uint32_t kFfn = 4304;
constexpr std::uint32_t kMergeHidden = kHidden * 4;
constexpr std::uint32_t kPatchPixels = 16 * 16 * 3;

constexpr __host__ __device__ std::uint32_t PaddedRows(std::uint32_t rows) {
  return (rows + 63U) / 64U * 64U;
}
constexpr __host__ __device__ std::uint32_t PaddedChannels(
    std::uint32_t channels) {
  return (channels + 63U) / 64U * 64U;
}

// Rows [first, first + count) of packed activations, which are FP16 fragments
// of 16 rows and 16 columns: [column/16][row/16][column%16/8][row%16][8].
// `total` is a multiple of 64 and `first` one of 16.
struct Rows {
  std::uint32_t first, count, total;
};
// Queries, keys and values of a head are fragments of 80 columns for its 72
// channels.
constexpr std::uint32_t kHeadColumns = 80;
constexpr std::size_t HeadBytes(std::uint32_t total_rows) {
  return std::size_t{total_rows} * kHeadColumns * 2;
}
// Index in the residual, which is FP32: [row/16][column/4][row%16][4].
constexpr __host__ __device__ std::size_t HiddenIndex(std::size_t row,
                                                      std::size_t column) {
  return row / 16 * 16 * kHidden + column / 4 * 64 + row % 16 * 4 + column % 4;
}

// kQkv is the queries', keys' and values' projections one after the other,
// kMerge the 2x2 convolution [channels][kHidden][2][2].
enum class Weights { kPlain, kQkv, kMerge };
// Packs a [channels][inner] projection, BF16 or FP32, to FP16 fragments of
// PaddedChannels(channels) rows, and its bias.
void LaunchPackWeights(const std::uint16_t* bf16, std::uint16_t* packed,
                       std::uint32_t channels, std::uint32_t inner,
                       Weights kind, hipStream_t stream);
void LaunchPackWeights(const float* weight, std::uint16_t* packed,
                       std::uint32_t channels, std::uint32_t inner,
                       Weights kind, hipStream_t stream);
void LaunchPackBias(const float* bias, float* packed, std::uint32_t channels,
                    hipStream_t stream);

// Where a patch is in its image, in patches. The four patches of a merged row
// are adjacent rows: top left, top right, bottom left, bottom right.
struct PatchPosition {
  std::uint16_t y, x;
};
// The learned positions [side][side][kHidden], and how far apart two patches
// are among them.
struct PositionGrid {
  const float* values;
  std::uint32_t side;
  float scale_y, scale_x;
};
// Projects the patches of an RGB8 image of height x width patches and adds the
// interpolated positions. The weights are [kHidden][16][16][3]; the bias
// includes 1/255 of their sum.
void LaunchPatches(const std::uint8_t* pixels, const std::uint16_t* weight,
                   const float* bias, PositionGrid grid,
                   const PatchPosition* patches, float* hidden,
                   std::uint32_t height, std::uint32_t width,
                   hipStream_t stream);

// A LayerNorm of kHidden columns; without a bias, the merger's RMSNorm, after
// which every four rows make one row of kMergeHidden columns, of
// PaddedRows(total / 4).
struct Norm {
  const float* weight;
  const float* bias;
};
// Normalizes rows of the residual into packed activations.
void LaunchNorm(const float* hidden, Norm norm, std::uint16_t* output,
                Rows rows, hipStream_t stream);

// Queries, keys and values of all heads.
void LaunchQkv(const std::uint16_t* weight, const float* bias,
               const std::uint16_t* input, void* qkv, std::uint32_t rows,
               hipStream_t stream);
// Attention among the rows of an image, into packed activations.
void LaunchAttention(const void* qkv, std::uint16_t* output, Rows image,
                     hipStream_t stream);

// A projection of `rows` and its GELU (erf), packed as PaddedRows(rows.count)
// rows of their own.
void LaunchActivated(const std::uint16_t* weight, const float* bias,
                     const std::uint16_t* input, Rows rows,
                     std::uint16_t* output, std::uint32_t channels,
                     std::uint32_t inner, hipStream_t stream);
// Adds a projection of `rows` to the rows of the residual from `first` on.
void LaunchResidual(const std::uint16_t* weight, const float* bias,
                    const std::uint16_t* input, Rows rows, float* hidden,
                    std::uint32_t first, std::uint32_t inner,
                    hipStream_t stream);
// A projection of `rows` in row-major FP32, with `newline` after every `line`
// rows.
void LaunchLines(const std::uint16_t* weight, const float* bias,
                 const float* newline, const std::uint16_t* input, Rows rows,
                 float* output, std::uint32_t channels, std::uint32_t inner,
                 std::uint32_t line, hipStream_t stream);

}  // namespace gufo::models::hy4_flash::vision

#endif  // HY4FLASH_KERNELS_ROCM_HY4_VISION_HPP_
