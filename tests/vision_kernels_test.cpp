// The vision tower's kernels (kernels/rocm/hy4_vision.hpp) against plain FP64
// loops over the tensors of the reference implementation, for images that end
// inside a tile of rows. Adapted from Gufo's Qwen vision tests (UPSTREAM.md).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "kernels/rocm/hy4_vision.hpp"

namespace {
using namespace gufo::models::hy4_flash::vision;
using Matrix = std::vector<double>;

hipStream_t stream;
std::mt19937 random_bits(2582);

void Check(hipError_t error) {
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}

template<class T>
class Device {
public:
  explicit Device(std::size_t size) : size_(size) {
    Check(hipMalloc(&data_, std::max<std::size_t>(size, 1) * sizeof(T)));
    // What a kernel must not read shows up as NaN.
    Check(hipMemset(data_, 0xff, size * sizeof(T)));
  }
  explicit Device(const std::vector<T>& host) : Device(host.size()) {
    Check(hipMemcpy(data_, host.data(), size_ * sizeof(T),
                    hipMemcpyHostToDevice));
  }
  ~Device() { (void)hipFree(data_); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  [[nodiscard]] T* data() const { return static_cast<T*>(data_); }
  [[nodiscard]] std::vector<T> Read() const {
    Check(hipGetLastError());
    Check(hipStreamSynchronize(stream));
    std::vector<T> host(size_);
    Check(hipMemcpy(host.data(), data_, size_ * sizeof(T),
                    hipMemcpyDeviceToHost));
    return host;
  }

private:
  std::size_t size_;
  void* data_{nullptr};
};

std::uint16_t Bits(double x) {
  const auto half = static_cast<_Float16>(x);
  std::uint16_t bits;
  std::memcpy(&bits, &half, sizeof(bits));
  return bits;
}
double Half(std::uint16_t bits) {
  _Float16 half;
  std::memcpy(&half, &bits, sizeof(bits));
  return static_cast<double>(half);
}

// Calls f with 0 to count - 1 on every core.
template<class F>
void Parallel(std::size_t count, const F& f) {
  const std::size_t threads = std::max(1U, std::thread::hardware_concurrency());
  std::vector<std::jthread> workers;
  for (std::size_t t = 0; t < threads; ++t)
    workers.emplace_back([&, t] {
      for (std::size_t i = t; i < count; i += threads)
        f(i);
    });
}

// Values that FP16 represents exactly.
Matrix Normal(std::size_t size, double deviation) {
  std::normal_distribution<float> normal(0, static_cast<float>(deviation));
  Matrix values(size);
  for (auto& value : values)
    value = Half(Bits(normal(random_bits)));
  return values;
}
std::vector<float> Floats(const Matrix& values) {
  return {values.begin(), values.end()};
}
// Rounds a weight to BF16, and `values` with it.
std::vector<std::uint16_t> Bf16(Matrix& values) {
  std::vector<std::uint16_t> bits(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    const auto word =
        std::bit_cast<std::uint32_t>(static_cast<float>(values[i]));
    bits[i] = static_cast<std::uint16_t>(word >> 16);
    values[i] = std::bit_cast<float>(word & 0xffff0000U);
  }
  return bits;
}

// Where [row][column] is in packed activations.
std::size_t At(std::uint32_t rows, std::size_t row, std::size_t column) {
  return (column / 16 * PaddedRows(rows) + row / 16 * 16) * 16 +
         column % 16 / 8 * 128 + row % 16 * 8 + column % 8;
}
std::vector<std::uint16_t> Packed(const Matrix& values, std::size_t columns) {
  const auto rows = values.size() / columns;
  // Unused rows are infinite, so that reading them back shows.
  std::vector<std::uint16_t> packed(
      std::size_t{PaddedRows(rows)} * ((columns + 15) / 16 * 16), 0x7c00);
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t c = 0; c < columns; ++c)
      packed[At(rows, r, c)] = Bits(values[r * columns + c]);
  return packed;
}
// The rows of the residual, whose padding stays finite.
std::vector<float> Tiled(const Matrix& rows) {
  std::vector<float> tiled(std::size_t{PaddedRows(rows.size() / kHidden)} *
                           kHidden);
  for (std::size_t i = 0; i < rows.size(); ++i)
    tiled[HiddenIndex(i / kHidden, i % kHidden)] = static_cast<float>(rows[i]);
  return tiled;
}
Matrix Untiled(const std::vector<float>& tiled, std::size_t rows) {
  Matrix values(rows * kHidden);
  for (std::size_t i = 0; i < values.size(); ++i)
    values[i] = tiled[HiddenIndex(i / kHidden, i % kHidden)];
  return values;
}
Matrix Unpacked(const std::vector<std::uint16_t>& packed, std::size_t rows,
                std::size_t columns) {
  Matrix values(rows * columns);
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t c = 0; c < columns; ++c)
      values[r * columns + c] = Half(packed[At(rows, r, c)]);
  return values;
}

void Expect(const std::string& name, const Matrix& actual,
            const Matrix& expected, double limit) {
  if (actual.size() != expected.size())
    throw std::runtime_error(name + ": wrong size");
  double error = 0, norm = 0, worst = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double d = actual[i] - expected[i];
    if (!std::isfinite(d))
      throw std::runtime_error(name + ": not finite at " + std::to_string(i));
    error += d * d;
    norm += expected[i] * expected[i];
    worst = std::max(worst, std::abs(d));
  }
  const double relative = std::sqrt(error / norm);
  const double root = std::sqrt(norm / static_cast<double>(actual.size()));
  std::printf("%-34s relative L2 %.2e, worst %.2e of the RMS\n", name.c_str(),
              relative, worst / root);
  if (relative > limit || worst > 60 * limit * root)
    throw std::runtime_error(name + ": too far from the reference");
}

// output = input * weight^T + bias.
Matrix Linear(const Matrix& input, const Matrix& weight, const Matrix& bias,
              std::size_t inner) {
  const auto rows = input.size() / inner, channels = bias.size();
  Matrix output(rows * channels);
  Parallel(rows, [&](std::size_t r) {
    for (std::size_t c = 0; c < channels; ++c) {
      double sum = bias[c];
      for (std::size_t k = 0; k < inner; ++k)
        sum += input[r * inner + k] * weight[c * inner + k];
      output[r * channels + c] = sum;
    }
  });
  return output;
}

std::vector<PatchPosition> Positions(std::uint32_t height,
                                     std::uint32_t width) {
  std::vector<PatchPosition> positions;
  for (std::uint32_t i = 0; i < height * width; ++i)
    positions.push_back(
        {static_cast<std::uint16_t>(i / 4 / (width / 2) * 2 + i % 4 / 2),
         static_cast<std::uint16_t>(i / 4 % (width / 2) * 2 + i % 2)});
  positions.resize(PaddedRows(height * width), positions.back());
  return positions;
}

struct Layer {
  Matrix weight, bias;
  Device<std::uint16_t> packed_weight;
  Device<float> packed_bias;
  Layer(std::uint32_t channels, std::uint32_t inner, Weights kind)
      : weight(Normal(std::size_t{channels} * inner, 1 / std::sqrt(inner))),
        bias(Normal(channels, 0.5)),
        packed_weight(std::size_t{PaddedChannels(channels)} * inner),
        packed_bias(PaddedChannels(channels)) {
    const Device<std::uint16_t> source(Bf16(weight));
    const Device<float> source_bias(Floats(bias));
    LaunchPackWeights(source.data(), packed_weight.data(), channels, inner,
                      kind, stream);
    LaunchPackBias(source_bias.data(), packed_bias.data(), channels, stream);
    Check(hipStreamSynchronize(stream));
  }
};

// The merger's norm keeps the mean and has no bias.
void TestNorm(std::uint32_t rows, bool merge) {
  const auto input = Normal(std::size_t{rows} * kHidden, 3.0);
  const auto weight = Normal(kHidden, 1.0), bias = Normal(kHidden, 1.0);
  Matrix expected(input.size());
  for (std::size_t r = 0; r < rows; ++r) {
    double mean = 0, variance = 0;
    for (std::size_t c = 0; c < kHidden; ++c)
      mean += merge ? 0.0 : input[r * kHidden + c] / kHidden;
    for (std::size_t c = 0; c < kHidden; ++c)
      variance += std::pow(input[r * kHidden + c] - mean, 2) / kHidden;
    for (std::size_t c = 0; c < kHidden; ++c)
      expected[r * kHidden + c] = (input[r * kHidden + c] - mean) /
                                      std::sqrt(variance + 1e-5) * weight[c] +
                                  (merge ? 0.0 : bias[c]);
  }
  const std::size_t columns = merge ? kMergeHidden : kHidden;
  const std::uint32_t total = PaddedRows(rows);
  const Device<float> x(Tiled(input)), w(Floats(weight)), b(Floats(bias));
  const Device<std::uint16_t> y(
      std::size_t{merge ? PaddedRows(total / 4) : total} * columns);
  // Two launches, as for the parts of an image.
  const std::uint32_t split = std::min(rows, 64U);
  const Norm norm{w.data(), merge ? nullptr : b.data()};
  LaunchNorm(x.data(), norm, y.data(), {0, split, total}, stream);
  if (split < rows)
    LaunchNorm(x.data(), norm, y.data(), {split, rows - split, total}, stream);
  const auto actual = y.Read();
  Matrix unpacked(expected.size());
  const std::size_t stride = merge ? total / 4 : total;
  for (std::size_t i = 0; i < unpacked.size(); ++i)
    unpacked[i] = Half(actual[At(stride, i / columns, i % columns)]);
  Expect((merge ? "merging norm " : "norm ") + std::to_string(rows), unpacked,
         expected, 5e-4);
}

void TestProjections(std::uint32_t rows, std::uint32_t channels,
                     std::uint32_t inner) {
  const Layer layer(channels, inner, Weights::kPlain);
  const auto input = Normal(std::size_t{rows} * inner, 1.0);
  const auto expected = Linear(input, layer.weight, layer.bias, inner);
  const Device<std::uint16_t> x(Packed(input, inner));
  const auto shape = std::to_string(rows) + " x " + std::to_string(channels) +
                     " x " + std::to_string(inner);
  const Rows all{0, rows, PaddedRows(rows)};
  if (rows % 5 == 0) {
    // Lines of five rows and a newline.
    const std::uint32_t lines = rows / 5;
    const auto newline = Normal(channels, 1.0);
    const Device<float> n(Floats(newline));
    const Device<float> y(std::size_t{rows + lines} * channels);
    LaunchLines(layer.packed_weight.data(), layer.packed_bias.data(), n.data(),
                x.data(), all, y.data(), channels, inner, 5, stream);
    const auto actual = y.Read();
    Matrix with_newlines;
    for (std::size_t line = 0; line < lines; ++line) {
      const auto* from = &expected[line * 5 * channels];
      with_newlines.insert(with_newlines.end(), from,
                           from + std::size_t{5} * channels);
      with_newlines.insert(with_newlines.end(), newline.begin(), newline.end());
    }
    Expect("lines " + shape, {actual.begin(), actual.end()}, with_newlines,
           2e-5);
  }
  if (channels == kHidden) {
    // From part of the input to other rows of the residual.
    const std::uint32_t skipped = rows > 64 ? 64 : 0;
    const auto before = Normal(std::size_t{rows} * kHidden, 1.0);
    const Device<float> y(Tiled(before));
    LaunchResidual(layer.packed_weight.data(), layer.packed_bias.data(),
                   x.data(), {skipped, rows - skipped, PaddedRows(rows)},
                   y.data(), 0, inner, stream);
    auto sum = before;
    for (std::size_t i = 0; i < std::size_t{rows - skipped} * kHidden; ++i)
      sum[i] += expected[i + std::size_t{skipped} * kHidden];
    const auto computed = std::size_t{rows - skipped} * kHidden;
    auto actual = Untiled(y.Read(), rows);
    actual.resize(computed);
    sum.resize(computed);
    Expect("residual " + shape, actual, sum, 2e-5);
  }
  const Device<std::uint16_t> y(std::size_t{PaddedRows(rows)} *
                                PaddedChannels(channels));
  LaunchActivated(layer.packed_weight.data(), layer.packed_bias.data(),
                  x.data(), all, y.data(), channels, inner, stream);
  auto activated = expected;
  for (auto& v : activated)
    v *= (1 + std::erf(v / std::numbers::sqrt2)) / 2;
  Expect("GELU " + shape, Unpacked(y.Read(), rows, channels), activated, 5e-4);
}

// The 2x2 convolution of the merger, whose weights [channels][kHidden][2][2]
// meet rows of four patches one after the other.
void TestMerge() {
  constexpr std::uint32_t kRows = 70, kChannels = 256;
  auto weight = Normal(std::size_t{kChannels} * kMergeHidden, 0.015);
  const auto bias = Normal(kChannels, 0.5);
  const auto patches = Normal(std::size_t{kRows} * kMergeHidden, 1.0);
  Matrix input(patches.size());
  for (std::size_t r = 0; r < kRows; ++r)
    for (std::size_t i = 0; i < kMergeHidden; ++i)
      input[r * kMergeHidden + i] = patches[(r * 4 + i % 4) * kHidden + i / 4];
  auto expected = Linear(input, weight, bias, kMergeHidden);
  for (auto& v : expected)
    v *= (1 + std::erf(v / std::numbers::sqrt2)) / 2;
  const Device<float> source(Floats(weight)), source_bias(Floats(bias));
  const Device<std::uint16_t> w(weight.size());
  const Device<float> b(kChannels);
  LaunchPackWeights(source.data(), w.data(), kChannels, kMergeHidden,
                    Weights::kMerge, stream);
  LaunchPackBias(source_bias.data(), b.data(), kChannels, stream);
  const Device<std::uint16_t> x(Packed(patches, kMergeHidden));
  const Device<std::uint16_t> y(std::size_t{PaddedRows(kRows)} * kChannels);
  LaunchActivated(w.data(), b.data(), x.data(), {0, kRows, PaddedRows(kRows)},
                  y.data(), kChannels, kMergeHidden, stream);
  Expect("merge", Unpacked(y.Read(), kRows, kChannels), expected, 5e-4);
}

constexpr double kScale = std::numbers::log2e / 8.48528137423857;
// Where a value is in the packed queries, keys and values of `rows` rows.
std::size_t HeadAt(std::uint32_t rows, int part, std::size_t head,
                   std::size_t row, std::size_t channel) {
  std::size_t fragment_row = row % 16, column = channel;
  if (part == 2) {
    // Transposed, with the halves of the rows of channels 8 to 15 swapped.
    column = channel / 16 * 16 + row % 16;
    if (channel % 16 >= 8)
      column ^= 8;
    fragment_row = channel % 16;
  }
  return (part * kHeads + head) * HeadBytes(PaddedRows(rows)) / 2 +
         row / 16 * 16 * kHeadColumns + column / 16 * 256 +
         column % 16 / 8 * 128 + fragment_row * 8 + column % 8;
}

// Where the spare channels of a key start.
std::size_t SpareKeyAt(std::uint32_t rows, std::size_t head, std::size_t row) {
  return (kHeads + head) * HeadBytes(PaddedRows(rows)) / 2 +
         row / 16 * 16 * kHeadColumns + 4 * 256 + 128 + row % 16 * 8;
}

void TestQkv(std::uint32_t rows) {
  const Layer layer(3 * kHidden, kHidden, Weights::kQkv);
  const auto input = Normal(std::size_t{rows} * kHidden, 1.0);
  // The first and the last rows of a large image tell whether its passes over
  // the rows meet.
  const std::uint32_t skipped = rows > 1024 ? rows - 512 : 0;
  const auto row_of = [&](std::size_t i) { return i < 256 ? i : i + skipped; };
  Matrix checked;
  for (std::size_t i = 0; i < rows - skipped; ++i)
    checked.insert(checked.end(), &input[row_of(i) * kHidden],
                   &input[row_of(i) * kHidden] + kHidden);
  const auto projected = Linear(checked, layer.weight, layer.bias, kHidden);
  const Device<std::uint16_t> x(Packed(input, kHidden));
  const Device<std::uint16_t> qkv(3 * kHeads * HeadBytes(PaddedRows(rows)) / 2);
  LaunchQkv(layer.packed_weight.data(), layer.packed_bias.data(), x.data(),
            qkv.data(), PaddedRows(rows), stream);
  const auto actual = qkv.Read();
  Matrix expected[3], got[3];
  for (int part = 0; part < 3; ++part)
    for (std::size_t head = 0; head < kHeads; ++head)
      for (std::size_t i = 0; i < rows - skipped; ++i) {
        const auto row = row_of(i);
        const auto* source =
            &projected[(i * 3 + part) * kHidden + head * kHeadDim];
        for (std::size_t c = 0; c < kHeadDim; ++c) {
          const double value = source[c];
          expected[part].push_back(part == 1 ? value * kScale : value);
          got[part].push_back(Half(actual[HeadAt(rows, part, head, row, c)]));
        }
      }
  const auto shape = std::to_string(rows);
  Expect("queries " + shape, got[0], expected[0], 5e-4);
  Expect("keys " + shape, got[1], expected[1], 5e-4);
  Expect("values " + shape, got[2], expected[2], 5e-4);
  // What the attention needs in the spare channels.
  for (std::size_t head = 0; head < kHeads; ++head)
    for (std::size_t row = 0; row < rows; ++row)
      for (std::size_t c = 0; c < 8; ++c)
        if (actual[SpareKeyAt(rows, head, row) + c] != Bits(c == 0) ||
            actual[HeadAt(rows, 2, head, row, kHeadDim + c)] != Bits(c == 0))
          throw std::runtime_error("wrong spare channels of the heads");
}

enum class Scores {
  kEqual,
  kNormal,
  // Later keys score higher, so that the softmax base must follow.
  kGrowing,
  // The first keys score about -400, below the smallest FP32 weight.
  kLowFirst,
};
// Two images share a batch, the second one of `rows` rows.
// The reference takes every `step`-th row.
void TestAttention(std::uint32_t rows, Scores scores, std::uint32_t step) {
  constexpr std::uint32_t kFirst = 64;
  const std::uint32_t total = kFirst + PaddedRows(rows);
  const std::size_t size = std::size_t{kHeads} * rows * kHeadDim;
  auto q = Normal(size, scores == Scores::kGrowing ? 8.0 : 1.0);
  auto k = Normal(size, 1.0);
  const auto v = Normal(size, 1.0);
  std::vector<std::uint16_t> qkv(3 * kHeads * HeadBytes(total) / 2);
  for (std::size_t head = 0; head < kHeads; ++head)
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t c = 0; c < kHeadDim; ++c) {
        const auto at = (head * rows + row) * kHeadDim + c;
        if (scores == Scores::kEqual)
          q[at] = 0;
        if (scores == Scores::kGrowing)
          k[at] *= 0.25 + 1.75 * static_cast<double>(row) / rows;
        if (scores == Scores::kLowFirst) {
          q[at] += 2;
          if (row < 16)
            k[at] = -24;
        }
        q[at] = Half(Bits(q[at]));
        const auto key = Bits(k[at] * kScale);
        k[at] = Half(key) / kScale;
        qkv[HeadAt(total, 0, head, kFirst + row, c)] = Bits(q[at]);
        qkv[HeadAt(total, 1, head, kFirst + row, c)] = key;
        qkv[HeadAt(total, 2, head, kFirst + row, c)] = Bits(v[at]);
      }
      qkv[SpareKeyAt(total, head, kFirst + row)] = Bits(1);
      qkv[HeadAt(total, 2, head, kFirst + row, kHeadDim)] = Bits(1);
    }
  const std::size_t checked = (rows + step - 1) / step;
  Matrix expected(checked * kHidden);
  Parallel(kHeads * checked, [&](std::size_t i) {
    const std::size_t head = i % kHeads, row = i / kHeads * step;
    Matrix score(rows);
    const auto* query = &q[(head * rows + row) * kHeadDim];
    for (std::size_t key = 0; key < rows; ++key)
      for (std::size_t c = 0; c < kHeadDim; ++c)
        score[key] += query[c] * k[(head * rows + key) * kHeadDim + c] /
                      std::sqrt(double{kHeadDim});
    const double maximum = *std::ranges::max_element(score);
    double sum = 0;
    auto* output = &expected[i / kHeads * kHidden + head * kHeadDim];
    for (std::size_t key = 0; key < rows; ++key) {
      const double weight = std::exp(score[key] - maximum);
      sum += weight;
      for (std::size_t c = 0; c < kHeadDim; ++c)
        output[c] += weight * v[(head * rows + key) * kHeadDim + c];
    }
    for (std::size_t c = 0; c < kHeadDim; ++c)
      output[c] /= sum;
  });
  const Device<std::uint16_t> x(qkv);
  const Device<std::uint16_t> y(std::size_t{total} * kHidden);
  LaunchAttention(x.data(), y.data(), {kFirst, rows, total}, stream);
  const auto packed = y.Read();
  Matrix actual(expected.size());
  for (std::size_t i = 0; i < actual.size(); ++i)
    actual[i] =
        Half(packed[At(total, kFirst + i / kHidden * step, i % kHidden)]);
  constexpr const char* kNames[] = {"equal", "normal", "growing", "low first"};
  Expect("attention " + std::to_string(rows) + ", " +
             kNames[static_cast<int>(scores)] + " scores",
         actual, expected, 1e-3);
}

void TestPatches(std::uint32_t height, std::uint32_t width) {
  constexpr std::uint32_t kSide = 24;
  const std::size_t rows = height * width;
  std::vector<std::uint8_t> pixels(rows * kPatchPixels);
  for (auto& pixel : pixels)
    pixel = static_cast<std::uint8_t>(random_bits());
  const auto weight = Normal(std::size_t{kHidden} * kPatchPixels, 0.05);
  const auto bias = Normal(kHidden, 0.5);
  const auto positions = Normal(std::size_t{kSide} * kSide * kHidden, 1.0);
  // Planes of normalized pixels, as the model sees them.
  Matrix input(rows * kPatchPixels), planes(weight.size());
  std::vector<float> shifted(kHidden);
  for (std::size_t row = 0; row < rows; ++row) {
    const auto y = row / 4 / (width / 2) * 2 + row % 4 / 2;
    const auto x = row / 4 % (width / 2) * 2 + row % 2;
    for (std::size_t i = 0; i < kPatchPixels; ++i)
      input[row * kPatchPixels + i % 3 * 256 + i / 3] =
          (pixels[((y * 16 + i / 48) * width * 16 + x * 16) * 3 + i % 48] /
               255.0 -
           0.5) /
          0.5;
  }
  for (std::size_t c = 0; c < kHidden; ++c) {
    double sum = 0;
    for (std::size_t i = 0; i < kPatchPixels; ++i) {
      const double w = weight[c * kPatchPixels + i];
      planes[c * kPatchPixels + i % 3 * 256 + i / 3] = w;
      sum += w;
    }
    shifted[c] = static_cast<float>(bias[c] + sum / 255);
  }
  auto expected = Linear(input, planes, bias, kPatchPixels);
  const double scale_y = kSide / (height + 0.1),
               scale_x = kSide / (width + 0.1);
  for (std::size_t row = 0; row < rows; ++row) {
    const auto patch_y = row / 4 / (width / 2) * 2 + row % 4 / 2;
    const auto patch_x = row / 4 % (width / 2) * 2 + row % 2;
    const double y =
        std::max(scale_y * (static_cast<double>(patch_y) + 0.5) - 0.5, 0.0);
    const double x =
        std::max(scale_x * (static_cast<double>(patch_x) + 0.5) - 0.5, 0.0);
    const auto y0 = static_cast<std::size_t>(y);
    const auto x0 = static_cast<std::size_t>(x);
    for (std::size_t c = 0; c < kHidden; ++c)
      for (const std::size_t dy : {0, 1})
        for (const std::size_t dx : {0, 1})
          expected[row * kHidden + c] +=
              (dy ? y - y0 : 1 - (y - y0)) * (dx ? x - x0 : 1 - (x - x0)) *
              positions[(std::min<std::size_t>(y0 + dy, kSide - 1) * kSide +
                         std::min<std::size_t>(x0 + dx, kSide - 1)) *
                            kHidden +
                        c];
  }
  const Device<float> source(Floats(weight)), b(shifted), p(Floats(positions));
  const Device<std::uint16_t> packed(weight.size());
  LaunchPackWeights(source.data(), packed.data(), kHidden, kPatchPixels,
                    Weights::kPlain, stream);
  const Device<std::uint8_t> image(pixels);
  const Device<PatchPosition> patches(Positions(height, width));
  const Device<float> y(std::size_t{PaddedRows(rows)} * kHidden);
  LaunchPatches(image.data(), packed.data(), b.data(),
                {p.data(), kSide, static_cast<float>(scale_y),
                 static_cast<float>(scale_x)},
                patches.data(), y.data(), height, width, stream);
  Expect("patches " + std::to_string(height) + " x " + std::to_string(width),
         Untiled(y.Read(), rows), expected, 5e-6);
}
}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::puts("SKIP: no HIP device");
    return 77;
  }
  try {
    Check(hipStreamCreate(&stream));
    TestPatches(2, 2);
    TestPatches(6, 14);
    // More patches than learned positions.
    TestPatches(40, 34);
    for (const std::uint32_t rows : {4U, 60U, 132U}) {
      TestNorm(rows, false);
      TestNorm(rows, true);
    }
    TestProjections(1, 256, 16);
    TestProjections(65, 4304, 64);
    TestProjections(130, 3072, 144);
    TestProjections(300, 1152, 4304);
    TestProjections(700, 1152, 1152);
    TestMerge();
    TestQkv(4);
    TestQkv(84);
    TestQkv(680);
    TestQkv(10944);
    TestAttention(4, Scores::kNormal, 1);
    TestAttention(84, Scores::kNormal, 1);
    TestAttention(1100, Scores::kEqual, 3);
    TestAttention(1100, Scores::kNormal, 3);
    TestAttention(1100, Scores::kGrowing, 3);
    TestAttention(1100, Scores::kLowFirst, 3);
    // Large images have other work groups.
    TestAttention(12300, Scores::kNormal, 61);
    Check(hipStreamDestroy(stream));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
  std::puts("hy4 vision kernels: all checks passed");
  return 0;
}
