// Hy4 Flash vision tower and merger (docs/PLAN.md, decision 19), after
// Transformers' HYV4VLVisionModel. The kernels and how the encoder runs them
// follow Gufo's Qwen vision encoder (UPSTREAM.md).
#include "runtime/hy4_vision.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/sha256.hpp>
#include <string_view>
#include <utility>

#include "kernels/rocm/hy4_vision.hpp"

namespace gufo::models::hy4_flash {
namespace {

using vision::kFfn;
using vision::kHeads;
using vision::kHidden;
using vision::kMergeHidden;
using vision::kPatchPixels;

constexpr std::uint32_t kLayers = 27;
static_assert(kPatchPixels ==
              3 * VisionEncoder::kPatch * VisionEncoder::kPatch);

bool Fail(std::string* error, std::string message) {
  if (error)
    *error = std::move(message);
  return false;
}

bool Check(std::string_view what, hipError_t status, std::string* error) {
  return status == hipSuccess ||
         Fail(error, "hy4 vision: " + std::string(what) + ": " +
                         hipGetErrorString(status));
}

// Device or pinned host memory, freed on scope exit.
struct Buffer {
  void* data = nullptr;
  bool host = false;
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() {
    if (data)
      (void)(host ? hipHostFree(data) : hipFree(data));
  }
  bool Allocate(std::size_t bytes, std::string* error) {
    return Check("allocation", hipMalloc(&data, bytes), error);
  }
  bool AllocateHost(std::size_t bytes, std::string* error) {
    host = true;
    return Check("host allocation", hipHostMalloc(&data, bytes, 0), error);
  }
  template<class T>
  [[nodiscard]] T* As(std::size_t offset = 0) const {
    return reinterpret_cast<T*>(static_cast<std::byte*>(data) + offset);
  }
};

// Offsets of parts that share one allocation.
class Layout {
public:
  explicit Layout(std::size_t alignment, std::size_t slack = 0)
      : alignment_(alignment), slack_(slack) {}
  std::size_t Add(std::size_t bytes) {
    return std::exchange(bytes_, (bytes_ + bytes + slack_ + alignment_ - 1) /
                                     alignment_ * alignment_);
  }
  [[nodiscard]] std::size_t bytes() const { return bytes_; }

private:
  std::size_t alignment_, slack_, bytes_ = 0;
};

struct DeviceGuard {
  int restore = -1;
  explicit DeviceGuard(int target, int prev) : restore(prev) {
    if (target >= 0)
      (void)hipSetDevice(target);
  }
  ~DeviceGuard() {
    if (restore >= 0)
      (void)hipSetDevice(restore);
  }
};

}  // namespace

DeviceRows::~DeviceRows() {
  if (data_)
    (void)hipFree(data_);
}

VisionEncoder::~VisionEncoder() {
  DeviceGuard guard(device_, core_device_);
  if (weights_)
    (void)hipFree(weights_);
  if (owns_stream_ && stream_)
    (void)hipStreamDestroy(stream_);
}

std::unique_ptr<VisionEncoder> VisionEncoder::Load(const std::string& path,
                                                   std::uint32_t out_width,
                                                   hipStream_t stream,
                                                   std::string* error,
                                                   int device,
                                                   int core_device) {
  auto reader = core::GgufReader::OpenFile(path, error);
  if (!reader)
    return nullptr;
  const core::GgufReader& r = *reader;
  const auto type = r.GetMetadataString("clip.projector_type");
  if (!type || *type != "hy_v4_flash") {
    Fail(error,
         "hy4 vision: " + path +
             " is not a Hy4 Flash mmproj (clip.projector_type hy_v4_flash)");
    return nullptr;
  }
  if (r.GetMetadataUint32("clip.vision.embedding_length").value_or(0) !=
          kHidden ||
      r.GetMetadataUint32("clip.vision.block_count").value_or(0) != kLayers ||
      r.GetMetadataUint32("clip.vision.attention.head_count").value_or(0) !=
          kHeads ||
      r.GetMetadataUint32("clip.vision.feed_forward_length").value_or(0) !=
          kFfn ||
      r.GetMetadataUint32("clip.vision.patch_size").value_or(0) != kPatch ||
      r.GetMetadataUint32("clip.vision.projection_dim").value_or(0) !=
          out_width) {
    Fail(error, "hy4 vision: unexpected mmproj shape");
    return nullptr;
  }

  std::unique_ptr<VisionEncoder> e(new VisionEncoder());
  e->path_ = path;
  e->out_width_ = out_width;
  e->stream_ = stream;
  e->device_ = device;
  e->core_device_ = core_device;
  e->layers_.resize(kLayers);
  DeviceGuard guard(device, core_device);
  if (device >= 0) {
    if (!Check("stream create", hipStreamCreate(&e->stream_), error))
      return nullptr;
    e->owns_stream_ = true;
    stream = e->stream_;
  }

  // Every weight has a place in one allocation and a step that fills it from
  // `staging`, pinned memory for the largest tensor.
  Layout layout(256);
  Buffer staging;
  std::size_t staging_bytes = 0;
  std::vector<std::function<bool(std::byte*)>> uploads;
  const auto find = [&](const std::string& name, std::uint64_t count,
                        bool bf16) -> const core::GgufTensorInfo* {
    const auto* t = r.FindTensor(name);
    if (!t)
      Fail(error, "hy4 vision: missing tensor " + name);
    else if (t->ElementCount() != count)
      Fail(error, "hy4 vision: unexpected size of " + name);
    else if (t->type != core::GgmlType::kF32 &&
             !(bf16 && t->type == core::GgmlType::kBF16))
      Fail(error, "hy4 vision: unexpected type of " + name);
    else
      return t;
    return nullptr;
  };
  // The staging copy must stay until the kernel that reads it is done.
  const auto finish = [&] {
    return Check("weight upload", hipGetLastError(), error) &&
           Check("weight upload", hipStreamSynchronize(stream), error);
  };
  const auto floats = [&](const std::string& name, std::uint64_t count,
                          float** out) {
    const auto* t = find(name, count, false);
    if (!t)
      return false;
    const std::size_t bytes = count * sizeof(float);
    staging_bytes = std::max(staging_bytes, bytes);
    uploads.emplace_back(
        [=, &staging, &finish, at = layout.Add(bytes)](std::byte* memory) {
          *out = reinterpret_cast<float*>(memory + at);
          std::memcpy(staging.data, t->data, bytes);
          return Check("weight upload",
                       hipMemcpyAsync(*out, staging.data, bytes,
                                      hipMemcpyHostToDevice, stream),
                       error) &&
                 finish();
        });
    return true;
  };
  // A projection whose rows are those of `names`, one tensor after the other.
  const auto projection = [&](const std::vector<std::string>& names,
                              std::uint32_t channels, std::uint32_t inner,
                              vision::Weights kind, Projection* out) {
    const std::uint64_t count = std::uint64_t{channels} * inner / names.size();
    const std::uint64_t biases = channels / names.size();
    std::vector<const core::GgufTensorInfo*> weights, bias;
    for (const auto& name : names) {
      weights.push_back(find(name + ".weight", count, true));
      bias.push_back(find(name + ".bias", biases, false));
      if (!weights.back() || !bias.back())
        return false;
      if (weights.back()->type != weights.front()->type)
        return Fail(error, "hy4 vision: mixed types of " + name);
    }
    const bool bf16 = weights.front()->type == core::GgmlType::kBF16;
    const std::size_t bytes = count * (bf16 ? 2 : 4);
    const std::size_t padded = vision::PaddedChannels(channels);
    staging_bytes = std::max(staging_bytes, bytes * names.size());
    uploads.emplace_back([=, &staging, &finish,
                          weight_at = layout.Add(padded * inner * 2),
                          bias_at = layout.Add(padded * sizeof(float))](
                             std::byte* memory) {
      out->weight = reinterpret_cast<std::uint16_t*>(memory + weight_at);
      out->bias = reinterpret_cast<float*>(memory + bias_at);
      for (std::size_t i = 0; i < weights.size(); ++i)
        std::memcpy(staging.As<std::byte>(i * bytes), weights[i]->data, bytes);
      if (bf16)
        vision::LaunchPackWeights(staging.As<std::uint16_t>(), out->weight,
                                  channels, inner, kind, stream);
      else
        vision::LaunchPackWeights(staging.As<float>(), out->weight, channels,
                                  inner, kind, stream);
      if (!finish())
        return false;
      for (std::size_t i = 0; i < bias.size(); ++i)
        std::memcpy(staging.As<float>(i * biases * sizeof(float)),
                    bias[i]->data, biases * sizeof(float));
      vision::LaunchPackBias(staging.As<float>(), out->bias, channels, stream);
      return finish();
    });
    return true;
  };
  // The kernel takes a patch's pixels minus 128 in the order of the image. The
  // model's pixels are planes of 2 / 255 of that plus 1 / 255.
  const auto patches = [&] {
    const std::uint64_t count = std::uint64_t{kHidden} * kPatchPixels;
    const auto* weight = find("v.patch_embd.weight", count, false);
    const auto* bias = find("v.patch_embd.bias", kHidden, false);
    if (!weight || !bias)
      return false;
    staging_bytes = std::max(staging_bytes, count * sizeof(float));
    uploads.emplace_back([=, &e, &staging, &finish,
                          weight_at = layout.Add(count * 2),
                          bias_at = layout.Add(kHidden * sizeof(float))](
                             std::byte* memory) {
      e->patch_.weight = reinterpret_cast<std::uint16_t*>(memory + weight_at);
      e->patch_.bias = reinterpret_cast<float*>(memory + bias_at);
      const auto* source = static_cast<const float*>(weight->data);
      std::vector<float> shifted(kHidden);
      for (std::uint32_t h = 0; h < kHidden; ++h) {
        double sum = 0;
        for (std::uint32_t i = 0; i < kPatchPixels; ++i) {
          const float w = source[(h * 3 + i % 3) * (kPatch * kPatch) + i / 3];
          staging.As<float>()[h * kPatchPixels + i] = w;
          sum += w;
        }
        shifted[h] = static_cast<float>(
            static_cast<const float*>(bias->data)[h] + sum / 255);
      }
      vision::LaunchPackWeights(staging.As<float>(), e->patch_.weight, kHidden,
                                kPatchPixels, vision::Weights::kPlain, stream);
      if (!finish())
        return false;
      std::memcpy(staging.data, shifted.data(), kHidden * sizeof(float));
      vision::LaunchPackBias(staging.As<float>(), e->patch_.bias, kHidden,
                             stream);
      return finish();
    });
    return true;
  };

  const auto* positions = r.FindTensor("v.position_embd.weight");
  if (!positions || positions->dimensions.size() != 2 ||
      positions->dimensions[0] != kHidden) {
    Fail(error, "hy4 vision: missing or unexpected v.position_embd.weight");
    return nullptr;
  }
  const auto cells = positions->dimensions[1];
  e->grid_ = static_cast<std::uint32_t>(
      std::lround(std::sqrt(static_cast<double>(cells))));
  if (std::uint64_t{e->grid_} * e->grid_ != cells) {
    Fail(error, "hy4 vision: the position grid is not square");
    return nullptr;
  }

  using vision::Weights;
  bool ok = patches() &&
            floats("v.position_embd.weight", cells * kHidden, &e->positions_) &&
            floats("mm.pre_norm.weight", kHidden, &e->merge_norm_) &&
            projection({"mm.0"}, kMergeHidden, kMergeHidden, Weights::kMerge,
                       &e->merge_) &&
            projection({"mm.2"}, out_width, kMergeHidden, Weights::kPlain,
                       &e->project_) &&
            floats("v.image_newline", out_width, &e->newline_);
  for (std::uint32_t i = 0; ok && i < kLayers; ++i) {
    Layer& l = e->layers_[i];
    const std::string p = "v.blk." + std::to_string(i) + ".";
    ok = floats(p + "ln1.weight", kHidden, &l.attention_norm.weight) &&
         floats(p + "ln1.bias", kHidden, &l.attention_norm.bias) &&
         projection({p + "attn_q", p + "attn_k", p + "attn_v"}, 3 * kHidden,
                    kHidden, Weights::kQkv, &l.qkv) &&
         projection({p + "attn_out"}, kHidden, kHidden, Weights::kPlain,
                    &l.out) &&
         floats(p + "ln2.weight", kHidden, &l.ffn_norm.weight) &&
         floats(p + "ln2.bias", kHidden, &l.ffn_norm.bias) &&
         projection({p + "ffn_up"}, kFfn, kHidden, Weights::kPlain, &l.up) &&
         projection({p + "ffn_down"}, kHidden, kFfn, Weights::kPlain, &l.down);
  }
  if (!ok || !staging.AllocateHost(staging_bytes, error) ||
      !Check("weight allocation", hipMalloc(&e->weights_, layout.bytes()),
             error)) {
    return nullptr;
  }
  e->resident_bytes_ = layout.bytes();
  for (const auto& upload : uploads)
    if (!upload(static_cast<std::byte*>(e->weights_)))
      return nullptr;
  return e;
}

const std::string& VisionEncoder::Identity() const {
  std::call_once(identity_once_,
                 [&] { identity_ = crypto::Sha256FileHex(path_); });
  return identity_;
}

std::shared_ptr<const DeviceRows> VisionEncoder::Encode(const std::uint8_t* rgb,
                                                        std::uint32_t width,
                                                        std::uint32_t height,
                                                        std::string* error) {
  if (width == 0 || height == 0 || width % kFactor != 0 ||
      height % kFactor != 0) {
    Fail(error, "hy4 vision: image sides must be positive multiples of 32");
    return nullptr;
  }
  const std::uint32_t gh = height / kPatch;
  const std::uint32_t gw = width / kPatch;
  const std::uint32_t oh = gh / kMerge;
  const std::uint32_t ow = gw / kMerge;
  const std::uint32_t merged = oh * ow;
  hipStream_t st = stream_;
  DeviceGuard guard(device_, core_device_);

  // An image takes whole tiles of rows; its last patch fills the last one.
  std::vector<vision::PatchPosition> order;
  order.reserve(vision::PaddedRows(gh * gw));
  for (std::uint32_t y = 0; y < gh; y += kMerge)
    for (std::uint32_t x = 0; x < gw; x += kMerge)
      for (std::uint32_t i = 0; i < 4; ++i)
        order.push_back({static_cast<std::uint16_t>(y + i / 2),
                         static_cast<std::uint16_t>(x + i % 2)});
  order.resize(vision::PaddedRows(gh * gw), order.back());
  const auto total = static_cast<std::uint32_t>(order.size());
  const std::uint32_t merged_total = vision::PaddedRows(total / 4);
  // The feed-forward layers take the rows in parts, whose activations stay in
  // the 32 MiB last-level cache.
  constexpr std::uint32_t kPartRows = 2048;
  const std::uint32_t parts = std::max(1U, (total + kPartRows / 2) / kPartRows);
  const std::uint32_t part = vision::PaddedRows((total + parts - 1) / parts);

  // Kernels may read past the last tile, but use none of it.
  Layout layout(4096, 4096);
  const std::size_t pixel_bytes = std::size_t{width} * height * 3;
  const std::size_t order_bytes = order.size() * sizeof(order[0]);
  const auto pixels_at = layout.Add(pixel_bytes);
  const auto order_at = layout.Add(order_bytes);
  const std::size_t upload_bytes = layout.bytes();
  const auto hidden_at =
      layout.Add(std::size_t{total} * kHidden * sizeof(float));
  // Normalized rows, or the attention's output.
  const auto packed_at =
      layout.Add(std::size_t{std::max(total, merged_total * 4)} * kHidden * 2);
  // Queries, keys and values, or activations.
  const auto wide_at = layout.Add(
      std::max(3 * kHeads * vision::HeadBytes(total),
               std::max(std::size_t{part} * vision::PaddedChannels(kFfn),
                        std::size_t{merged_total} * kMergeHidden) *
                   2));
  Buffer upload, scratch, out;
  if (!upload.AllocateHost(upload_bytes, error) ||
      !scratch.Allocate(layout.bytes(), error) ||
      !out.Allocate(std::size_t{oh} * (ow + 1) * out_width_ * sizeof(float),
                    error)) {
    return nullptr;
  }
  std::memcpy(upload.As<std::byte>(pixels_at), rgb, pixel_bytes);
  std::memcpy(upload.As<std::byte>(order_at), order.data(), order_bytes);
  auto* const h = scratch.As<float>(hidden_at);
  auto* const x = scratch.As<std::uint16_t>(packed_at);
  auto* const y = scratch.As<std::uint16_t>(wide_at);
  const vision::Rows all{0, total, total};

  bool ok = Check("image upload",
                  hipMemcpyAsync(scratch.data, upload.data, upload_bytes,
                                 hipMemcpyHostToDevice, st),
                  error);
  if (ok) {
    // As torch's interpolate with scale_factor (side + 0.1) / grid.
    const auto scale = [&](std::uint32_t side) {
      return static_cast<float>(grid_ / (static_cast<double>(side) + 0.1));
    };
    vision::LaunchPatches(
        scratch.As<std::uint8_t>(pixels_at), patch_.weight, patch_.bias,
        {positions_, grid_, scale(gh), scale(gw)},
        scratch.As<vision::PatchPosition>(order_at), h, gh, gw, st);
    const auto norm = [](const Norm& n) {
      return vision::Norm{n.weight, n.bias};
    };
    vision::LaunchNorm(h, norm(layers_[0].attention_norm), x, all, st);
    for (std::uint32_t i = 0; i < kLayers; ++i) {
      const Layer& l = layers_[i];
      vision::LaunchQkv(l.qkv.weight, l.qkv.bias, x, y, total, st);
      vision::LaunchAttention(y, x, {0, gh * gw, total}, st);
      for (std::uint32_t first = 0; first < total; first += part) {
        const std::uint32_t rows = std::min(part, total - first);
        const vision::Rows of_all{first, rows, total}, own{0, rows, rows};
        vision::LaunchResidual(l.out.weight, l.out.bias, x, of_all, h, first,
                               kHidden, st);
        vision::LaunchNorm(h, norm(l.ffn_norm), x, of_all, st);
        vision::LaunchActivated(l.up.weight, l.up.bias, x, of_all, y, kFfn,
                                kHidden, st);
        vision::LaunchResidual(l.down.weight, l.down.bias, y, own, h, first,
                               kFfn, st);
        if (i + 1 < kLayers)
          vision::LaunchNorm(h, norm(layers_[i + 1].attention_norm), x, of_all,
                             st);
      }
    }
    // Merger: RMSNorm, the 2x2 convolution, GELU, the 1x1 convolution, and a
    // newline after every merged row.
    vision::LaunchNorm(h, {merge_norm_, nullptr}, x, all, st);
    const vision::Rows cells{0, merged, merged_total};
    vision::LaunchActivated(merge_.weight, merge_.bias, x, cells, y,
                            kMergeHidden, kMergeHidden, st);
    vision::LaunchLines(project_.weight, project_.bias, newline_, y, cells,
                        out.As<float>(), out_width_, kMergeHidden, ow, st);
    ok = Check("encode", hipGetLastError(), error);
  }
  const hipError_t status = hipStreamSynchronize(st);
  if (!ok || !Check("encode", status, error))
    return nullptr;
  if (device_ >= 0 && core_device_ >= 0 && device_ != core_device_) {
    const std::size_t out_bytes =
        std::size_t{oh} * (ow + 1) * out_width_ * sizeof(float);
    // Stage encoded image embeddings through host memory rather than calling
    // hipMemcpyPeer across USB4, which can trigger R9700 SDMA0 read faults on
    // Halo device-heap addresses.
    Buffer host_stage;
    if (!host_stage.AllocateHost(out_bytes, error) ||
        !Check("image download",
               hipMemcpy(host_stage.data, out.data, out_bytes,
                         hipMemcpyDeviceToHost),
               error)) {
      return nullptr;
    }
    if (!Check("device switch", hipSetDevice(core_device_), error))
      return nullptr;
    float* core_out = nullptr;
    if (!Check("output allocation", hipMalloc(&core_out, out_bytes), error)) {
      (void)hipSetDevice(device_);
      return nullptr;
    }
    const hipError_t cp =
        hipMemcpy(core_out, host_stage.data, out_bytes, hipMemcpyHostToDevice);
    (void)hipSetDevice(device_);
    if (!Check("image upload to core", cp, error)) {
      (void)hipSetDevice(core_device_);
      (void)hipFree(core_out);
      (void)hipSetDevice(device_);
      return nullptr;
    }
    return std::make_shared<DeviceRows>(core_out, oh * (ow + 1), out_width_);
  }
  auto result =
      std::make_shared<DeviceRows>(out.As<float>(), oh * (ow + 1), out_width_);
  out.data = nullptr;
  return result;
}

}  // namespace gufo::models::hy4_flash
