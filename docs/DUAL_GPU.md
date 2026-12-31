# Dual-GPU Mode (RDNA 4 + Strix Halo)

This document describes the experimental dual-GPU execution path for
`Hy4.1-flash` (`Q4_K_M` + `DFly2.1` drafter), pairing a discrete RDNA 4 GPU
(`gfx1201`, e.g. Radeon AI PRO R9700 32 GiB) with an integrated Strix Halo APU
(`gfx1151`, 128 GiB LPDDR5X UMA) over a PCIe/USB4 link.

## Architecture Overview

| Role | Device | Memory Role | Measured Bandwidth |
| :--- | :--- | :--- | :---: |
| **Core GPU** | RDNA 4 discrete (`gfx1201`) | Always-active core (`7.61 GiB`) + KV/indexer + `DFly2.1` drafter (`742 MiB`) + top-K Zipfian hot experts per layer (`11.7–13.0 GiB`) | `557.5 GB/s` |
| **Expert GPU** | Strix Halo iGPU (`gfx1151`) | Cold routed MoE experts (`83.35 GiB` in native device heap, `0` swap) | `211.2 GB/s` |
| **Interconnect** | USB4 PCIe tunneling | Transfers compressed `1536`-dim LatentMoE activations + expert IDs/weights (`~100 KB/layer` decode, `~12.6 MB/layer` prefill) | `~3.8 GB/s` |
| **Storage** | Local NVMe | Direct `pread` of the `63.4 GB` FP8 Engram table (zero GPU RAM) | — |

```mermaid
flowchart LR
  NVMe["NVMe Storage\n(63.4 GB FP8 Engram, direct pread)"]
  subgraph Core["Core GPU (RDNA 4 gfx1201, 32 GiB GDDR6, 557.5 GB/s)"]
    CoreWeights["Always-active core (7.61 GiB)\nKV + Indexer + DFly2.1 (742 MiB)"]
    HotExp["Top-K Hot Experts/layer\n(11.7-13.0 GiB, Zipfian)"]
  end
  subgraph Halo["Expert GPU (Strix Halo gfx1151, 128 GiB UMA, 211.2 GB/s)"]
    ColdExp["Cold Routed MoE Experts\n(83.35 GiB native heap, 0 swap)"]
  end
  NVMe -->|"Engram rows"| CoreWeights
  Core -->|"USB4 P2P (~3.8 GB/s)\n1536-dim latent + cold IDs/weights"| Halo
  Halo -->|"Posted-write partial MoE sum"| Core
```

### Intra-Layer Hot-Expert Splitting

Instead of offloading whole MoE layers onto the discrete GPU (which shifts work
onto the bottleneck device and hits VRAM limits), dual-GPU mode splits **each
MoE layer's routed slots**:

1. `hy4_split_route_peer_copy` partitions routed slots into hot (core GPU) and
   cold (Halo) masks, posted-writes the latent activation plus cold IDs/weights
   over P2P using vectorized `uint4` writes, and optionally updates the routing
   histogram.
2. Both GPUs run concurrently: the core GPU executes `ffn_shexp` plus the cached
   hot experts while Strix Halo executes only the remaining cold experts.
3. `-1` slot skipping in `expert_plan_kernel` and `expert_single_kernel` avoids
   wasted reads on either device.
4. Strix Halo posted-writes its partial sum back and the core GPU combines both
   results with `hy4_sum_slots_masked*` / `hy4_add_half`.

Synchronization uses a 64-slot cross-GPU event ring (`ev_to_halo_`,
`ev_to_core_`) with `hipSetDevice(core_dev_)` guards on worker-thread entry
points.

```mermaid
sequenceDiagram
  participant Core as Core GPU (gfx1201)
  participant Halo as Strix Halo (gfx1151)
  Core->>Core: hy4_route -> logits & top-K slots
  Core->>Halo: hy4_split_route_peer_copy (uint4 P2P: latent + cold IDs/weights)
  Core->>Halo: Record ev_to_halo_[slot]
  par Concurrent MoE Execution
    Core->>Core: ffn_shexp + hot experts (skip -1 cold slots)
  and
    Halo->>Halo: Wait ev_to_halo_[slot] -> cold experts (skip -1 hot slots)
    Halo->>Core: hy4_peer_copy_bytes (partial sum)
    Halo->>Core: Record ev_to_core_[slot]
  end
  Core->>Core: Wait ev_to_core_[slot] -> hy4_add / hy4_add_half
```

## Build Changes

- `extension.cmake` separates remaining RDNA 3-only targets (`exl3.hip.cpp`,
  `hy4_vision.hip.cpp`) into `gufo_hy4flash_gfx11` (`HIP_ARCHITECTURES
  "gfx1151"`).
- `gufo_hy4flash_mmq` and `gufo_hy4flash_hip` (including `halotq.hip.cpp`)
  compile as fat binaries for `gfx1151;gfx1201`.
- RDNA 4 (`__GFX12__`) ports cover:
  - FP16/BF16 WMMA: `MlaPrefill`, `MlaPrefill64`, `MlaAbsorb`,
    `GemmNtBf16Wmma`, `KLoop::run`, `KLoop::run_coalesced`,
    `dense_q8_gated_wht128_kernel`, and `regw_q8_tile`.
  - HaloTQ INT8 WMMA (`halotq/rocm/halotq.hip.cpp`): `WmmaInt8Frag` (`i32x2`),
    `WmmaRow` (`8*half + e`), and `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12`.
  - Sparse indexer: `IndexerScoreWmmaGfx12` (BF16 `16×16×16` WMMA, `16` tokens
    × `64` groups/block, preserving full FP32 exponent range).
- Vision sidecar (`runtime/hy4_vision.cpp`): runs `gfx1151` vision kernels on
  `halo_dev_` with zero core-GPU VRAM overhead and stages encoded rows to
  `core_dev_` through pinned host memory.

## Quick Start

### Install

```sh
gufo extension install https://github.com/Implication/hy4-gufo-dual-gpu-extension --yes
```

### Serve (`Hy4.1-flash-HaloTQ-v4`, `256K` ctx, `hot=112`, DFly2.1 + Vision)

```sh
ROCR_VISIBLE_DEVICES=0,1 \
HY4_DUAL_GPU=1 \
HY4_DUAL_HOT_EXPERTS=112 \
HY4_DUAL_HOT_PROFILE=/path/to/hot_experts.txt \
gufo serve llm \
  --model /path/to/Hy4.1-flash-HaloTQ-v4/4.0bpw \
  --dfly-model /path/to/Hy4.1-flash-HaloTQ-v4/drafter/Hy4.1-flash-DFly2.1.safetensors \
  --mmproj /path/to/Hy4.1-flash-HaloTQ-v4/vision/mmproj-Hy4.1-flash-BF16.gguf \
  --served-model-name hy4.1-flash \
  --context 262144 --sessions 1
```

*(For `512K` context, pass `--context 524288` with `HY4_DUAL_HOT_EXPERTS=76`.)*

## Environment Knobs

| Env Var | Default | Description |
| :--- | :---: | :--- |
| `HY4_DUAL_GPU` | `0` | Set to `1` (with `ROCR_VISIBLE_DEVICES=0,1`) to enable dual-GPU mode. |
| `HY4_DUAL_PREFILL_CHUNK` | `2048` | Max prefill chunk rows (`16`–`4096`). |
| `HY4_DUAL_CORE_EXPERT_LAYERS` | `0` | Whole MoE layers placed on core GPU (`0` is optimal). |
| `HY4_DUAL_HOT_EXPERTS` | `80` | Intra-layer hot experts cached per layer on core GPU (`72` used for 256K ctx). |
| `HY4_DUAL_HOT_PROFILE` | *(unset)* | Path to calibrated per-layer hot expert IDs (58.9% hit rate at top-80). |
| `HY4_DUAL_HOT_PROFILE_OUT` | *(unset)* | Path to write observed per-layer routing counts on clean shutdown (`~Model()`). |
| `HY4_DUAL_CORE_REQUANT` | `off` | Opt-in load-time re-quantization of core `Q8_0` weights (`off`, `q6_k`, `q5_k`, `mixed`). |

## Benchmark Progression (`Hy4.1-flash-Q4_K_M` + `DFly2.1`)

| Setup | Ctx | Load | `prose_t1` Dec | `code_cpp` Dec | `code_py` Dec | `unseen` Dec | `ctx_4k` Prefill | `ctx_4k` Dec | Parity vs M1 | Core% / Halo% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock `llama-server` (dual-GPU) | 16K | — | 21.3 t/s | 22.2 t/s | — | — | ~200 t/s | — | — | — |
| **M1:** Single-Halo Gufo (`gfx1151`) | 16K | 18s | 28.56 t/s | 31.50 t/s | 30.79 t/s | — | 884.3 t/s | 39.30 t/s | Baseline | 0% / 99% |
| **M2a:** Dual-GPU (decode-only, `chunk=16`) | 16K | 303s | 40.58 t/s | 38.28 t/s | 41.37 t/s | — | 84.4 t/s | 37.86 t/s | Exact | 98.5% / 88% |
| **M2b:** Dual-GPU (SIMT prefill, pinned loader) | 16K | 34s | 39.64 t/s | 38.46 t/s | 41.08 t/s | — | 437.1 t/s | 34.88 t/s | Last-bit | 99.1% / 92.8% |
| **RDNA 4 WMMA** (`hot=0`) | 16K | 33s | 39.03 t/s | 37.49 t/s | 42.07 t/s | — | 1,061.1 t/s | 43.37 t/s | Exact | 99.2% / 92.8% |
| **Hot-split** (uniform `0..79`, 15.6% hit) | 64K | 35s | 44.97 t/s | 42.44 t/s | 46.09 t/s | — | **1,354.2 t/s** | 50.56 t/s | Exact | 98.7% / 92.2% |
| **Hot-split** (Zipfian top-80, 58.9% hit) | 64K | 61s | **48.04 t/s** | **44.06 t/s** | **47.56 t/s** | **48.16 t/s** | 1,282.1 t/s | **51.75 t/s** | Exact | 98.9% / 90.9% |
| **+ `regw_q8` gfx1201** (`--sessions 2`, single) | 64K | 69s | **48.08 t/s** | **44.07 t/s** | **47.93 t/s** | **47.91 t/s** | 1,281.1 t/s | **51.80 t/s** | Exact | 98.5% / 90.5% |
| **2-way concurrent** (`--sessions 2`) | 64K×2 | — | — | — | — | — | — | **55.5 t/s agg** (~60.9 dec) | — | 99.0% / 89.5% |
| **Interactive coding** (`10K–14K` ctx, `hot=72`) | **256K** | 63s | — | — | — | **57.6–62.1 t/s** (84–86% draft acc, 185 ms TTFT) | 1,132–1,151 t/s (3.7K cold) | — | — | 100% / 88% |

```mermaid
xychart-beta
  title "Hy4.1-flash Decode Throughput: code_py (tok/s)"
  x-axis ["M1 Halo", "M2a Dec-only", "M2b SIMT", "RDNA4 WMMA", "Hot Uniform", "Hot Zipfian", "regw_q8"]
  y-axis "Tokens / sec" 0 --> 55
  bar [30.79, 41.37, 41.08, 42.07, 46.09, 47.56, 47.93]
  line [30.79, 41.37, 41.08, 42.07, 46.09, 47.56, 47.93]
```

### Real-World Agent Sessions (`256K` ctx, `hot=72`, `DFly2.1`)

Measured across two extended coding-agent sessions totaling `242` requests,
`131,653` generated tokens, and `189,257` prefilled tokens (~47 min active GPU
time):

| Workload | Reqs | Context Range | Gen / Prefill Tokens | Decode `tok/s` (med / mean / max) | Draft Acc (med) | Prefill `>=500` (med / max) | Cached TTFT (med) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Session A: 3D web game (3 prompts, 66 tool calls) | 76 | `0 → 75.4K` | `65,243` / `16,238` | `52.5` / `56.2` / **`81.3`** | `84.3%` | `991` / **`1,151`** t/s | `223.9 ms` |
| Session B: Deep-dive research + web app (5 prompts, 175 tool calls, live) | 166 | `3.9K → 239.2K` | `66,410` / `173,019` | `52.2` / `54.4` / **`76.3`** | `84.3%` | `775` / **`1,146`** t/s | `338.4 ms` |

### Context-Depth Scaling (`0 → 239K`, `gen >= 20`)

| Context Bucket | `n` | Decode `tok/s` (med / mean / max) | Draft Acc (med) | Prefill `>=500` (med) | Cached TTFT (med) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0–32K` | 22 | `48.5` / `47.9` / `62.1` | `78.5%` | `1,050 t/s` | `185 ms` |
| `32K–64K` | 70 | `51.8` / `57.0` / `81.3` | `81.9%` | `885 t/s` | `224 ms` |
| `64K–128K` | 33 | `57.1` / `57.8` / `79.3` | `86.4%` | `835 t/s` | `286 ms` |
| `128K–192K` | 73 | `50.4` / `53.9` / `75.6` | `84.6%` | `718 t/s` | `330 ms` |
| `192K–256K` | 42 | `53.5` / `54.9` / `72.9` | `87.0%` | `692 t/s` | `358 ms` |

```mermaid
xychart-beta
  title "Real-World Agent Scaling: Decode (med) & Prefill vs Context Depth"
  x-axis ["0-32K", "32K-64K", "64K-128K", "128K-192K", "192K-256K"]
  y-axis "Tokens / sec" 0 --> 65
  bar [48.5, 51.8, 57.1, 50.4, 53.5]
  line [48.5, 51.8, 57.1, 50.4, 53.5]
```

### BF16 WMMA Indexer (`IndexerScoreWmmaGfx12`) & Halo Vision

- **BF16 WMMA `IndexerScoreWmmaGfx12`** (`gfx1201`, `16` tokens × `64` groups
  per block, `BF16` preserves the full FP32 exponent range):
  | Cold Needle Test | Prompt Tokens | Prefill `tok/s` | Needle Recall |
  | :--- | :---: | :---: | :---: |
  | Short-deep (`40.9K`) | `40,863` | **`1,248.0`** | Exact |
  | Deep (`153.1K`) | `153,067` | **`1,199.2`** | Exact |
  Prefill dropped only **3.9%** from `41K → 153K` (`1,248 → 1,199 tok/s`).
- **Vision sidecar on `halo_dev_` (`gfx1151`):** `mmproj-Hy4.1-flash-BF16.gguf`
  loads cleanly on Strix Halo (`974,814,720` bytes, zero core-GPU VRAM cost)
  and stages encoded rows to `core_dev_` through pinned host memory to avoid
  cross-USB4 `SDMA0` peer-read faults.
- **Post-fix live agent validation (`122` reqs, `210.3K` max ctx, `55,230` gen /
  `277,819` prefill tokens, `0` GPU faults over 56 min):**

  | Metric (`hot=72`, `256K` ctx) | Before (Scalar FP32 Indexer) | After (BF16 WMMA + Host-Staged Vision) | Delta |
  | :--- | :---: | :---: | :---: |
  | Prefill `>=500` (`128K–192K` med) | `718 t/s` | **`793 t/s`** (`1,008` max) | **+10.4%** |
  | Prefill `>=500` (`192K–256K` med) | `692 t/s` | **`776 t/s`** (`792` max) | **+12.1%** |
  | Prefill `>=2000` (large chunks med) | `876 t/s` | **`1,075 t/s`** (`1,080` max) | **+22.7%** |
  | Cached TTFT (`128K–192K` med) | `330 ms` | **`279 ms`** | **−15.5%** |
  | Cached TTFT (`192K–256K` med) | `358 ms` | **`291 ms`** | **−18.7%** |
  | Decode (`192K–256K` med) | `53.5 t/s` | **`57.4 t/s`** (`87.2%` draft acc) | **+7.3%** |
- **Opt-in core re-quantization (`HY4_DUAL_CORE_REQUANT=mixed`):** converts 418
  core `Q8_0` tensors at load time (`Q5_K` on `attn_gate`/`attn_output`/`attn_q_b`,
  `Q6_K` on LoRA + shared FFN; `5.47 GiB → 3.70 GiB`, freeing `1.91 GiB` core
  VRAM), cutting cold load from `64.3s → 59.2s` and boosting the `40.9K` cold
  needle decode from `40.0 → 43.2 t/s` (`+8.0%`) with exact recall.
- **Dual-GPU HaloTQ-v4 (`4.0 bpw`, `gfx1151;gfx1201` INT8 WMMA port, `hot=100`,
  `256K` ctx, DFly2.1 + Vision):**

  | Metric (`256K` ctx) | `Q4_K_M` (`hot=72`, `Q8_0`) | `Q4_K_M` (`hot=84`, `mixed`) | **HaloTQ-v4 (`hot=112`)** | Gain vs `Q4_K_M` |
  | :--- | :---: | :---: | :---: | :---: |
  | Cold load | `64.3 s` | `57.2 s` | **`35.6 s`** | **−44.6%** |
  | Expert GPU / Core GPU VRAM | `83.35 GiB` / `28.0 GiB` | `83.35 GiB` / `28.1 GiB` | **`69.55 GiB` / `29.6 GiB`** | **−13.8 GiB RAM, +40 hot/layer** |
  | `40.9K` cold prefill | `1,248.0 t/s` | `1,258.3 t/s` | **`1,611.8 t/s`** | **+29.2%** |
  | `40.9K` decode (`~46–52%` draft acc) | `40.0 t/s` | `44.9 t/s` | **`60.9 t/s`** | **+52.3%** |
  | Rust SPSC (`512` tok) | — | — | **`56.3 t/s`** (`71.5%` draft acc) | — |

  `512K` context (`--context 524288`) also runs cleanly on HaloTQ-v4 (`hot=76`,
  `29.0 GiB` core VRAM, `46.9 s` load, `1,242.1 t/s` `41K` prefill, `47.6 t/s`
  Rust decode), trading `~23%` prefill / `~15%` decode for 2× context depth.

## Key Design Notes

- **Whole-layer offload (`HY4_DUAL_CORE_EXPERT_LAYERS=4..9`)** underperforms `0`
  because the discrete GPU is already ~98% utilized; intra-layer splitting
  parallelizes work inside every layer instead.
- **`v_permlanex16` divergence:** `other_half(...)` must execute
  unconditionally under full-wave `EXEC = 0xFFFFFFFF`, never inside
  `if (half == 0)`.
- **KFD / TTM teardown:** allow ~6 seconds after removing a GPU container before
  starting the next so KFD flushes workqueues and TTM frees Halo GTT.
- **USB4 overhead:** LatentMoE's `1536`-dim activation is small enough that
  USB4 accounts for only ~`1.5–2 ms` of a `100 ms` decode pass.
- **Power cap:** at `220 W` vs `300 W`, decode is GDDR6-bandwidth bound
  (~1–4% difference), while HaloTQ-v4 INT8 WMMA prefill draws `~192–218 W`
  on the discrete GPU at `100%` utilization.

## Credits & Upstream

- **Original Extension & HaloTQ:** [franzmoca/hy4-gufo-extension](https://github.com/franzmoca/hy4-gufo-extension) (`v0.7.0`) and [HaloTQ](https://github.com/franzmoca/HaloTQ) by Francesco Moca ([@franzmoca](https://github.com/franzmoca))
- **Runtime:** [Gufo](https://github.com/gufo-org/gufo) (`gufo-org/gufo`)
- **Base Model & Drafter:** [Tencent Hy4.1 Flash](https://huggingface.co/tencent/Hy4.1-flash) and `DFly2.1`
- **Model Weights & Sidecars:**
  - [Tsuru93/Hy4.1-flash-HaloTQ-v4](https://huggingface.co/Tsuru93/Hy4.1-flash-HaloTQ-v4) (`4.0 bpw` HaloTQ pack)
  - [AngelSlim/Hy4.1-flash-GGUF](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF) (`Q4_K_M` GGUF + FP8 Engram)
  - [Xylolabs/Hy4.1-flash-GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) (`mmproj-Hy4.1-flash-BF16.gguf` vision sidecar)
