# Hy4.1 Flash Dual-GPU Extension for Gufo

An opt-in **dual-GPU fork** of [franzmoca/hy4-gufo-extension](https://github.com/franzmoca/hy4-gufo-extension) (`v0.7.0`) for running [Tencent Hy4.1 Flash](https://huggingface.co/tencent/Hy4.1-flash) (`220B` MoE + `DFly2.1` drafter + optional vision) across a discrete AMD GPU (`gfx1201` RDNA 4) paired with an AMD Strix Halo APU (`gfx1151`, 128 GiB UMA).

Single-GPU Strix Halo behavior is unchanged when `HY4_DUAL_GPU` is unset or `0`. For single-GPU usage, design docs, and release benchmarks, see the upstream repository: **[franzmoca/hy4-gufo-extension](https://github.com/franzmoca/hy4-gufo-extension)**.

---

## Credits & Upstream

All core engine architecture, kernels, tokenizer/chat-template handling, and HaloTQ quantization come from upstream:

- **Original Extension & HaloTQ:** [franzmoca/hy4-gufo-extension](https://github.com/franzmoca/hy4-gufo-extension) (`v0.7.0`) and [HaloTQ](https://github.com/franzmoca/HaloTQ) by Francesco Moca ([@franzmoca](https://github.com/franzmoca))
- **Inference Runtime:** [Gufo](https://github.com/gufo-org/gufo) (`gufo-org/gufo`)
- **Base Model & Drafter:** [Tencent Hy4.1 Flash](https://huggingface.co/tencent/Hy4.1-flash) and `DFly2.1`
- **Model Weights & Sidecars Benchmarked:**
  - [Tsuru93/Hy4.1-flash-HaloTQ-v4](https://huggingface.co/Tsuru93/Hy4.1-flash-HaloTQ-v4) (`4.0 bpw` HaloTQ pack)
  - [AngelSlim/Hy4.1-flash-GGUF](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF) (`Q4_K_M` GGUF + FP8 Engram)
  - [Xylolabs/Hy4.1-flash-GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) (`mmproj-Hy4.1-flash-BF16.gguf` vision sidecar)

---

## What This Fork Adds

Everything below is gated behind `HY4_DUAL_GPU=1` (and individual `HY4_DUAL_*` env vars):

1. **RDNA 4 (`gfx1201`) Fat-Binary Support (`extension.cmake`):** Compiles core HIP/MMQ and HaloTQ targets for `gfx1151;gfx1201`, keeping RDNA 3-only targets (`exl3`, `hy4_vision`) in `gufo_hy4flash_gfx11`.
2. **RDNA 4 WMMA Kernel Ports:** Ports FP16/BF16 WMMA (`hy4_f16_mm.hip.cpp`, `hy4_kernels.hip.cpp`), HaloTQ INT8 WMMA (`halotq/rocm/halotq.hip.cpp`), and the `kpool` sparse indexer (`IndexerScoreWmmaGfx12`, BF16 WMMA) to `gfx1201`.
3. **Intra-Layer Hot-Expert Splitting:** Places the always-active core, KV/indexer, `DFly2.1` drafter, and top-K Zipfian hot experts per layer on the discrete GPU (`core_dev_`) while Strix Halo (`halo_dev_`) runs the remaining cold MoE experts concurrently via a 64-slot cross-GPU event ring.
4. **Halo-Hosted Vision Sidecar (`runtime/hy4_vision.cpp`):** Runs `mmproj-Hy4.1-flash-BF16.gguf` on `halo_dev_` (`gfx1151`, zero discrete-GPU VRAM cost) and stages encoded image embeddings to `core_dev_` via pinned host memory.
5. **Minimal `Containerfile`:** Builds directly on `ghcr.io/gufo-org/toolboxes/gufo-runtime:latest` (Gufo's minimal Nix runtime—no Ubuntu base layer). *(Native `nix build` outside the container has not been tested on this fork.)*

**Benchmarking over USB4?** [Check the enclosure-to-GPU PCIe link under load](docs/USB4.md). With the same Q4_K_M build and prompts, long-prompt prefill was 19–25% faster at Gen4 ×4 than at Gen1 ×4, even though USB4 reported 40 Gb/s in both cases. See [what we applied on Linux](docs/USB4.md#what-we-applied-on-linux) for the Donnerkeule driver patches, separate PCIe power policy and rollback steps.

**Tested hardware:** Radeon AI PRO R9700 (`gfx1201`, 32 GiB, 220 W cap) + AMD Strix Halo (`gfx1151`, 128 GiB UMA) over **USB4**. Other RDNA 4 cards may need a smaller hot-expert budget. **The return path matters:** staging Halo results through pinned host memory improved long-prompt prefill by 18.1–18.4% on HaloTQ ([v0.0.2](docs/v0.0.2.md)) and 16.6–21.0% on `Q4_K_M` GGUF ([v0.0.3](docs/v0.0.3.md)), pre-quantizing HaloTQ latents on R9700 + RDNA 4 WMMA DFly2.1 attention pushed HaloTQ to **1,992 tok/s prefill / 57.1 tok/s 45K decode** at 5/5 exact parity ([v0.0.4](docs/v0.0.4.md)), RDNA 4 FP16 WMMA target MLA decode (`MlaDecodeWmmaGfx12`, `0.00027` median KL / `100%` top-1 agreement) cut total 5-prompt wall time to **76.98s** ([v0.0.5](docs/v0.0.5.md)), and O(1) sorted sparse key selection eliminated the `AttnKeyList` bitmap scan ([v0.0.6](docs/v0.0.6.md)). Both runs used USB4; OCuLink was not tested. *(Untested speculative adaptation notes for RDNA 3 discrete GPUs—intended as a starting point for a coding LLM—live in [docs/DUAL_GPU.md](docs/DUAL_GPU.md#7-adapting-for-rdna-3-discrete-gpus-rx-7900-series-untested).)*

---

## Benchmarks

The tables below record earlier workloads. The 40.9K prompt differs from the [45,206-token staging comparison](docs/v0.0.2.md); do not compare their rates as a before/after test.

### 1. Dual-GPU HaloTQ-v4 (`Tsuru93/Hy4.1-flash-HaloTQ-v4` `4.0 bpw` + `DFly2.1` + Vision)

| Config (`0` GPU faults) | Load | R9700 VRAM | Halo Experts / Host Free | Rust SPSC (`512` tok) | `40.9K` Cold Prefill | `40.9K` Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `512K` + `hot=64` | `44.1 s` | `28,006 MiB` (`4.6 GiB` free) | `69.55 GiB` / `48.1 GiB` free | `46.9 t/s` (`74.3%` draft acc) | `1,225.6 t/s` | `54.0 t/s` (`53.3%` draft acc) |
| `512K` + `hot=76` | `46.9 s` | `29,740 MiB` (`2.9 GiB` free) | `69.55 GiB` / `48.1 GiB` free | `47.6 t/s` (`73.1%` draft acc) | `1,242.1 t/s` | `45.9 t/s` (`43.5%` draft acc) |
| `256K` + `hot=100` | `36.6 s` | `28,852 MiB` (`3.8 GiB` free) | `69.55 GiB` / `48.1 GiB` free | `51.6 t/s` (`66.8%` draft acc) | `1,586.8 t/s` | `54.0 t/s` (`44.5%` draft acc) |
| **`256K` + `hot=112`** *(recommended)* | **`35.6 s`** | **`30,330 MiB`** (`2.3 GiB` free) | **`69.55 GiB` / `48.1 GiB` free** | **`56.3 t/s`** (`71.5%` draft acc) | **`1,611.8 t/s`** | **`60.9 t/s`** (`51.8%` draft acc) |

### 2. Untouched `Q4_K_M` GGUF Progression (`AngelSlim/Hy4.1-flash-GGUF` + `DFly2.1`)

| Milestone / Setup | Ctx | Load | `prose_t1` Dec | `code_cpp` Dec | `code_py` Dec | `ctx_4k` Prefill | `ctx_4k` Dec | Parity vs M1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock `llama-server` (dual-GPU) | 16K | — | 21.3 t/s | 22.2 t/s | — | ~200 t/s | — | — |
| **M1:** Single-Halo Gufo (`gfx1151`) | 16K | 18s | 28.56 t/s | 31.50 t/s | 30.79 t/s | 884.3 t/s | 39.30 t/s | Baseline |
| **M2a:** Dual-GPU (decode-only, `chunk=16`) | 16K | 303s | 40.58 t/s | 38.28 t/s | 41.37 t/s | 84.4 t/s | 37.86 t/s | Exact |
| **M2b:** Dual-GPU (SIMT prefill, pinned loader) | 16K | 34s | 39.64 t/s | 38.46 t/s | 41.08 t/s | 437.1 t/s | 34.88 t/s | Last-bit |
| **RDNA 4 WMMA** (`hot=0`) | 16K | 33s | 39.03 t/s | 37.49 t/s | 42.07 t/s | 1,061.1 t/s | 43.37 t/s | Exact |
| **Hot-Split** (uniform `0..79`, 15.6% hit) | 64K | 35s | 44.97 t/s | 42.44 t/s | 46.09 t/s | **1,354.2 t/s** | 50.56 t/s | Exact |
| **Hot-Split** (Zipfian top-80, 58.9% hit) | 64K | 61s | **48.04 t/s** | **44.06 t/s** | **47.56 t/s** | 1,282.1 t/s | **51.75 t/s** | Exact |
| **+ `regw_q8` gfx1201** (`--sessions 2`, single) | 64K | 69s | **48.08 t/s** | **44.07 t/s** | **47.93 t/s** | 1,281.1 t/s | **51.80 t/s** | Exact |
| **2-way concurrent** (`--sessions 2`) | 64K×2 | — | — | — | — | — | **55.5 t/s agg** (~60.9 dec) | — |

```mermaid
xychart-beta
  title "Q4_K_M Decode Progression: code_py (tok/s)"
  x-axis ["M1 Halo", "M2a Dec-only", "M2b SIMT", "RDNA4 WMMA", "Hot Uniform", "Hot Zipfian", "regw_q8"]
  y-axis "Tokens / sec" 0 --> 55
  bar [30.79, 41.37, 41.08, 42.07, 46.09, 47.56, 47.93]
  line [30.79, 41.37, 41.08, 42.07, 46.09, 47.56, 47.93]
```

### 3. Real-World Agent Sessions & Qualitative Evaluation (`Q4_K_M`, `256K` ctx, `hot=72`)

> [!NOTE]
> **Evaluation scope:** No formal academic benchmark suite (MMLU, SWE-bench, KL-divergence) was run on this fork. Model capability was evaluated qualitatively through multi-hour coding-agent sessions—specifically having the model build an interactive research website using **[Blood](https://blood-lang.org/)** (a new experimental programming language not in its training data) and a 3D browser game.

| Workload (Obfuscated Coding-Agent Sessions) | Prompts / Turns / Tool Calls | Context Depth | Decode `tok/s` (med / max) | Draft Acc (med) | Prefill `>=500` (med / max) | Cached TTFT (med) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 3D web game (before BF16 WMMA indexer) | `3` / `69` / `66` (`76` reqs) | `0 → 75.4K` | `52.5` / `81.3` | `84.3%` | `991` / `1,151` t/s | `223.9 ms` |
| Research site in **Blood** — Part 1 (before BF16 WMMA indexer) | `5` / `165` / `175` (`166` reqs) | `3.9K → 239.2K` | `52.2` / `76.3` | `84.3%` | `775` / `1,146` t/s | `338.4 ms` |
| Research site in **Blood** — Part 2 (**after** BF16 WMMA indexer + vision fix) | `122` reqs (`353` turns / `354` tool calls total) | `64K → 210.3K` | **`54.5`** (`57.4` at `192K–210K`) / `74.0` | **`85.0%`** (`87.2%` at `192K+`) | **`793`** / `1,080` t/s (`1,075` on `>=2K`) | **`277.9 ms`** (`291 ms` at `192K+`) |

**BF16 WMMA Indexer (`IndexerScoreWmmaGfx12`) cold needle scaling (`Q4_K_M`, `hot=72`):** `40,863` tok → **`1,248.0 t/s`**, `153,067` tok → **`1,199.2 t/s`** (only `3.9%` drop across `3.7×` depth, exact recall).

### 4. Experimental Load-Time Core Re-quantization (`HY4_DUAL_CORE_REQUANT=mixed`)

Kept strictly **off by default** and separate from raw weights—without hardware-aware calibration, converting `Q8_0 → Q5_K/Q6_K` at load time left prefill flat (`1,248 → 1,258 t/s`) and gave only a modest decode bump (`40.0 → 44.9 t/s` at `hot=84`), whereas HaloTQ-v4 strictly wins on both speed and memory.

---

## Quick Start

```sh
# Option 1: Build the self-contained image (minimal gufo-runtime base)
podman build -t hy4-dual-gpu .

# Option 2: Install into an existing Gufo environment
gufo extension install https://github.com/Implication/hy4-gufo-dual-gpu-extension --yes
```

Full setup instructions, `podman run` launch command, opt-in env vars, chronological engineering timeline, untested RDNA 3 LLM handoff notes, terminology encyclopedia, and roadmap live in **[docs/DUAL_GPU.md](docs/DUAL_GPU.md)**.
