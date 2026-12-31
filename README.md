# Hy4.1 Flash Dual-GPU Extension for Gufo

An opt-in **dual-GPU fork** of [franzmoca/hy4-gufo-extension](https://github.com/franzmoca/hy4-gufo-extension) (`v0.7.0`) for running [Tencent Hy4.1 Flash](https://huggingface.co/tencent/Hy4.1-flash) (`220B` MoE + `DFly2.1` drafter + optional vision) across a discrete AMD GPU (`gfx1201` RDNA 4, or `gfx11` RDNA 3) paired with an AMD Strix Halo APU (`gfx1151`, 128 GiB UMA).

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

---

## Hardware & Headline Results

Tested on **Radeon AI PRO R9700 (`gfx1201`, 32 GiB, 220 W cap) + AMD Strix Halo (`gfx1151`, 128 GiB UMA)** over **USB4**. Should also work on **RX 9070 / 9070 XT** (`gfx1201`, with lower `HY4_DUAL_HOT_EXPERTS`) and any RDNA 4 eGPU/PCIe card, plus a 4-step guide in [docs/DUAL_GPU.md](docs/DUAL_GPU.md#7-adapting-for-rdna-3-discrete-gpus-rx-7900-series) for **RDNA 3** (`gfx1100` / RX 7900 series). Because LatentMoE compresses routed activations to `1536` dims, **USB4 vs. OCuLink barely matters** (`~1.5–2%` decode overhead).

| Setup (`Hy4.1-flash` + `DFly2.1` + Vision) | Ctx | Load | `40.9K` Cold Prefill | `40.9K` Decode (`~45–52%` draft acc) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Upstream Single-Halo Gufo (`Q4_K_M`, `M1`) | 16K | `18 s` | `884.3 t/s` *(4K)* | `28.6–31.5 t/s` | Baseline |
| Dual-GPU `Q4_K_M` (`hot=72`, BF16 WMMA indexer) | 256K | `64.3 s` | `1,248.0 t/s` | `40.0 t/s` | `57.4 t/s` med live coding at `192K–210K` (`87.2%` draft acc) |
| **Dual-GPU HaloTQ-v4 (`4.0 bpw`, `hot=112`)** | **256K** | **`35.6 s`** | **`1,611.8 t/s`** | **`60.9 t/s`** | `56.3 t/s` Rust code (`71.5%` draft acc), `0` GPU faults |
| Dual-GPU HaloTQ-v4 (`4.0 bpw`, `hot=76`) | 512K | `46.9 s` | `1,242.1 t/s` | `45.9 t/s` | Verified `524,288` context (`29.7 GiB` core VRAM) |

---

## Quick Start

```sh
# Option 1: Build the self-contained image (minimal gufo-runtime base)
podman build -t hy4-dual-gpu .

# Option 2: Install into an existing Gufo environment
gufo extension install https://github.com/Implication/hy4-gufo-dual-gpu-extension --yes
```

Full setup instructions, `podman run` launch command, opt-in env vars, chronological engineering timeline, separated benchmarks, RDNA 3 adaptation guide, terminology encyclopedia, and roadmap live in **[docs/DUAL_GPU.md](docs/DUAL_GPU.md)**.
