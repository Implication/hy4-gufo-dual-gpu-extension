# Dual-GPU Mode (RDNA 4 / RDNA 3 eGPU + Strix Halo)

This guide covers the opt-in dual-GPU execution path (`HY4_DUAL_GPU=1`) for
running `Hy4.1-flash` (`220B` MoE + `DFly2.1` drafter + optional vision) across
a discrete AMD GPU and an AMD Strix Halo APU (`gfx1151`, 128 GiB UMA).

Single-GPU behavior is untouched when `HY4_DUAL_GPU` is unset or `0`.

---

## 1. Hardware Compatibility & Interconnects

### Tested Hardware
| Role | Device | Memory Role | Measured Bandwidth |
| :--- | :--- | :--- | :---: |
| **Core GPU (`core_dev_`)** | Radeon AI PRO R9700 (`gfx1201`, RDNA 4, 32 GiB GDDR6, 220 W cap) | Always-active core (`5.73 GiB` HaloTQ / `7.61 GiB` Q4_K_M) + `256K` KV/indexer + `DFly2.1` (`742 MiB`) + top-K hot experts (`13.6–15.2 GiB`) | `557.5 GB/s` |
| **Expert GPU (`halo_dev_`)** | AMD Strix Halo (`gfx1151`, RDNA 3.5, 128 GiB LPDDR5X-8000 UMA) | Cold routed MoE experts (`69.55 GiB` HaloTQ / `83.35 GiB` Q4_K_M, `0` swap) + optional `mmproj` vision sidecar (`930 MiB`) | `211.2 GB/s` |
| **Interconnect** | USB4 PCIe tunneling | Compressed `1536`-dim LatentMoE activations + expert IDs/weights (`~100 KB/layer` decode, `~12.6 MB/layer` prefill) | Direction and copy method dependent |
| **Storage** | Local NVMe SSD | Direct `pread` of the `63.4 GB` FP8 Engram table (zero GPU RAM) | — |

### Other GPUs
- **RDNA 4 (`gfx1201`) — RX 9070 / RX 9070 XT and any `gfx1201` eGPU/PCIe card:**  
  Works out of the box with the same `gfx1151;gfx1201` fat binary. On **16 GiB** cards (RX 9070 / 9070 XT), lower `HY4_DUAL_HOT_EXPERTS` (start at `0`–`24`) and use `--context 65536` or `131072` so the core + KV + drafter fit comfortably inside 16 GiB.
- **RDNA 3 (`gfx1100` / `gfx1101` / `gfx1102`, e.g. RX 7900 XTX / XT / GRE):**  
  *(Untested speculation)* Gufo and `hy4-gufo-extension` are natively RDNA 3 (`gfx11`) engines, so no kernel rewrites should be required. See [Section 7](#7-adapting-for-rdna-3-discrete-gpus-rx-7900-series-untested) below for an untested starting guide intended for a coding LLM or tinkerer.
- **USB4 vs. OCuLink vs. Desktop PCIe:**  
  We tested USB4 only. The earlier 4% prefill estimate understated how much the return path mattered. With `HY4_HALO_STAGE=1`, prefill throughput rose 18.13% on a 45,206-token prompt and 18.43% on an 8,851-token prompt. Decode was effectively unchanged. These are [comparisons of two transfer strategies](v0.0.2.md), not estimates of the cost of USB4 relative to OCuLink or desktop PCIe.

---

## 2. Architecture

```mermaid
flowchart LR
  NVMe["NVMe Storage\n(63.4 GB FP8 Engram, direct pread)"]
  subgraph Core["Core GPU (RDNA 4 gfx1201, 32 GiB GDDR6, 557.5 GB/s)"]
    CoreWeights["Always-active core (5.7-7.6 GiB)\nKV + Indexer + DFly2.1 (742 MiB)"]
    HotExp["Top-K Hot Experts/layer\n(10.3-15.2 GiB, Zipfian)"]
  end
  subgraph Halo["Expert GPU (Strix Halo gfx1151, 128 GiB UMA, 211.2 GB/s)"]
    ColdExp["Cold Routed MoE Experts\n(69.6-83.4 GiB native heap, 0 swap)"]
    Vision["Vision Sidecar (optional)\n(mmproj BF16, 930 MiB)"]
  end
  NVMe -->|"Engram rows"| CoreWeights
  Core -->|"USB4 (tested)\n1536-dim latent + cold IDs/weights"| Halo
  Halo -->|"Posted-write partial MoE sum"| Core
  Vision -->|"Host-staged image rows"| CoreWeights
```

### Intra-Layer Hot-Expert Splitting
Offloading *whole* MoE layers onto the discrete GPU hurts performance because it shifts sequential work onto one device and exhausts VRAM. Instead, every MoE layer is split **concurrently**:

```mermaid
sequenceDiagram
  participant Core as Core GPU (gfx1201)
  participant Halo as Strix Halo (gfx1151)
  Core->>Core: hy4_route -> logits & top-16 slots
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

- Cross-GPU sync uses a 64-slot event ring (`ev_to_halo_`, `ev_to_core_`) with `hipSetDevice(core_dev_)` guards on worker entry points.
- The vision encoder (`mmproj-Hy4.1-flash-BF16.gguf`) runs on `halo_dev_` (`gfx1151`) at zero discrete-GPU VRAM cost and stages encoded image embeddings to `core_dev_` through pinned host memory (avoiding USB4 `SDMA0` peer-read page faults).

---

## 3. Setup & Running

### Step 1: Download Weights (HaloTQ-v4 Recommended)

HaloTQ-v4 (`4.0 bpw`) is faster, smaller (`75.4 GiB` resident vs `90.9 GiB`), and higher quality than `Q4_K_M`, and bundles the drafter, Engram, and vision sidecar in one repo:

```sh
pip install -U huggingface_hub
hf download Tsuru93/Hy4.1-flash-HaloTQ-v4 --local-dir /path/to/models/Hy4.1-flash-HaloTQ-v4
```

*(If you prefer `Q4_K_M` GGUF instead, download `AngelSlim/Hy4.1-flash-GGUF` plus `model-00132-of-00132.safetensors` from `tencent/Hy4.1-flash` and `mmproj-Hy4.1-flash-BF16.gguf` from `Xylolabs/Hy4.1-flash-GGUF`.)*

### Step 2: Build the Container (or Install Directly)

**Option A — Self-contained `Containerfile` (recommended):**  
Uses `ghcr.io/gufo-org/toolboxes/gufo-runtime:latest` (Gufo's minimal Nix-based runtime, no Ubuntu bloat) with this extension pre-compiled inside:

```sh
git clone https://github.com/Implication/hy4-gufo-dual-gpu-extension.git
cd hy4-gufo-dual-gpu-extension
podman build -t hy4-dual-gpu .
```

**Option B — Install into an existing Gufo extensions volume:**

```sh
gufo extension install https://github.com/Implication/hy4-gufo-dual-gpu-extension --yes
```

> [!NOTE]
> **Nix flake note:** Upstream `flake.nix` is kept intact, but native `nix build` outside `ghcr.io/gufo-org/toolboxes/gufo-runtime:latest` has **not been tested** with these dual-GPU changes. All benchmarks here were built and run via `podman` using `gufo-runtime:latest`.

### Step 3: Launch the Server

```sh
podman run -d --name gufo-hy4-9000 \
  --security-opt seccomp=unconfined --ipc=host \
  --device /dev/kfd --device /dev/dri \
  --group-add keep-groups --ulimit memlock=-1:-1 \
  -p 9000:9000 \
  -e ROCR_VISIBLE_DEVICES=0,1 \
  -e HY4_DUAL_GPU=1 \
  -e HY4_DUAL_HOT_EXPERTS=112 \
  -v /path/to/models:/models:ro \
  hy4-dual-gpu \
  gufo serve llm \
    --model /models/Hy4.1-flash-HaloTQ-v4/4.0bpw \
    --dfly-model /models/Hy4.1-flash-HaloTQ-v4/drafter/Hy4.1-flash-DFly2.1.safetensors \
    --mmproj /models/Hy4.1-flash-HaloTQ-v4/vision/mmproj-Hy4.1-flash-BF16.gguf \
    --served-model-name hy4.1-flash \
    --host 0.0.0.0 --port 9000 \
    --context 262144 --sessions 1
```

> [!TIP]
> **Calibrating `hot_experts.txt`:** Run one short session with `-e HY4_DUAL_HOT_PROFILE_OUT=/work/hot_experts.txt` and stop the container cleanly (`podman stop`, not `kill`). On subsequent runs, pass `-e HY4_DUAL_HOT_PROFILE=/work/hot_experts.txt` to cache the exact Zipfian top-K experts for your workload (raises hit rate from `~16%` uniform to `~59%+`).

> [!IMPORTANT]
> **AMD KFD / TTM teardown:** Wait `sleep 6` after `podman rm -f gufo-hy4-9000` before launching a new GPU container so KFD finishes flushing workqueues and TTM frees Halo GTT memory.

---

## 4. Environment Variables (All Opt-In)

Everything added by this fork is controlled by environment variables. If you don't want a feature, leave it unset or set to `0`/`off`.

| Variable | Default | Purpose |
| :--- | :---: | :--- |
| `HY4_DUAL_GPU` | `0` | Master switch (`1` with `ROCR_VISIBLE_DEVICES=0,1` enables dual-GPU mode; `0` behaves identically to upstream). |
| `HY4_DUAL_HOT_EXPERTS` | `80` | Intra-layer hot experts cached per layer on the discrete GPU (`0` disables hot-splitting; `112` is optimal for 32 GiB R9700 + HaloTQ-v4 at `256K`, `76` for `512K`). |
| `HY4_DUAL_HOT_PROFILE` | *(unset)* | Path to a per-layer Zipfian hot-expert ranking file (`id:count ...` per line). Without it, experts `0..K-1` are cached. |
| `HY4_DUAL_HOT_PROFILE_OUT` | *(unset)* | Path to dump observed per-layer routing counts on clean shutdown (`~Model()`). |
| `HY4_DUAL_PREFILL_CHUNK` | `2048` | Max prefill chunk rows (`16`–`4096`). |
| `HY4_DUAL_CORE_EXPERT_LAYERS` | `0` | Whole MoE layers kept on the discrete GPU. Leave at `0`; whole-layer offload hurts balance. |
| `HY4_DUAL_CORE_REQUANT` | `off` | **Experimental (GGUF only):** load-time re-quantization of core `Q8_0` weights (`off`, `q6_k`, `q5_k`, `mixed`). Not needed with HaloTQ-v4; see Section 6B. |

---

## 5. Chronological Engineering Timeline

1. **Baseline (`llama-server` dual-GPU → Single-Halo Gufo `M1`):**  
   Stock `llama-server` topped out at `21–22 t/s` (`~200 t/s` prefill) due to ~1,550 unfused micro-kernels. Upstream single-Halo Gufo (`M1`) immediately jumped to `28.6–31.5 t/s` decode and `884 t/s` prefill.
2. **M2a — Dual-GPU Decode Split (`chunk=16`):**  
   Moved always-active core + KV + `DFly2.1` onto the R9700 (`gfx1201`) and routed MoE experts onto Strix Halo (`gfx1151`). Decode jumped to `38–41 t/s` with **exact parity**, while unported prefill stalled at `84 t/s` and cold load took `303 s` (4 KB mmap page faults over USB4).
3. **M2b — Pinned Staging Loader + SIMT Prefill:**  
   Added a 64 MiB pinned host staging buffer (cold load `303 s → 34 s`) and SIMT prefill (`84 → 437 t/s`).
4. **RDNA 4 (`gfx1201`) FP16/BF16 WMMA Port:**  
   Split RDNA 3-only sources in `extension.cmake` and ported `MlaPrefill`, `MlaPrefill64`, `MlaAbsorb`, `GemmNtBf16Wmma`, `KLoop`, and `regw_q8_tile` to `gfx1201` WMMA (`8*half + i` layout). Prefill jumped to `1,061 t/s` with exact parity.
5. **Intra-Layer Hot-Expert Splitting (Uniform → Zipfian):**  
   Whole-layer offload (`CORE_EXPERT_LAYERS=4..9`) failed because it overloaded the R9700. Splitting *inside* every layer via `hy4_split_route_peer_copy` + `-1` slot skipping broke the ceiling: `48 t/s` decode (`51.8 t/s` at 4K ctx) and `1,282–1,354 t/s` prefill.
6. **Real-World `239K` Stress Test & BF16 WMMA Indexer (`IndexerScoreWmmaGfx12`):**  
   Multi-hour coding sessions revealed prefill dropping `~34%` by `200K+` context because `IndexerScoreRows` ran a scalar FP32 loop over all pooled groups. Porting it to `gfx1201` BF16 WMMA flattened deep prefill (`1,248 → 1,199 t/s` from `41K → 153K`, only `3.9%` drop) and cut deep cached TTFT by `18.7%`.
7. **Halo-Hosted Vision Sidecar:**  
   Ran the existing `gfx1151` vision kernels on `halo_dev_` (`0` R9700 VRAM). Hit an R9700 `SDMA0` read fault when `hipMemcpyPeer` read Halo's heap over USB4; fixed permanently by staging the small encoded image rows through pinned host memory (`0` faults across 56+ min of live use).
8. **Load-Time `Q8_0` Core Re-quantization (`HY4_DUAL_CORE_REQUANT=mixed`):**  
   Tested shrinking R9700's `5.47 GiB` `Q8_0` core weights to `Q5_K`/`Q6_K` at load time. Freed `1.9 GiB` VRAM and gave `+8–12%` decode when paired with `hot=84`, but left prefill flat (`1,248 → 1,258 t/s`) because naive GGML re-quantization wasn't hardware-aware. Kept strictly opt-in (`off` by default).
9. **Dual-GPU HaloTQ-v4 (`4.0 bpw` + `gfx1201` INT8 WMMA Port):**  
   Ported all 9 INT8 WMMA kernels in `halotq.hip.cpp` to `gfx1201` and wired HaloTQ into the dual-GPU hot-expert pipeline. Unlocked `hot=112` at `256K` (`35.6 s` load, **`1,611.8 t/s`** `41K` cold prefill, **`60.9 t/s`** decode at `51.8%` draft acc) and verified **`512K` context** (`hot=76`).

---

## 6. Benchmarks (Separated by Weight Format)

Before comparing runs, [sample both ends of the enclosure PCIe link during inference](USB4.md). A container swap can leave the card at Gen1 ×4 without changing the reported USB4 rate. The guide separates this effect from HaloTQ return staging and includes matched Q4_K_M results.

### 6A. Untouched `Q4_K_M` GGUF (`AngelSlim/Hy4.1-flash-GGUF` + `DFly2.1`)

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

**BF16 WMMA Indexer (`IndexerScoreWmmaGfx12`) on untouched `Q4_K_M` (`256K` ctx, `hot=72`):**
- **Evaluation note:** No formal academic eval suite (MMLU, SWE-bench, KL-divergence) was run; capability was evaluated qualitatively by having the model build a 3D browser game (`3` prompts, `69` turns, `66` tool calls) and an interactive research website written in **[Blood](https://blood-lang.org/)** (a brand-new programming language absent from its training data; `9` prompts, `353` turns, `354` tool calls, up to `239K` context).
- Cold needle recall: `40,863` tok → **`1,248.0 t/s`** prefill; `153,067` tok → **`1,199.2 t/s`** prefill (only `3.9%` drop across `3.7×` depth, exact recall).
- Live coding-agent sessions (`122` reqs post-fix, `210.3K` max ctx, `0` GPU faults):
  - `128K–192K` prefill `>=500`: `718 → 793 t/s` (**+10.4%**); cached TTFT `330 → 279 ms` (**−15.5%**)
  - `192K–256K` prefill `>=500`: `692 → 776 t/s` (**+12.1%**); cached TTFT `358 → 291 ms` (**−18.7%**); decode **`57.4 t/s`** med (`87.2%` draft acc)

### 6B. Experimental Load-Time Core Re-quantization (`Q4_K_M` + `HY4_DUAL_CORE_REQUANT=mixed`)

> [!NOTE]
> Kept separate from raw weights and **off by default**. Because this converts `Q8_0 → Q5_K/Q6_K` without hardware-aware calibration, prefill stayed flat and decode only gained `+8–12%`—HaloTQ-v4 (Section 6C) strictly outperforms it.

| Config (`256K` ctx, `Q4_K_M`) | Load | R9700 VRAM | `40.9K` Cold Prefill | `40.9K` Decode (`~45–47%` draft acc) |
| :--- | :---: | :---: | :---: | :---: |
| `hot=72`, `HY4_DUAL_CORE_REQUANT=off` (`Q8_0`) | `64.3 s` | `28,660 MiB` | `1,248.0 t/s` | `40.0 t/s` |
| `hot=72`, `HY4_DUAL_CORE_REQUANT=mixed` | `59.2 s` | `26,702 MiB` (−1.9 GiB) | `1,245.0 t/s` | `43.2 t/s` (+8.0%) |
| `hot=84`, `HY4_DUAL_CORE_REQUANT=mixed` | `57.2 s` | `28,784 MiB` | `1,258.3 t/s` | `44.9 t/s` (+12.3%) |

### 6C. Dual-GPU HaloTQ-v4 (`Tsuru93/Hy4.1-flash-HaloTQ-v4` `4.0 bpw` + `DFly2.1` + Vision)

| Config (`HaloTQ-v4`, `0` GPU faults) | Load | R9700 VRAM | Halo Experts / Host Free | Rust SPSC (`512` tok) | `40.9K` Cold Prefill | `40.9K` Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `512K` + `hot=64` | `44.1 s` | `28,006 MiB` (`4.6 GiB` free) | `69.55 GiB` / `48.1 GiB` free | `46.9 t/s` (`74.3%` draft acc) | `1,225.6 t/s` | `54.0 t/s` (`53.3%` draft acc) |
| `512K` + `hot=76` | `46.9 s` | `29,740 MiB` (`2.9 GiB` free) | `69.55 GiB` / `48.1 GiB` free | `47.6 t/s` (`73.1%` draft acc) | `1,242.1 t/s` | `45.9 t/s` (`43.5%` draft acc) |
| `256K` + `hot=100` | `36.6 s` | `28,852 MiB` (`3.8 GiB` free) | `69.55 GiB` / `48.1 GiB` free | `51.6 t/s` (`66.8%` draft acc) | `1,586.8 t/s` | `54.0 t/s` (`44.5%` draft acc) |
| **`256K` + `hot=112`** *(recommended)* | **`35.6 s`** | **`30,330 MiB`** (`2.3 GiB` free) | **`69.55 GiB` / `48.1 GiB` free** | **`56.3 t/s`** (`71.5%` draft acc) | **`1,611.8 t/s`** | **`60.9 t/s`** (`51.8%` draft acc) |

---

## 7. Adapting for RDNA 3 Discrete GPUs (RX 7900 Series — Untested)

> [!WARNING]
> **Untested speculation:** None of the RDNA 3 discrete GPU steps below have been tested on real hardware. They are written as a reasoned starting point for a coding LLM or contributor who has an RDNA 3 dGPU + Strix Halo box.

Gufo and `hy4-gufo-extension` are natively RDNA 3 (`gfx11`) engines, so an RDNA 3 eGPU/dGPU (`gfx1100` for RX 7900 XTX / XT / GRE, `gfx1101` for RX 7800 XT / 7700 XT, `gfx1102` for RX 7600) should need **zero WMMA kernel ports**.

If you (or a coding agent) want to build for an RDNA 3 discrete GPU + Strix Halo:

1. **In `extension.cmake`**, add your dGPU's target (e.g. `gfx1100`) to all three HIP architecture properties:
   - `gufo_hy4flash_mmq`: `HIP_ARCHITECTURES "gfx1151;gfx1100"`
   - `gufo_hy4flash_hip`: `HIP_ARCHITECTURES "gfx1151;gfx1100"`
   - `gufo_hy4flash_gfx11`: `HIP_ARCHITECTURES "gfx1151;gfx1100"` (optional—vision already runs on `halo_dev_` `gfx1151` anyway)
2. **In `kernels/rocm/hy4_kernels.hip.cpp`**, `IndexerScoreWmmaGfx12` is automatically skipped on `gfx11` (`IsGfx12Device()` returns `false`), falling back cleanly to `IndexerScoreRows`.
3. **Tune `HY4_DUAL_HOT_EXPERTS` for your dGPU VRAM:**
   - **24 GiB (RX 7900 XTX):** try `HY4_DUAL_HOT_EXPERTS=56` at `256K` (`~64–72` at `128K`) with HaloTQ-v4.
   - **20 GiB (RX 7900 XT):** try `HY4_DUAL_HOT_EXPERTS=32` at `256K` (`~48` at `128K`) with HaloTQ-v4.
   - **16 GiB (RX 7800 XT / 7900 GRE):** try `HY4_DUAL_HOT_EXPERTS=0`–`16` at `128K`.
4. **Rebuild & run** with `ROCR_VISIBLE_DEVICES=0,1 HY4_DUAL_GPU=1`. `Model::Load` / `Model::LoadHaloTq` automatically selects the discrete GPU (`prop.integrated == 0`) as `core_dev_` and Strix Halo (`prop.integrated != 0`) as `halo_dev_`.

---

## 8. Terminology Encyclopedia

- **LatentMoE:** Instead of routing full-width hidden states (`3072` dims) into every MoE expert, `Hy4.1-flash` projects activations into a compressed `1536`-dim latent space first. This reduces bytes per token, but large batches still expose transfer latency. The direction and method of the copy matter.
- **Zipfian Hot-Expert Splitting:** Real workloads don't use all 512 experts equally—a small "head" of hot experts handles the majority of tokens. Caching the top-K hot experts per layer on the fast discrete GPU while Strix Halo runs the cold tail lets both GPUs work in parallel inside every layer.
- **MLA (Multi-head Latent Attention):** Compresses the attention KV cache into a low-rank latent vector (`576` dims, `13.8 KB/token` in `binary16`), so `256K` context takes only `~3.5 GiB` on the discrete GPU.
- **`kpool` Sparse Indexer:** Scores compressed 4-token key pools across the full context and picks only the top `2,048` positions for MLA attention to read—keeping attention bounded at long context.
- **Engram:** A `63.4 GB` hash-indexed N-gram lookup table stored on NVMe and read directly via `pread` per token, offloading static factual/pattern memory completely off GPU RAM.
- **Speculative Decoding & Draft Acceptance (`draft acc`):** A tiny `742 MiB` drafter (`DFly2.1`) guesses up to `7` next tokens ahead, and the `220B` target model verifies all `7` in a single forward pass. `draft acc` is `accepted / proposed`—it measures **speedup** (not model intelligence): `~85%` on structured code multiplies raw decode speed by `~3×`, while `~50–65%` on open-ended prose gives a smaller multiplier with mathematically identical output quality.
- **HaloTQ:** Hardware-aware Hadamard-rotated trellis quantization (`4.0 bpw`) designed by `@franzmoca` for `Hy4.1-flash`, combining faster fused INT8 WMMA dequant with higher quality than `Q4_K_M`.
- **WMMA (`gfx11` vs `gfx12`):** AMD's Wave Matrix Multiply-Accumulate instructions (`16×16×16`). RDNA 3 (`gfx11`) uses 16-element fragments and `2*e + half` row layout; RDNA 4 (`gfx12`) uses 8-element fragments (`half8`/`bf16x8`/`i32x2`) and `8*half + e` row layout.
- **UMA / GTT vs. GDDR6:** Strix Halo's 128 GiB Unified Memory Architecture (`211 GB/s`) holds the huge cold expert pool without swapping, while the discrete GPU's 32 GiB GDDR6 (`557.5 GB/s`) accelerates the always-active core, KV cache, and hot experts.
- **KFD / TTM / SDMA0:** Linux AMD GPU kernel subsystems—KFD manages compute queues, TTM manages VRAM/GTT memory teardown (hence `sleep 6` between container restarts), and SDMA0 is the hardware DMA copy engine.

---

## 9. Roadmap

1. **Upstream `gfx1201` support in Gufo itself *(biggest win)*:**  
   Upstream `gufo-runtime:latest` currently compiles its internal `component-cache-v1` KV-snapshot kernels for `gfx1151` only, causing `capture_failed reason=invalid kernel file` on RDNA 4. Single-session `reuse=live` works fine, but adding `gfx1201` upstream unlocks **instant host-RAM KV-cache checkpointing**, multi-session switching, and concurrency across multiple agents with `48 GiB` of free Halo RAM.
2. **Asymmetric Dual-GPU HaloTQ quantization:**  
   Pack the ~400 cold experts on Strix Halo at `3.0–3.5 bpw` (directly speeding up Halo's `211 GB/s` bus) while keeping the core + top-112 hot experts on R9700 at `4.0–4.5 bpw`.
3. **Quantized KV cache (`binary16` → `FP8`/`Q8`):**  
   Frees `~1.8 GiB` of discrete-GPU VRAM at `256K` (`~3.6 GiB` at `512K`), allowing more hot experts at ultra-long context.
4. **RDNA 4 kernel stall profiling:**  
   Investigate why `hy4_f16_mm` sits around `192 W` on R9700 while HaloTQ INT8 WMMA reaches `218 W`.

---

## 10. Credits & Upstream

- **Original Extension & HaloTQ:** [franzmoca/hy4-gufo-extension](https://github.com/franzmoca/hy4-gufo-extension) (`v0.7.0`) and [HaloTQ](https://github.com/franzmoca/HaloTQ) by Francesco Moca ([@franzmoca](https://github.com/franzmoca))
- **Runtime:** [Gufo](https://github.com/gufo-org/gufo) (`gufo-org/gufo`)
- **Base Model & Drafter:** [Tencent Hy4.1 Flash](https://huggingface.co/tencent/Hy4.1-flash) and `DFly2.1`
- **Model Weights & Sidecars:**
  - [Tsuru93/Hy4.1-flash-HaloTQ-v4](https://huggingface.co/Tsuru93/Hy4.1-flash-HaloTQ-v4) (`4.0 bpw` HaloTQ pack)
  - [AngelSlim/Hy4.1-flash-GGUF](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF) (`Q4_K_M` GGUF + FP8 Engram)
  - [Xylolabs/Hy4.1-flash-GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) (`mmproj-Hy4.1-flash-BF16.gguf` vision sidecar)
