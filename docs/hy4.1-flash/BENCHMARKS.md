# Hy4.1 Flash benchmarks

HaloTQ 4.0bpw, EXL3 4.0bpw and AngelSlim's `Q4_K_M` GGUF, each with Tencent's DFly2.1 drafter, on AMD
Strix Halo `gfx1151`, 128 GB unified memory. Measured through `gufo serve llm`
with Gufo's `model-bench`: greedy, thinking off, one timed run per cell after
a warm-up. The settings are in [bench.json](artifacts/bench.json) and the full
results in [benchmarks.json](benchmarks.json). There is no llama.cpp reference.
Quality is compared in the
[HaloTQ repository](https://github.com/franzmoca/HaloTQ/blob/main/benchmarks/hy4.1-flash.md).

All rates are tokens per second.

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

| Depth | Prefill, HaloTQ | Prefill, EXL3 | Prefill, `Q4_K_M` | Decode, HaloTQ | Decode, EXL3 | Decode, `Q4_K_M` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 926 | 804 | 889 | 25.2 | 23.8 | 20.6 |
| 8,192 | 916 | 805 | 877 | 25.1 | 23.7 | 20.5 |
| 16,384 | 888 | 777 | 856 | 25.1 | 23.6 | 20.5 |
| 32,768 | 842 | 744 | 814 | 24.7 | 23.4 | 20.3 |

## Single user, DFly2.1

Mixed is prose; repetitive copies a passage of the prompt, the best case for
drafting.

| Depth | Mixed, HaloTQ | Mixed, EXL3 | Mixed, `Q4_K_M` | Repetitive, HaloTQ | Repetitive, EXL3 | Repetitive, `Q4_K_M` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 34.5 | 32.4 | 28.7 | 111.4 | 95.4 | 91.2 |
| 8,192 | 35.4 | 32.1 | 27.8 | 119.5 | 101.7 | 96.0 |
| 16,384 | 37.7 | 29.8 | 30.9 | 112.4 | 95.7 | 90.0 |
| 32,768 | 32.0 | 30.6 | 26.2 | 107.3 | 93.1 | 81.7 |

## Multiple users, autoregressive

The same prompt and reply lengths, context 4,096 per user. Every session is
prefilled before the timed decoding; rates are summed over the users.

| Users | HaloTQ | EXL3 | `Q4_K_M` |
| ---: | ---: | ---: | ---: |
| 1 | 25.2 | 23.8 | 20.5 |
| 2 | 45.7 | 43.6 | 37.7 |
| 4 | 77.3 | 73.4 | 64.3 |
| 6 | 101.7 | 93.3 | 81.9 |
| 8 | 122.6 | 111.8 | 94.9 |

## Multiple users, DFly2.1

| Users | Mixed, HaloTQ | Mixed, EXL3 | Mixed, `Q4_K_M` | Repetitive, HaloTQ | Repetitive, EXL3 | Repetitive, `Q4_K_M` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 36.2 | 31.7 | 28.3 | 117.0 | 99.9 | 93.3 |
| 2 | 61.2 | 52.2 | 47.4 | 148.0 | 118.9 | 117.8 |
| 4 | 96.6 | 82.9 | 74.2 | 172.7 | 132.6 | 135.5 |
| 6 | 101.4 | 93.3 | 81.8 | 152.8 | 103.4 | 120.7 |
| 8 | 122.3 | 111.6 | 94.8 | 181.6 | 127.0 | 138.9 |

From 6 users DFly2.1 stops drafting, so prose decodes as without a drafter.

## Loading time

Cold model files to HTTP readiness. The EXL3 files were on a slower drive
(PCIe 3 instead of PCIe 4).

| Format | Ready (s) |
| --- | ---: |
| HaloTQ | 16.2 |
| EXL3 | 51.7 |
| `Q4_K_M` | 18.0 |

## Memory occupation

Peak device memory in use, vision tower included, in GiB.

| Workload | HaloTQ | EXL3 | `Q4_K_M` |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 83.8 | 83.0 | 99.1 |
| 16K prefix, pp4096 + tg128 | 90.0 | 89.7 | 105.2 |
