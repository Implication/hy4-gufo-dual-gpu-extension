# USB4 eGPU benchmarks: check the PCIe link under load

**Record the enclosure-to-GPU PCIe speed and width during every run.** A USB4 connection can report 40 Gb/s while the card runs at PCIe Gen1 ×4. On our HY4.1-Flash system, the same five requests took 109.23 seconds at Gen1 ×4 and 94.84 seconds at Gen4 ×4. Comparing builds across those states could make a slower kernel look faster.

## What changed in the benchmark?

Strix Halo ran the cold experts. A Radeon AI PRO R9700 in an AOOSTAR AG02 handled the core and cached 72 hot experts per layer. Each split layer sends work to Halo and waits for results before continuing. Transfers in either direction can delay the next layer, even if both GPUs report high utilization.

We used Gufo 0.46.0, the same extension binary, stock Q4_K_M GGUF with no core re-quantization, DFly2.1, one greedy session, 262,144 context capacity and 2,048-row prefill chunks. No prompt tokens came from cache. Each row below compares the last Gen1 run with the Gen4 confirmation. Rates are tokens per second; input/output are actual token counts.

| Request | Input / output | Gen1 prefill | Gen4 prefill | Gen1 decode | Gen4 decode |
|---|---:|---:|---:|---:|---:|
| deep45k | 45,206 / 1,024 | 1,144.29 | 1,366.25 | 47.20 | 52.01 |
| rust0 | 53 / 64 | 240.14 | 273.61 | 63.89 | 70.93 |
| rust1 | 53 / 512 | 246.20 | 282.60 | 42.98 | 47.12 |
| rust2 | 53 / 512 | 245.85 | 282.13 | 41.54 | 45.57 |
| rust3 | 8,851 / 512 | 1,135.02 | 1,417.96 | 38.67 | 42.85 |

- Long-prompt prefill rose **19.4%** on deep45k and **24.9%** on rust3. Decode rose **9.6–11.0%** across the suite. Summed request time excluding model load fell **13.2%**.
- Both physical ports reported Gen1 ×4 in 722/722 request samples, then Gen4 ×4 in 628/628. An earlier Gen1 repeat took 109.43 seconds with 724/724 Gen1 samples. All five response hashes and draft proposed/accepted counts matched across the three runs.
- This is a single-system observation across boots, not an isolated test of a driver setting. There was one Gen4 confirmation in this comparison. Do not extrapolate a universal USB4 penalty or an OCuLink speedup.

**Separate experiment:** [pinned return staging](v0.0.2.md) changed the copy strategy on HaloTQ at 112 hot experts. The Q4_K_M comparison above did not use that path. Do not add the two percentages or attribute this decode gain to staging.

## Which speed should I trust?

Follow the GPU's PCI path from the host toward the card. Addresses below are examples, not stable identifiers.

| Observation on this system | What it measures |
|---|---|
| USB4 router: 20 Gb/s ×2 in each direction | Transport rate, not available PCIe payload bandwidth. |
| Root and tunnel-facing bridge: 2.5 GT/s ×1 | A virtual link report. It did not change between the fast and slow states. |
| ASMedia downstream port ↔ AMD switch upstream port | **The physical pair to sample.** Both reported either 2.5 GT/s ×4 (Gen1) or 16 GT/s ×4 (Gen4) during sustained inference. |
| GPU switch downstream port ↔ GPU function: 32 GT/s ×16 | Internal card link. Reading only the GPU function misses the bottleneck. |

Independent byte-checked copies on this rig also showed why direction matters. R9700 → Halo went from 0.836 to 3.822 GB/s between slow and fast observations, while Halo → R9700 went from 0.834 to 0.966 GB/s. These were separate copy tests, not throughput inferred from PCIe status. A faster link does not guarantee symmetric transfers.

## Read-only Linux check

Use `lspci -Dnn` and `/dev/dri/by-path` to identify the card, then follow its parents. In `lspci -vv`, distinguish `LnkCap` (capability), `LnkCtl2` (target) and `LnkSta` (negotiated state). A target of 16 GT/s did not prevent an actual rate of 2.5 GT/s.

```nu
^ls -l /dev/dri/by-path
lspci -Dnn
# Replace the example GPU address with the one you found.
readlink -f /sys/bus/pci/devices/0000:64:00.0
```

Choose the two adjacent ports on either side of the enclosure slot. This Nushell example prints three timestamped pairs and the time taken to read each pair. Increase the loop count to cover the entire request. Start before the workload, and keep load, prefill, decode and idle samples separate.

```nu
let ports = [0000:61:00.0 0000:62:00.0]
for i in 1..3 {
    let t = (date now)
    let pair = ($ports | each {|b|
        let p = ("/sys/bus/pci/devices" | path join $b)
        let speed = (open --raw ($p | path join current_link_speed) | str trim)
        let width = (open --raw ($p | path join current_link_width) | str trim)
        $"($b) ($speed) x($width)"
    })
    print ($t | format date "%T%.3f") ($pair | str join " | ") ((date now) - $t)
    sleep 150ms
}
```

A single mixed pair can straddle a transition because the reads are sequential. Gen1 at idle is not a failure. If both ends stay at Gen1 during sustained work, label the run accordingly. If speed changes during a run, retain the trace but exclude that run from fixed-link comparisons.

## Why a container swap can change results

During one traced shutdown the first Gen1 sample came about 101 ms after the first low-VRAM sample, **6.3 seconds before** the next container started. The link stayed at Gen1 through model load and all five requests, even with GPU utilization reaching 100%. USB4 authorization, lane count and rate stayed constant. Both bridges remained runtime-active and PCIe error counters did not increase.

That places the downshift during teardown, not inside the next model. We did not timestamp the last `/dev/kfd` close. Neither zero compute clients as the trigger nor a longer idle wait as a remedy has been established. The important symptom is **failure to return to Gen4 under load**.

### What helped on this system

The operator applied a policy while the link was already at Gen4: keep the bridges awake (`power/control=on`, `d3cold_allowed=0`) and use manual AMD power management with only the two Gen4 entries selected in `pp_dpm_pcie` (indices `1 2` on this card). The operator reported a successful swap. We confirmed the policy readbacks and sustained Gen4 during the benchmark, not persistence across repeated swaps or cold boots. The two changes were not tested independently.

Preventing a drop is different from recovering a slow link. A generic high-performance setting and a retrain at the existing target had previously left this system at Gen1. Driver state markers alone are not proof of speed.

This is **not** a portable udev recipe. State indices depend on the card and driver, and PCI IDs can match unrelated ports. Keeping bridges awake can increase idle power. Before any policy trial, record original settings, scope it to the verified device path and plan to remove the override and restore those settings. Do not reset, unbind or unplug a GPU serving inference or a display.

## Reporting a result

1. Record the runtime and extension build, weight format, expert placement, chunk size, prompt and output lengths, cache hits and draft counts. Verify response hashes for deterministic comparisons.
2. Report the loaded speed **and width at both ends**, with sample counts per state. For a swap investigation, start before shutdown and record compute-client count, GPU memory, USB4 status and PCIe error-counter deltas alongside the link.
3. Compare like with like. If the link differs, rerun the unchanged control at the new speed before crediting a model, kernel or transfer optimization. Keep an unmatched run as a separate hardware observation.

See [dual-GPU setup and benchmarks](DUAL_GPU.md) for the model split and [join profiling](JOIN_PROFILE.md) for measuring exposed wait time.
