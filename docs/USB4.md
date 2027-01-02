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

## What we applied on Linux

We made two separate host changes. Neither is part of the HY4 extension or a prerequisite for using it. **The patched Thunderbolt driver was already loaded during the slow Gen1 run.** The later Gen4 result followed a reboot and a PCIe power-policy change. It does not isolate the effect of either change.

### 1. Thunderbolt driver: Donnerkeule ringfix

We used the [thunderbolt-ringfix tools](https://github.com/gufo-org/donnerkeule/tree/main/tools/thunderbolt-ringfix) from [gufo-org/donnerkeule](https://github.com/gufo-org/donnerkeule). We installed the patched Linux `thunderbolt` module via DKMS, **not** the host-to-host RDMA stack or a USB4 H2H firmware tweak.

| Patch | Driver problem addressed |
|---|---|
| `0001` | Prevent an XDomain response from matching a request that can then be released twice. |
| `0002` | Flush the AMD host controller's interrupt-status clear so a delayed write cannot erase a later completion. |
| `0003` | Batch that clear and read-back for eligible rings, then rescan for completions. |
| `0004` | Unregister unplugged XDomains before removing their domain to avoid stale devices on teardown. |

Upstream's stall and bandwidth tests used **two hosts**, not an eGPU. These patches do not select a PCIe generation. We have not established that they fix this enclosure's boot or link behavior.

**Build and lifecycle.** On CachyOS kernel `7.4.0-6-cachyos-bore` we used upstream's [build-dkms.sh](https://github.com/gufo-org/donnerkeule/blob/main/tools/thunderbolt-ringfix/build-dkms.sh) with the exact kernel release, matching headers and DKMS. It prepares `drivers/thunderbolt`, applies the patches and packages a replacement module. Review the script and patches at a pinned revision before running anything privileged. Use `--out DIR` to inspect the prepared sources first. If the distribution modifies this driver, supply its matching patched sources with `--src` as described upstream. Check module signing, the initramfs and a stock-kernel recovery option before a planned reboot.

After boot, check the **running** driver, not just the installation log:

```nu
^uname -r
dkms status -k (^uname -r)
modinfo -n thunderbolt
modinfo -F srcversion thunderbolt
open --raw /sys/module/thunderbolt/srcversion | str trim
```

Our `thunderbolt-ringfix/7.4.0.2` was installed with the original module archived. The path ended in `updates/dkms/thunderbolt.ko.zst`, not the `extra/` example in the upstream guide. The last two lines matched. A mismatch can mean an older module was loaded at boot; a missing source version makes this check inconclusive.

**Kernel updates:** our package restricts builds to `^7\.4\.0-[^+]*$`. A different base version can silently use the stock driver. Recheck coverage after every kernel update. Review which patches are already upstream and rebuild for the new sources only if needed. Do not force a failed patch or copy a module between kernels.

**Rollback:** during a maintenance window, remove the matching DKMS package using the [upstream undo procedure](https://github.com/gufo-org/donnerkeule/tree/main/tools/thunderbolt-ringfix#install), confirm the stock driver and initramfs are available, reboot and repeat the checks. Do not unload a live GPU's transport driver.

### 2. PCIe power policy: preserve an already-fast link

With both physical ports at Gen4 ×4, the operator installed a local `99-egpu-pcie-gen4.rules` udev policy. Its intent was to keep the physical link fast when the last compute workload exits. This is separate from the driver patches above.

| Target | Event | Settings used here |
|---|---|---|
| Root port, ASMedia bridges and AMD switch ports on the eGPU path | PCI add or change | `power/control=on` prevents runtime autosuspend; `d3cold_allowed=0` disallows the deepest off state. |
| R9700 after `amdgpu` binds | PCI add, bind or change with driver present | Same power settings, then `power_dpm_force_performance_level=manual` and `pp_dpm_pcie` set to `1 2`. |

On this R9700, level 0 reported 2.5 GT/s ×4 and levels 1 and 2 both reported 16 GT/s ×4 at different clocks. **These are table indices, not PCIe generation numbers.** Read the target card's table first. Do not copy indices across devices or match bridges by PCI ID alone: another root port on this machine had the same ID. Restrict any rule to the verified eGPU path. Keeping bridges awake and using manual power management can increase idle power or change other clock behavior.

Read-only checks for the example topology above (replace the addresses; the first command checks rule syntax only):

```nu
sudo -n udevadm verify /etc/udev/rules.d/99-egpu-pcie-gen4.rules
print (open --raw /sys/bus/pci/devices/0000:64:00.0/power_dpm_force_performance_level | str trim)
print (open --raw /sys/bus/pci/devices/0000:64:00.0/pp_dpm_pcie | str trim)
for b in [0000:61:00.0 0000:62:00.0 0000:64:00.0] {
    let p = ("/sys/bus/pci/devices" | path join $b)
    print $b (open --raw ($p | path join power/control) | str trim) (open --raw ($p | path join d3cold_allowed) | str trim)
}
```

The operator reported a successful container swap. We verified `on`, `0`, `manual` and both Gen4 markers, then measured 628/628 paired Gen4 samples under inference. Driver markers alone do not prove the link is locked. We did not test the two policy changes independently or verify repeated swaps and cold boots. For a durability test, trace shutdown, the idle gap, the next load and the first long request. A boot-only check can miss a late-attached GPU.

**Prevention is not recovery.** A generic high-performance setting and a retrain at the existing target had previously left this system at Gen1. We have not shown that applying the rule to a stuck Gen1 link recovers it.

**Rollback:** record each device's original policy before changing it. Disable the local override, reload the rules and restore the recorded values during maintenance. Reloading rules alone does not revert live sysfs writes. Verify the readbacks and loaded link again. Do not reset, unbind or unplug a GPU serving inference or a display.

## Reporting a result

1. Record the runtime and extension build, weight format, expert placement, chunk size, prompt and output lengths, cache hits and draft counts. Verify response hashes for deterministic comparisons.
2. Report the loaded speed **and width at both ends**, with sample counts per state. For a swap investigation, start before shutdown and record compute-client count, GPU memory, USB4 status and PCIe error-counter deltas alongside the link.
3. Compare like with like. If the link differs, rerun the unchanged control at the new speed before crediting a model, kernel or transfer optimization. Keep an unmatched run as a separate hardware observation.

See [dual-GPU setup and benchmarks](DUAL_GPU.md) for the model split and [join profiling](JOIN_PROFILE.md) for measuring exposed wait time.
