# Cross-architecture measurements (v0.5.2 / v0.4.0)

v0.5.x refines the AVX-512 VBMI/BW kernels with zero masked memory loads/stores across all VBMI short, bulk-tail, NT-peel, MIME-76, and whitespace kernels (eliminating Zen 5 4 KiB page-boundary ROB-drain and untouched-page fault-suppression stalls), `vmovdqa32 {%k5/%k6/%k7}` contiguous 3×64 B decode packing, L1d-writeback Store-Queue pacing (`20–160 KiB` separated `vmovdqu64 + vpermb` encode & interleaved contiguous decode), L3 RFO `prefetchw +2048 B` (`640 KiB–6 MiB`), 4×2 modulo-scheduled L1/L2 software pipelining, Bézout arbitrary-alignment NT64 decode peeling (`gcd(3, 64) = 1`), and a persistent spin-then-park multi-core pool with LLC-aware NT64 streaming.

| Machine | CPU class | `yolow64` tier | Measured on |
|---|---|---|---|
| AMD EPYC (Zen 5, InstaBox 4C VM) | AVX-512 incl. VBMI, VBMI2 | `Avx512Vbmi2` | **v0.5.2** (3-process medians) |
| Intel Xeon Platinum 8173M (Skylake-SP, cloud VM) | AVX-512 BW/VL, no VBMI | `Avx512Bw` (from 512 B) | v0.4.0 (single-session) |
| AMD Ryzen 7 5700X (Zen 3, KVM, 6 vCPU) | AVX2 + BMI2, no AVX-512 | `Avx2` | v0.4.0 (3-process medians) |

## AMD EPYC Zen 5 (AVX-512 VBMI / VBMI2, v0.5.2)

Three-process medians on an InstaBox 4-core AMD EPYC Zen 5 VM (`taskset -c 0` for single-core, `taskset -c 0-3` for parallel, Rust 1.99.0, fat LTO). Strict encode / decode in GB/s: `yolow64` / `base64-turbo` / `simdutf`.

| Input | Encode | Decode |
|---:|---|---|
| 192 B | 37.2 / 28.0 / **37.4** | **31.2** / 16.6 / 15.9 |
| 256 B | 36.5 / 28.2 / **40.6** | **29.4** / 22.9 / 15.2 |
| 384 B | **68.2** / 44.1 / 60.0 | **51.8** / 27.9 / 25.3 |
| 512 B | 61.1 / 49.6 / **67.2** | **49.8** / 38.0 / 26.0 |
| 768 B | **94.9** / 67.4 / 86.4 | **74.7** / 25.5 / 26.0 |
| 1 KiB | **96.1** / 68.6 / 90.6 | **72.2** / 52.4 / 35.0 |
| 1536 B | **131.2** / 81.6 / 82.0 | **92.5** / 40.6 / 37.7 |
| 2 KiB | **122.6** / 94.5 / 107.2 | **94.9** / 71.4 / 44.9 |
| 3 KiB | **137.3** / 113.4 / 129.9 | **96.3** / 66.3 / 55.9 |
| 4 KiB | **131.4** / 102.7 / 99.7 | **94.0** / 76.5 / 50.5 |
| 8 KiB | **141.3** / 125.6 / 99.4 | **105.6** / 84.3 / 53.3 |
| 16 KiB | **147.0** / 136.4 / 120.1 | **109.1** / 87.5 / 58.0 |
| 64 KiB | 79.4 / 76.9 / **79.5** | **90.6** / 82.0 / 61.1 |
| 256 KiB | **94.9** / 93.2 / 94.3 | **100.7** / 88.2 / 60.1 |
| 1 MiB | **51.9** / 42.6 / 47.4 | **50.9** / 43.5 / 46.3 |
| 4 MiB | **41.4** / 34.1 / 29.9 | 41.5 / 42.4 / **42.8** |

- **Short inputs (8–128 B, single core, v0.5.2)**: encode **1.89–2.61 ns** (`48 B` **1.89 ns**, `12 B`/`24 B` **2.02 ns**, `8 B` **2.03 ns**) and decode **2.41–3.70 ns** (`12 B` **2.41 ns**, `24 B` **2.53 ns**, `48 B` **2.64 ns**, `96 B` **2.65 ns**), first in all 9 encode and all 9 decode sizes (1.73–3.91× faster than `base64-turbo`, 1.98–4.76× faster than `simdutf`).
- **MIME-76 CRLF decode (`yolow64` native, v0.5.2, GB/s)**: 256 B **11.5**, 4 KiB **43.2**, 64 KiB **58.3**, 1 MiB **38.8**, 4 MiB **36.4** (first in all 5/5 sizes; 1.02–2.93× `simdutf`).
- **Cold-buffer NT64 streaming (measured on v0.5.0, same host)**: `encode_streaming` cold **10.85–21.64 GB/s** (2.08–2.30× cold cached; warm-stream **26.4–28.6 GB/s** at 64 KiB–16 MiB); `decode_streaming` cold **10.65–22.08 GB/s** (1.76–2.20× cold cached; warm-stream **34.6–38.6 GB/s** at 64 KiB–4 MiB).
- **4-core persistent parallel pool (`taskset -c 0-3`, 3-run medians, measured on v0.5.0, same host)**:
  - Encode: 1 MiB **252.52 GB/s** (5.10× over 1T `49.53 GB/s` via per-core 1 MiB L2 residency), 4 MiB **151.76 GB/s** (3.49×), 16 MiB **30.73 GB/s** (1.31×), 32 MiB **32.98 GB/s** (1.52×, 4T NT64).
  - Decode: 1 MiB **240.43 GB/s** (5.34× over 1T `45.06 GB/s`), 4 MiB **107.57 GB/s** (2.68×), 16 MiB **74.66 GB/s** (3.46×, 4T NT64), 32 MiB **52.75 GB/s** (2.44×, 4T NT64).
- Note: this cloud VM runs at a lower core frequency (~2.6 GHz) than the v0.4.0 host (all libraries scale proportionally; relative to `base64-turbo` on the same core, v0.5.2 leads **54 of 55** cells and ranks #1 overall across **50 of 55** cells, restoring 768 B decode `29.5 → 74.7 GB/s` [`2.93×` turbo], 1536 B decode `70.2 → 92.5 GB/s` [`2.28×` turbo], 64 KiB decode `71.9 → 90.6 GB/s` [`1.11×` turbo], 1 MiB encode/decode `51.9 / 50.9 GB/s` [`1.22× / 1.17×` turbo], and 4 MiB encode `41.4 GB/s` [`1.21×` turbo]; 4 MiB decode fluctuates within shared cloud L3 noise around `41.5–43 GB/s`).

## Intel Skylake-SP (AVX-512 BW, no VBMI, v0.4.0)

AVX-512 licence downclocking is real on this part: `perf stat` shows the
clock falling from 2.201 to 1.820 GHz (−17.3 %), yet cycles fall 35.3 % and
wall time 21.8 %. Below 512 B the AVX-512 path was slower (192 B encode
4.95 → 4.39 GB/s), which is why the `Avx512Bw` tier is only used from 512 B.

| Input | Encode AVX2 → BW | Decode AVX2 → BW |
|---:|---|---|
| 4 KiB | 7.35 → 12.78 (1.74×) | 6.44 → 11.40 (1.77×) |
| 16 KiB | — | 6.36 → 12.38 (1.95×) |
| 64 KiB | 7.46 → 12.99 (1.74×) | 6.06 → 11.74 (1.94×) |
| 256 KiB | — | 5.80 → 10.43 (1.80×) |
| 1 MiB | 6.15 → 7.82 (1.27×) | — |
| 4 MiB | 3.97 → 5.41 (1.36×) | 3.51 → 6.16 (1.75×) |

## AMD Zen 3 (AVX2 path, clean machine)

Three-process medians, GB/s unless noted; no AVX-512 here, so this validates
the AVX2 tier on a third microarchitecture (all tests pass). Raw: `results/zen3_*`.

- Short decode (ns/call, 8–128 B): 4.88–9.76, first in all 9 sizes
  (`12 B` 4.92, `24 B` 4.88, `96 B` 6.29).
- Short encode: first in 8 of 9 sizes; at 8 B `yolow64` is 6.83 ns against
  6.66 ns (`Turbo-Base64`), 6.78 ns (`base64-simd`) and 6.95 ns (`base64-turbo`).
- Encode, `yolow64` vs `Turbo-Base64` (default) vs `base64-turbo`:
  4 KiB 26.16 / 23.70 / 21.78; 64 KiB 27.66 / 27.43 / 27.27;
  1 MiB 23.76 / 23.95 / 21.00; 4 MiB 21.18 / 17.51 / 17.35. At 256 KiB
  `base64-turbo` is ahead (25.18 vs 24.97) and at 8 KiB `encodify` is ahead
  (28.02 vs 27.28).
- Decode, `yolow64` vs `Turbo-Base64` (`FULLCHECK=1`) vs `base64-turbo`:
  4 KiB 20.98 / 19.34 / 16.36; 64 KiB 23.04 / 20.36 / 20.80;
  1 MiB 20.36 / 17.67 / 17.57; 4 MiB 17.27 / 17.04 / 14.18. At 16 KiB
  `Turbo-Base64` is ahead (18.99 vs 18.06).
- CRLF-tolerant decode: 256 B 6.22, 4 KiB 12.61, 64 KiB 15.39, 1 MiB 15.36,
  4 MiB 10.33 (`encodify` 2.86–11.02, `simdutf` 3.87–8.36).
- Cold buffers: `encode_streaming` 1.33–1.52× and `decode_streaming`
  1.20–1.55× the cold cached path from 4 KiB to 4 MiB; both are ≈1.0× at 16 MiB.
- Parallel: the VM exposes two virtual NUMA nodes and a 96 MiB L3. 2–4 worker
  runs of 1–3 MiB inputs were slower than one thread, and the automatic policy
  (which stays single-threaded there) was between 0.88× and 1.08× of one thread
  across 2–32 MiB. At 7–8 MiB, 2–4 workers reached 17.5–19.2 GB/s against
  12.0–12.4 GB/s for one thread, which the automatic policy did not use.
