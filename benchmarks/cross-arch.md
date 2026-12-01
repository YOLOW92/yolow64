# Cross-architecture measurements (v0.5.1 / v0.4.0)

v0.5.x refines the AVX-512 VBMI/BW kernels with a 3-constant 4-load `vpermb` medium encode fast path (`< 576 B`), 4×2 modulo-scheduled L1/L2 software pipelining, overlapping L1/L2 + 3×64 B contiguous L3 decode stores (`DEC_VBMI_4_CONTIG`), two-tier L2/L3 `prefetchw` gating (prefetch-free beyond 1.5 MiB encode / 2 MiB decode), Bézout arbitrary-alignment NT64 decode peeling (`gcd(3, 64) = 1`), and a persistent spin-then-park multi-core pool with LLC-aware NT64 streaming.

| Machine | CPU class | `yolow64` tier | Measured on |
|---|---|---|---|
| AMD EPYC (Zen 5, InstaBox 4C VM) | AVX-512 incl. VBMI, VBMI2 | `Avx512Vbmi2` | **v0.5.1** (3-process medians) |
| Intel Xeon Platinum 8173M (Skylake-SP, cloud VM) | AVX-512 BW/VL, no VBMI | `Avx512Bw` (from 512 B) | v0.4.0 (single-session) |
| AMD Ryzen 7 5700X (Zen 3, KVM, 6 vCPU) | AVX2 + BMI2, no AVX-512 | `Avx2` | v0.4.0 (3-process medians) |

## AMD EPYC Zen 5 (AVX-512 VBMI / VBMI2, v0.5.1)

Three-process medians on an InstaBox 4-core AMD EPYC Zen 5 VM (`taskset -c 0` for single-core, `taskset -c 0-3` for parallel, Rust 1.99.0, fat LTO). Strict encode / decode in GB/s: `yolow64` / `base64-turbo` / `simdutf`.

| Input | Encode | Decode |
|---:|---|---|
| 192 B | **37.2** / 26.0 / 35.2 | **31.4** / 15.3 / 15.0 |
| 256 B | 38.0 / 27.1 / **39.7** | **31.5** / 21.8 / 14.6 |
| 384 B | **59.2** / 41.2 / 51.5 | **50.8** / 26.0 / 24.0 |
| 512 B | **66.9** / 40.9 / 61.8 | **51.2** / 34.9 / 24.7 |
| 768 B | **91.8** / 62.2 / 81.9 | **29.5** / 24.4 / 24.7 |
| 1 KiB | **95.0** / 59.7 / 81.4 | **72.8** / 49.0 / 33.0 |
| 1536 B | **123.2** / 80.3 / 81.3 | **70.2** / 37.7 / 36.4 |
| 2 KiB | **120.7** / 85.9 / 95.2 | **94.3** / 66.0 / 43.1 |
| 3 KiB | **128.2** / 101.8 / 110.2 | **93.6** / 63.8 / 54.3 |
| 4 KiB | **132.5** / 95.8 / 99.4 | **92.3** / 71.9 / 48.0 |
| 8 KiB | **139.7** / 120.5 / 97.2 | **102.4** / 80.5 / 50.9 |
| 16 KiB | **142.2** / 130.5 / 112.7 | **104.2** / 83.5 / 55.4 |
| 64 KiB | 72.3 / 72.7 / **76.0** | 71.9 / **79.4** / 57.2 |
| 256 KiB | **88.5** / 86.9 / **88.5** | **92.3** / 80.6 / 56.1 |
| 1 MiB | **46.1** / 41.5 / 44.4 | **46.5** / 41.9 / 42.6 |
| 4 MiB | **35.1** / 31.7 / 24.6 | **42.5** / 36.3 / 40.0 |

- **Short inputs (8–128 B, single core, v0.5.1)**: encode **1.95–2.69 ns** (`48 B` **1.95 ns**, `24 B` **2.02 ns**, `8 B` **2.26 ns**) and decode **2.93–3.76 ns** (`8 B`/`48 B` **2.93 ns**, `24 B` **2.95 ns**, `12 B` **2.97 ns**), first in all 9 encode and all 9 decode sizes (2.0–3.5× faster than `base64-turbo`, 1.9–4.4× faster than `simdutf`).
- **MIME-76 CRLF decode (`yolow64` native, v0.5.1, GB/s)**: 256 B **10.4**, 4 KiB **43.8**, 64 KiB **57.3**, 1 MiB **40.7**, 4 MiB **35.5** (2.1–3.0× `simdutf`).
- **Cold-buffer NT64 streaming (measured on v0.5.0, same host)**: `encode_streaming` cold **10.85–21.64 GB/s** (2.08–2.30× cold cached; warm-stream **26.4–28.6 GB/s** at 64 KiB–16 MiB); `decode_streaming` cold **10.65–22.08 GB/s** (1.76–2.20× cold cached; warm-stream **34.6–38.6 GB/s** at 64 KiB–4 MiB).
- **4-core persistent parallel pool (`taskset -c 0-3`, 3-run medians, measured on v0.5.0, same host)**:
  - Encode: 1 MiB **252.52 GB/s** (5.10× over 1T `49.53 GB/s` via per-core 1 MiB L2 residency), 4 MiB **151.76 GB/s** (3.49×), 16 MiB **30.73 GB/s** (1.31×), 32 MiB **32.98 GB/s** (1.52×, 4T NT64).
  - Decode: 1 MiB **240.43 GB/s** (5.34× over 1T `45.06 GB/s`), 4 MiB **107.57 GB/s** (2.68×), 16 MiB **74.66 GB/s** (3.46×, 4T NT64), 32 MiB **52.75 GB/s** (2.44×, 4T NT64).
- Note: this cloud VM runs at a lower core frequency (~2.6 GHz) than the v0.4.0 host (all libraries scale proportionally; relative to `base64-turbo` on the same core, v0.5.1 leads 52 of 55 benchmark cells across short, medium, large, and CRLF workloads, including 4 MiB decode at **42.5 GB/s** vs `simdutf` `40.0` and `base64-turbo` `36.3`).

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
