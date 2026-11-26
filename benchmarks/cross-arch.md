# Cross-architecture measurements (v0.4.0)

v0.4.0 adds AVX-512 kernels. They were measured on three further machines in
addition to the Intel i7-10700 used by the main [comparison](README.md). All
runs use the same deterministic inputs and the `yolow64-compare` harness
(`taskset` to one core, fat LTO, Rust 1.99.0). Higher GB/s is better, lower ns
is better.

| Machine | CPU class | `yolow64` tier |
|---|---|---|
| AMD EPYC (Zen 5, cloud VM) | AVX-512 incl. VBMI, VBMI2 | `Avx512Vbmi2` |
| Intel Xeon Platinum 8173M (Skylake-SP, cloud VM) | AVX-512 BW/VL, no VBMI | `Avx512Bw` (from 512 B) |
| AMD Ryzen 7 5700X (Zen 3, KVM, 6 vCPU) | AVX2 + BMI2, no AVX-512 | `Avx2` |

The Zen 3 raw files are in `results/zen3_*.csv` (three default
processes, one `FULLCHECK=1` process, cold, API and parallel runs; the
machine's other services were stopped for the run). The Zen 5 and Skylake-SP
figures below are single-session medians from the development runs; their raw
per-round files were not kept in this repository. All three machines are
virtualised cloud hosts, so run-to-run noise at 4 MiB and above (L3 sharing) is
considerable; Zen 5 4 MiB decode ranged 32.4–42.3 GB/s across runs.

## AMD EPYC Zen 5 (AVX-512 VBMI / VBMI2)

Strict encode / decode, GB/s: `yolow64` / `base64-turbo` / `simdutf`.

| Input | Encode | Decode |
|---:|---|---|
| 384 B | **66.0** / 48.6 / 57.9 | **54.0** / 30.2 / 27.4 |
| 768 B | **99.0** / 66.3 / 96.0 | **80.2** / 27.1 / 28.3 |
| 1536 B | **129.1** / 64.8 / 71.5 | **97.6** / 43.4 / 41.5 |
| 4 KiB | **146.6** / 110.3 / 105.3 | **91.5** / 82.4 / 54.6 |
| 8 KiB | **164.6** / 145.1 / 110.5 | **98.3** / 91.6 / 58.3 |
| 16 KiB | **163.0** / 146.6 / 130.8 | **101.4** / 91.4 / 62.2 |
| 64 KiB | 81.0 / **84.8** / 85.0 | 82.5 / **89.4** / 65.5 |
| 256 KiB | 103.9 / **106.4** / 103.2 | **102.8** / 96.2 / 66.2 |
| 1 MiB | **54.9** / 47.3 / 52.4 | **54.9** / 47.5 / 49.3 |
| 4 MiB | **40.9** / 34.1 / 27.3 | 39.5 / 40.3 / **43.7** |

- Short inputs (8–128 B): encode 3.26–3.59 ns and decode 2.71–3.82 ns, first in
  all 9 encode and all 9 decode sizes; decode is 3.2–4.0× `simdutf`.
- 64 KiB sits at the 48 KiB L1d spill point and trails `base64-turbo` slightly
  for both directions; 4 MiB decode is within the noise band quoted above.
- MIME-76 CRLF decode (`yolow64` native, GB/s): 4 KiB 50.7, 64 KiB 67.6,
  1 MiB 45.6, 4 MiB 41.4 (2.85–4.56× `simdutf`).
- `encode_streaming` 13.98–26.30 GB/s and `decode_streaming` 14.51–24.98 GB/s on
  cold buffers (1.89–2.68× and 1.82–2.10× the cached path).
- Whitespace filter (`vpcompressb`, 4 KiB / 64 KiB, GB/s): 0 % whitespace
  121.65 / 100.19, 1.5 % 120.71 / 103.23, 10 % 119.82 / 110.68; 1.37–6.70× the
  AVX2 filter depending on density.
- Same-core AVX2 → AVX-512 (768 B–256 KiB): VBMI encode 2.79–4.95×, decode
  3.07–3.80×; BW tier encode 1.35–1.73×, decode 1.59–2.09×.

## Intel Skylake-SP (AVX-512 BW, no VBMI)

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
