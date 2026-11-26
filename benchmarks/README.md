# Comparison method

Eight implementations are measured in one process on the same inputs. A broader 22-implementation encode-only comparison is in [`../research/encode-comparison.md`](../research/encode-comparison.md); counter-level analysis (instructions, cache misses and crossover points) is in [`../research/encode-counters.md`](../research/encode-counters.md). The decode round status, cold-buffer data and rejected kernels are in [`../research/decode.md`](../research/decode.md). The i7-10700 8-library suite was last re-run on 2026-11-26 against `yolow64` v0.3.1. AVX-512 (Zen 5, Skylake-SP) and AMD Zen 3 results for v0.4.0 are in [`cross-arch.md`](cross-arch.md).

## Implementations

| Name | Crate / source | Configuration |
|---|---|---|
| yolow64 | this repository (v0.3.1) | `STANDARD`, slice APIs |
| base64-scalar | [`base64`](https://crates.io/crates/base64) 0.23.1 | `GeneralPurpose` (default features disabled for this engine) |
| base64-simd-engine | `base64` 0.23.1 | `Simd` engine, runtime AVX2 |
| base64-simd | [`base64-simd`](https://crates.io/crates/base64-simd) 0.8.0 | `STANDARD` |
| base64-turbo | [`base64-turbo`](https://crates.io/crates/base64-turbo) 0.6.0 | `STANDARD` |
| encodify | [`encodify`](https://crates.io/crates/encodify) 1.0.2 | `base64::STANDARD`; `base64::MIME` for CRLF |
| simdutf | [`simdutf`](https://crates.io/crates/simdutf) 0.7.0 (C++ binding) | `Base64Options::Default`, `LastChunkHandlingOptions::Loose` |
| Turbo-Base64 | [`powturbo/Turbo-Base64`](https://github.com/powturbo/Turbo-Base64) | `tb64enc` / `tb64dec`, runtime AVX2 (GPL-3.0) |

Turbo-Base64 is GPL-3.0 and is **not** linked into the yolow64 library. It is built only into this local comparison binary. The other crates are used only as benchmark dependencies.

## Environment

- Intel Core i7-10700 (Comet Lake), Linux x86-64, AVX2/BMI2, no AVX-512.
- Rust 1.99.0, release profile, fat LTO, one codegen unit.
- Pinned to CPU 4 with `taskset` (and CPUs 0–3 for 4-worker parallel runs); the machine is shared and `schedutil` is active, so run-to-run noise is not negligible.
- 64-byte aligned, preallocated, reused input and output buffers.
- Turbo-Base64 is compiled by its own makefile via `TURBO_BASE64_DIR` (default `/tmp/Turbo-Base64`).

## Workload and statistics

Three complete independent processes were run for the eight-library table. Each process measures seven rounds per cell, rotating the implementation order every round; the reported cell is the median of the three process medians (`results/8way_combined.csv`). The `yolow64` decode rows in `results/8way_decode_all.csv` and `results/8way_short_all.csv` are six-process medians from `decode_quick` (`results/8way_decode.csv` and `results/8way_short_decode.csv`).

Inputs are deterministic: byte `i` is `(i * 73 + 19) as u8`. Short and medium decode inputs are the valid padded encodings of those bytes. CRLF inputs wrap the standard encoding at 76 columns and append CRLF after every chunk, including the final one.

The machine is shared, so especially at 4 MiB the numbers are noisy. Turbo-Base64's large decode column is shown with `FULLCHECK=1` (`results/turbo_check_verify.csv`) for like-for-like validation; the short and medium columns are the default partial-check run. Its default build checks only the first of four blocks in each 256-byte DS128 hot-loop group (25%), while `FULLCHECK=1` checks every block; the build flags, dispatch target and disassembly counts are verified in [`../research/turbo-check.md`](../research/turbo-check.md). The experiment log with rejected kernels and paired comparisons is in [`../research/experiments.md`](../research/experiments.md).

Charts: [decode across all eight libraries](../docs/figures/decode-all.svg), [short decode](../docs/figures/short-all.svg), [recorded 22-way encode](../docs/figures/encode-all.svg). The all-library medians behind the decode figures are in [`results/8way_decode_all.csv`](results/8way_decode_all.csv) and [`results/8way_short_all.csv`](results/8way_short_all.csv).

## Results

### Short input latency, ns/call (lower is better)

Encode:

| Input | yolow64 | base64-scalar | base64-simd-engine | base64-simd | base64-turbo | encodify | simdutf | Turbo-Base64 (default) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | **6.56** | 9.63 | 10.96 | 7.23 | 7.85 | 16.77 | 11.63 | 7.02 |
| 12 | **5.60** | 11.60 | 13.13 | 9.21 | 7.71 | 10.30 | 13.61 | 7.72 |
| 16 | **6.23** | 14.67 | 15.99 | 7.60 | 9.91 | 12.89 | 16.02 | 8.78 |
| 24 | **5.84** | 19.05 | 20.59 | 10.68 | 10.55 | 9.79 | 20.16 | 10.54 |
| 32 | **7.25** | 19.07 | 20.59 | 13.74 | 13.04 | 13.02 | 13.81 | 9.42 |
| 48 | **6.96** | 28.53 | 29.99 | 13.26 | 18.98 | 10.74 | 22.29 | 12.91 |
| 64 | **7.84** | 33.74 | 35.28 | 15.17 | 19.21 | 13.52 | 19.43 | 12.30 |
| 96 | **8.61** | 47.61 | 48.80 | 16.95 | 21.96 | 13.16 | 24.39 | 14.96 |
| 128 | **11.34** | 56.93 | 22.86 | 22.13 | 21.21 | 17.36 | 18.85 | 13.93 |

Decode:

| Input | yolow64 | base64-scalar | base64-simd-engine | base64-simd | base64-turbo | encodify | simdutf | Turbo-Base64 (default) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | **4.82** | 18.96 | 19.71 | 7.99 | 8.37 | 19.21 | 26.77 | 7.91 |
| 12 | **5.25** | 20.98 | 21.61 | 9.48 | 10.73 | 13.40 | 26.37 | 8.81 |
| 16 | **5.04** | 23.65 | 24.42 | 12.05 | 11.97 | 15.96 | 30.09 | 8.60 |
| 24 | **5.50** | 27.46 | 28.22 | 14.89 | 14.47 | 12.73 | 31.33 | 10.66 |
| 32 | **5.91** | 30.58 | 31.33 | 10.49 | 13.66 | 15.74 | 36.65 | 10.79 |
| 48 | **6.91** | 39.61 | 39.99 | 19.11 | 19.31 | 14.06 | 20.92 | 12.72 |
| 64 | **7.46** | 46.97 | 29.40 | 18.59 | 18.22 | 16.84 | 35.27 | 12.83 |
| 96 | **8.66** | 61.90 | 35.78 | 25.12 | 21.99 | 17.76 | 23.85 | 16.85 |
| 128 | **10.34** | 76.20 | 29.38 | 22.31 | 19.28 | 20.12 | 44.68 | 20.03 |

`yolow64` v0.3.1 is **first in all 9 short encode sizes and all 9 short decode sizes (8–128 B)**.

### Medium input throughput, GB/s (higher is better)

Encode:

| Input | yolow64 | base64-scalar | base64-simd-engine | base64-simd | base64-turbo | encodify | simdutf | Turbo-Base64 (default) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | **12.4** | 2.3 | 6.5 | 8.0 | 8.8 | 11.4 | 8.5 | 11.6 |
| 512 | **16.3** | 2.5 | 8.6 | 9.1 | 12.3 | 14.7 | 13.2 | 15.7 |
| 1024 | **19.6** | 2.5 | 9.1 | 10.1 | 15.8 | 18.1 | 15.0 | 18.7 |
| 4096 | 23.1 | 2.5 | 9.9 | 10.8 | 20.3 | 21.3 | 18.7 | **23.2** |

Decode:

| Input | yolow64 | base64-scalar | base64-simd-engine | base64-simd | base64-turbo | encodify | simdutf | Turbo-Base64 (default) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 11.9 | 1.9 | 5.6 | 6.0 | 9.0 | 9.8 | 5.5 | **12.3** |
| 512 | **16.4** | 2.0 | 8.6 | 7.4 | 13.4 | 13.2 | 7.7 | 15.1 |
| 1024 | 18.3 | 2.0 | 9.7 | 7.5 | 15.1 | 15.9 | 11.5 | **22.3** |
| 4096 | 19.5 | 2.1 | 11.3 | 7.6 | 17.0 | 17.6 | 14.2 | **25.7** |

### Large input throughput, GB/s (higher is better)

Encode:

| Input | yolow64 | base64-scalar | base64-simd-engine | base64-simd | base64-turbo | encodify | simdutf | Turbo-Base64 (default) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 23.1 | 2.5 | 10.0 | 10.9 | 20.9 | 21.4 | 19.3 | **23.6** |
| 65536 | 23.4 | 2.5 | 10.0 | 10.7 | 21.0 | 21.3 | 18.6 | **23.6** |
| 1048576 | **22.5** | 2.5 | 9.2 | 10.2 | 18.1 | 18.6 | 16.5 | 20.1 |
| 4194304 | **15.5** | 2.4 | 7.3 | 7.8 | 11.7 | 11.6 | 11.9 | 12.8 |

Decode:

| Input | yolow64 | base64-scalar | base64-simd-engine | base64-simd | base64-turbo | encodify | simdutf | Turbo-Base64 (full) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8192 | **21.7** | 2.1 | 12.3 | 8.0 | 18.9 | 19.6 | 16.0 | 20.1 |
| 65536 | **21.5** | 2.1 | 12.2 | 7.9 | 17.7 | 18.4 | 14.5 | 19.4 |
| 1048576 | **21.5** | 2.1 | 11.1 | 7.6 | 15.6 | 15.7 | 13.0 | 16.7 |
| 4194304 | **18.6** | 2.0 | 8.1 | 6.2 | 10.4 | 9.8 | 9.1 | 13.9 |

### CRLF-tolerant decode, GB/s (higher is better)

The libraries do not accept the same inputs. `native` means the library's own whitespace/MIME decoder; `filter+strict` means the benchmark filters CRLF into a reused buffer and then calls the strict decoder, including the filter time.

| Input | yolow64 (native) | base64-scalar (filter+strict) | base64-simd-engine (filter+strict) | base64-simd (native) | base64-turbo (filter+strict) | encodify (native) | simdutf (native) | Turbo-Base64 (filter+strict) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | **12.8** | 0.7 | 0.9 | 1.0 | 0.9 | 9.9 | 7.8 | 0.9 |
| 65536 | **15.8** | 0.7 | 0.9 | 1.0 | 0.9 | 10.4 | 8.0 | 0.9 |
| 1048576 | **15.5** | 0.7 | 0.9 | 1.0 | 0.9 | 9.8 | 7.8 | 0.9 |
| 4194304 | **11.6** | 0.6 | 0.8 | 1.0 | 0.8 | 7.1 | 6.3 | 0.8 |

## Owned and streaming APIs

`benchmarks/compare/src/bin/api.rs` measures API overhead at 64 KiB, 1 MiB and 4 MiB. It includes `encode_slice`, `encode_to_string`, `append_encode`, `decode_slice`, `decode_to_vec`, `append_decode`, one-shot streaming, and 4 KiB streaming. Results are written to [`results/api.csv`](results/api.csv). The current implementation writes into spare `Vec` capacity instead of zero-filling it first, so owned and append APIs track the slice APIs closely at 64 KiB and 1 MiB.

## Cold-buffer one-shot benchmark

`benchmarks/compare/src/bin/encode_cold.rs` rotates through a 64 MiB arena instead of reusing one input/output pair. It measures warm `encode`, cold `encode`, and cold `encode_streaming` at 4 KiB–16 MiB. Cold `encode` falls to 5.4–6.8 GB/s from 4 KiB to 4 MiB; `encode_streaming` uses non-temporal stores from 4 KiB and recovers 7.8–10.8 GB/s (**1.45–1.62×**). Three-process medians are in [`results/encode_cold_combined.csv`](results/encode_cold_combined.csv); `encode_cold_summary.csv` and `encode_cold_raw.csv` are from the last process. Cold decode medians are in [`results/decode_cold_combined.csv`](results/decode_cold_combined.csv).

`benchmarks/compare/src/bin/encode_memory.rs` measures peak RSS for `encode_to_string` versus `encode_to_writer`. At 256 MiB input the writer path peaks at about 258 MiB RSS versus 599 MiB for the owned string; [`results/encode_memory.csv`](results/encode_memory.csv) has the exact values.

## Adaptive parallel API

The crate has an optional `parallel` feature:

```toml
[dependencies]
yolow64 = { version = "0.3", features = ["parallel"] }
```

`encode_parallel` / `decode_parallel` choose the worker count from the input size and the detected last-level cache, running chunk 0 on the calling thread and aligning chunks to 64-byte cache lines. Within the LLC working-set window they scale up to four workers (reaching **38.6–40.7 GB/s** encode and **37.2–39.6 GB/s** decode at 4 MiB on this i7-10700); above the LLC bandwidth limit they stay single-threaded on the streaming-store path. `encode_parallel_with_threads` / `decode_parallel_with_threads` let the caller force a worker cap for experiments.

`benchmarks/compare/src/bin/parallel_encode.rs` measures 2–32 MiB with 1/2/4 workers and the automatic policy (three-process medians in [`results/parallel_encode_combined.csv`](results/parallel_encode_combined.csv)). `parallel_one.rs` measures one size/thread count per process. These thresholds should be re-measured on other hardware; the policy reads the LLC from CPUID on x86_64 and from sysfs on other Linux architectures.

## Reproduce

```sh
# Optional; the build script defaults to /tmp/Turbo-Base64.
git clone --depth 1 https://github.com/powturbo/Turbo-Base64.git /tmp/Turbo-Base64
export TURBO_BASE64_DIR=/tmp/Turbo-Base64

cargo build --release --manifest-path benchmarks/compare/Cargo.toml
for i in 1 2 3; do
  taskset -c 4 benchmarks/compare/target/release/yolow64-compare
  cp benchmarks/results/8way_summary.csv "/tmp/8way_$i.csv"
done

taskset -c 4 benchmarks/compare/target/release/api
# Cold-buffer one-shot encode/decode:
taskset -c 4 benchmarks/compare/target/release/encode_cold
taskset -c 4 benchmarks/compare/target/release/decode_cold
# Peak RSS, owned versus writer:
/usr/bin/time -f 'max_rss_kb=%M' benchmarks/compare/target/release/encode_memory string 256
/usr/bin/time -f 'max_rss_kb=%M' benchmarks/compare/target/release/encode_memory writer 256
# Parallel scaling across sizes and worker counts:
taskset -c 0-3 benchmarks/compare/target/release/parallel_encode
# One process per configuration:
taskset -c 0-3 benchmarks/compare/target/release/parallel_one 4194304 0 decode 15
```

`taskset` is Linux-specific; choose an available CPU and avoid concurrent benchmarks. The exact Turbo-Base64 build is GPL-3.0; keep it outside the yolow64 repository and outside released binaries.
