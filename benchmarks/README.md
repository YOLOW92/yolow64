# Comparison method

Eight implementations are measured in one process on the same inputs. A broader 22-implementation encode-only comparison is in [`../research/encode-comparison.md`](../research/encode-comparison.md); counter-level analysis (instructions, cache misses and crossover points) is in [`../research/encode-counters.md`](../research/encode-counters.md). The decode round status, cold-buffer data and rejected kernels are in [`../research/decode.md`](../research/decode.md). The i7-10700 8-library suite was last re-run on 2026-11-27 against `yolow64` v0.4.0. AVX-512 (Zen 5, Skylake-SP) and AMD Zen 3 results for v0.4.0 are in [`cross-arch.md`](cross-arch.md).

## Implementations

| Name | Crate / source | Configuration |
|---|---|---|
| yolow64 | this repository (v0.4.0) | `STANDARD`, slice APIs |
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
| 8 | **6.56** | 9.64 | 10.97 | 7.25 | 7.85 | 16.76 | 11.65 | 7.02 |
| 12 | **6.05** | 11.64 | 13.15 | 9.20 | 7.71 | 10.32 | 13.58 | 7.74 |
| 16 | **6.72** | 14.70 | 16.00 | 7.41 | 9.91 | 12.89 | 16.02 | 8.78 |
| 24 | **6.41** | 19.05 | 20.56 | 10.64 | 10.54 | 9.84 | 20.17 | 10.56 |
| 32 | **7.90** | 19.12 | 20.59 | 13.77 | 13.04 | 12.96 | 13.86 | 9.41 |
| 48 | **7.44** | 28.66 | 29.98 | 13.24 | 18.92 | 10.74 | 22.21 | 12.92 |
| 64 | **8.66** | 33.63 | 35.44 | 15.12 | 19.30 | 13.46 | 19.37 | 12.27 |
| 96 | **9.45** | 47.63 | 48.88 | 17.06 | 21.51 | 13.25 | 24.35 | 14.95 |
| 128 | **11.60** | 56.82 | 22.56 | 22.06 | 21.54 | 17.34 | 18.83 | 13.96 |

Decode:

| Input | yolow64 | base64-scalar | base64-simd-engine | base64-simd | base64-turbo | encodify | simdutf | Turbo-Base64 (default) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | **4.62** | 19.27 | 20.16 | 7.95 | 8.34 | 19.30 | 26.83 | 7.91 |
| 12 | **3.94** | 20.96 | 22.06 | 9.51 | 10.73 | 13.33 | 26.77 | 8.89 |
| 16 | **4.62** | 24.23 | 24.47 | 12.04 | 12.04 | 15.98 | 30.67 | 8.58 |
| 24 | **4.38** | 27.77 | 28.59 | 14.89 | 14.46 | 12.68 | 31.97 | 10.60 |
| 32 | **5.69** | 32.17 | 35.82 | 10.48 | 13.56 | 15.78 | 37.90 | 10.79 |
| 48 | **5.48** | 39.39 | 44.42 | 18.98 | 19.34 | 14.28 | 20.98 | 12.70 |
| 64 | **7.00** | 46.95 | 31.06 | 18.42 | 18.17 | 16.78 | 35.34 | 12.80 |
| 96 | **7.42** | 62.16 | 35.85 | 25.17 | 22.03 | 17.75 | 23.95 | 16.83 |
| 128 | **10.04** | 76.57 | 29.36 | 22.39 | 18.84 | 20.07 | 46.06 | 19.00 |

`yolow64` v0.4.0 is **first in all 9 short encode sizes and all 9 short decode sizes (8–128 B)**.

### Medium input throughput, GB/s (higher is better)

Encode:

| Input | yolow64 | base64-scalar | base64-simd-engine | base64-simd | base64-turbo | encodify | simdutf | Turbo-Base64 (default) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | **13.6** | 2.3 | 6.5 | 8.0 | 8.8 | 11.4 | 8.6 | 11.6 |
| 512 | **17.0** | 2.4 | 8.5 | 9.1 | 12.2 | 14.6 | 13.2 | 15.6 |
| 1024 | **20.3** | 2.5 | 9.0 | 10.1 | 15.8 | 18.0 | 15.0 | 19.0 |
| 4096 | **23.4** | 2.5 | 9.9 | 10.7 | 20.3 | 21.2 | 18.7 | 23.2 |

Decode:

| Input | yolow64 | base64-scalar | base64-simd-engine | base64-simd | base64-turbo | encodify | simdutf | Turbo-Base64 (default) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 11.9 | 1.9 | 5.7 | 6.1 | 9.0 | 10.0 | 5.5 | **12.4** |
| 512 | **15.5** | 2.0 | 8.6 | 7.4 | 13.1 | 13.2 | 7.7 | 14.6 |
| 1024 | 18.3 | 2.0 | 9.7 | 7.5 | 15.1 | 16.1 | 11.5 | **21.8** |
| 4096 | 19.3 | 2.1 | 11.2 | 7.6 | 17.0 | 17.6 | 14.3 | **26.1** |

### Large input throughput, GB/s (higher is better)

Encode:

| Input | yolow64 | base64-scalar | base64-simd-engine | base64-simd | base64-turbo | encodify | simdutf | Turbo-Base64 (default) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 23.0 | 2.5 | 10.1 | 10.8 | 21.0 | 21.4 | 19.4 | **23.8** |
| 65536 | 23.3 | 2.5 | 10.0 | 10.7 | 21.1 | 21.3 | 19.2 | **23.5** |
| 1048576 | **22.6** | 2.5 | 9.2 | 10.1 | 18.3 | 18.9 | 16.8 | 20.1 |
| 4194304 | **14.6** | 2.3 | 7.3 | 7.7 | 10.5 | 13.0 | 11.3 | 14.0 |

Decode:

| Input | yolow64 | base64-scalar | base64-simd-engine | base64-simd | base64-turbo | encodify | simdutf | Turbo-Base64 (full) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8192 | **21.7** | 2.1 | 12.4 | 8.1 | 18.9 | 19.7 | 16.1 | 19.4 |
| 65536 | **21.5** | 2.1 | 12.2 | 7.9 | 17.8 | 18.0 | 14.3 | 19.5 |
| 1048576 | **21.5** | 2.1 | 10.7 | 7.7 | 15.9 | 16.2 | 12.8 | 16.2 |
| 4194304 | **17.5** | 1.9 | 8.1 | 6.0 | 10.4 | 9.4 | 9.3 | 12.4 |

### CRLF-tolerant decode, GB/s (higher is better)

The libraries do not accept the same inputs. `native` means the library's own whitespace/MIME decoder; `filter+strict` means the benchmark filters CRLF into a reused buffer and then calls the strict decoder, including the filter time.

| Input | yolow64 (native) | base64-scalar (filter+strict) | base64-simd-engine (filter+strict) | base64-simd (native) | base64-turbo (filter+strict) | encodify (native) | simdutf (native) | Turbo-Base64 (filter+strict) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | **12.8** | 0.6 | 0.9 | 1.0 | 0.9 | 9.9 | 7.9 | 0.9 |
| 65536 | **15.7** | 0.7 | 0.9 | 1.0 | 0.9 | 10.4 | 8.1 | 0.9 |
| 1048576 | **15.6** | 0.6 | 0.9 | 1.0 | 0.9 | 9.7 | 7.4 | 0.9 |
| 4194304 | **11.1** | 0.6 | 0.8 | 0.9 | 0.8 | 6.8 | 5.8 | 0.8 |

## Owned and streaming APIs

`benchmarks/compare/src/bin/api.rs` measures API overhead at 64 KiB, 1 MiB and 4 MiB. It includes `encode_slice`, `encode_to_string`, `append_encode`, `decode_slice`, `decode_to_vec`, `append_decode`, one-shot streaming, and 4 KiB streaming. Results are written to [`results/api.csv`](results/api.csv). The current implementation writes into spare `Vec` capacity instead of zero-filling it first, so owned and append APIs track the slice APIs closely at 64 KiB and 1 MiB.

## Cold-buffer one-shot benchmark (v0.5.0)

`benchmarks/compare/src/bin/encode_cold.rs` and `decode_cold.rs` rotate through a 64 MiB arena instead of reusing one input/output pair. On Intel i7-10700 (3-process medians in [`results/encode_cold_combined.csv`](results/encode_cold_combined.csv) and [`results/decode_cold_combined.csv`](results/decode_cold_combined.csv)):

- **Encode streaming (`vmovntdq %ymm`, `gcd(4, 32) = 4`)**: cold `encode` is 5.59–7.29 GB/s at 4 KiB–4 MiB; `encode_streaming` reaches **8.23–12.41 GB/s** (**1.47–1.84×**) and warm-stream reaches **21.3–22.9 GB/s** (16 KiB–1 MiB).
- **Decode streaming (`vpermd+vpblendd` 3×32 B NT32, Bézout `gcd(3, 32) = 1`)**: warm-stream rose +46–62% over v0.4.0 to **17.60–19.31 GB/s** (4 KiB–4 MiB), and cold-stream reaches **10.72–11.37 GB/s** at 64 KiB–16 MiB (**1.31–1.58×** cold cached).

`benchmarks/compare/src/bin/encode_memory.rs` measures peak RSS for `encode_to_string` versus `encode_to_writer`. At 256 MiB input the writer path peaks at about 258 MiB RSS versus 599 MiB for the owned string; [`results/encode_memory.csv`](results/encode_memory.csv) has the exact values.

## Adaptive parallel API (v0.5.0)

The crate has an optional `parallel` feature:

```toml
[dependencies]
yolow64 = { version = "0.5", features = ["parallel"] }
```

`encode_parallel` / `decode_parallel` use a zero-dependency `const`-initialized persistent spin-then-park worker pool (eliminating per-call OS thread creation), executing chunk 0 on the calling thread with 64-byte cache-line chunk alignment. Within the detected LLC working-set window they scale up to 8 workers; above the LLC limit they switch to multi-core non-temporal streaming (up to 4 workers). On i7-10700 (`taskset -c 0-7`, 3-run medians): encode reaches **108.31 GB/s** (1 MiB, 6.20×) and **70.79 GB/s** (4 MiB, 4.28×); decode reaches **79.68 GB/s** (512 KiB, 5.35×), **71.54 GB/s** (1 MiB, 4.65×), and **67.65 GB/s** (4 MiB, 4.46×). On AMD EPYC Zen 5 (`taskset -c 0-3`): encode reaches **252.52 GB/s** (1 MiB, 5.10×) and decode reaches **240.43 GB/s** (1 MiB, 5.34×) and **74.66 GB/s** (16 MiB 4T NT64, 3.46×). `encode_parallel_with_threads` / `decode_parallel_with_threads` let the caller force a worker cap for experiments.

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
