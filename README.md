<div align="center">

# yolow64

**High-throughput, full-validation Base64 codec for Rust — zero runtime dependencies.**

[![Crates.io](https://img.shields.io/crates/v/yolow64.svg)](https://crates.io/crates/yolow64)
[![Docs.rs](https://docs.rs/yolow64/badge.svg)](https://docs.rs/yolow64)
[![Rust 1.89+](https://img.shields.io/badge/rust-1.89%2B-orange.svg)](https://www.rust-lang.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[**English**](README.md) · [**简体中文**](docs/README.zh-CN.md) · [**Benchmarks**](benchmarks/README.md) · [**R&D Notes**](research/README.md) · [**Changelog**](CHANGELOG.md)

</div>

![yolow64 Performance Overview (Intel i7-10700, AVX2, measured on v0.4.0)](docs/figures/hero-benchmark.svg)

---

## Highlights

- **Modulo-Scheduled AVX-512 & AVX2 Kernels (upgraded in 0.5)**: Runtime-dispatched 5-tier x86-64 assembly (`Avx512Vbmi2 > Avx512Vbmi > Avx512Bw > Avx2 > Scalar`) using ping-pong modulo-scheduled software pipelining, zero masked memory loads/stores across all AVX-512 VBMI paths (immune to Zen 5 4 KiB page-boundary stalls), `vmovdqa32 {%k}` contiguous decode packing, L1d-writeback Store-Queue pacing, and RFO-aware L3 `prefetchw` gating. On AMD EPYC Zen 5 (v0.5.2): short encode **1.89–2.61 ns** & decode **2.41–3.70 ns** (#1 in all 18/18 sizes), 768 B decode **74.7 GB/s** (`2.93×` `base64-turbo`), 16 KiB encode **147.0 GB/s** & decode **109.1 GB/s**, 64 KiB decode **90.6 GB/s**, 1 MiB encode/decode **51.9 / 50.9 GB/s**, 4 MiB encode **41.4 GB/s**, and 4-core parallel **252.5 GB/s** encode / **240.4 GB/s** decode at 1 MiB. Details: [`benchmarks/cross-arch.md`](benchmarks/cross-arch.md).
- **#1 Short Encode & Decode Latency (18 / 18 cells, 8 B – 128 B)**: Pure 128-bit XMM `encode_8`, pinned inline-asm multipliers with zero `black_box` barriers, and dedicated SIMD short decoders rank **#1 across all 9 short encode and 9 short decode sizes** on Intel i7-10700 (short encode **4.16–9.56 ns**, −18% to −33% vs v0.4.0; short decode **3.94–10.24 ns**).
- **#1 Full-Validation Bulk Decode & 24.7 GB/s Peak AVX2 Encode**: Unified single-call 2×2 software-pipelined AVX2 decode (`yolow64_decode_std_any` / `url_any`) sustains **21.95–22.45 GB/s** across 8 KiB–1 MiB and **18.47 GB/s** at 4 MiB under **100% block and trailing-bit validation** (6-process medians on i7-10700). 4×2 ping-pong software-pipelined AVX2 encode reaches **24.72 GB/s** (8 KiB), **24.61 GB/s** (64 KiB), **23.42 GB/s** (1 MiB), and **19.13 GB/s** (4 MiB, +31% vs v0.4.0).
- **32/64-Byte Non-Temporal Streaming for Any Decode Alignment**: Modular alignment peeling (`gcd(4, 32/64) = 4` on encode, **Bézout's identity** `gcd(3, 32/64) = 1` on decode) plus `vpermd+vpblendd` 3×32 B NT stores lift i7-10700 warm `decode_streaming` by **+46–62%** (`17.6–19.3 GB/s`) and cold `encode_streaming` to **11.0–12.4 GB/s** (1.51–1.84× cold cached); on Zen 5, cold NT64 streaming reaches **18.8–22.1 GB/s** (1.76–2.30× cold cached).
- **Persistent Spin-Then-Park Parallel Pool (`features = ["parallel"]`)**: Zero-dependency `const`-initialized worker pool with ski-rental spin-then-park waiting and LLC-aware multi-core NT streaming scales to **108.3 GB/s** encode / **79.7 GB/s** decode on i7-10700 (8C) and **252.5 GB/s** encode / **240.4 GB/s** decode (1 MiB) + **74.7 GB/s** decode (16 MiB 4T NT64) on Zen 5 (4C).
- **Zero-Overhead Safe Uninit & Raw-Pointer APIs + Zero Runtime Dependencies**: New `encode_into_uninit` / `decode_into_uninit` (`&mut [MaybeUninit<u8>]`) and `unsafe` `encode_unchecked` / `encode_raw` / `decode_unchecked` / `decode_raw` entry points, 2× unrolled AArch64 NEON encode/decode/validate (`vld3/vst4` + `vqtbl4q_u8`, verified under `qemu-aarch64`), pre-shifted scalar LUTs, and zero runtime third-party dependencies.

---

## Installation

```toml
[dependencies]
yolow64 = "0.5"
```

To enable cache-aware multi-threaded encoding and decoding:

```toml
[dependencies]
yolow64 = { version = "0.5", features = ["parallel"] }
```

---

## Quick Start

```rust
use yolow64::{Alphabet, Codec, Decoder, STANDARD};

fn main() -> Result<(), yolow64::Error> {
    // 1. Standard padded encode & decode
    let encoded = STANDARD.encode_to_string(b"hello")?;
    assert_eq!(encoded, "aGVsbG8=");
    assert_eq!(STANDARD.decode_to_vec(encoded.as_bytes())?, b"hello");

    // 2. URL-safe unpadded configuration
    let url = Codec {
        alphabet: Alphabet::UrlSafe,
        padding: false,
        ignore_whitespace: false,
    };
    assert_eq!(url.encode_to_string(&[0xfb, 0xff])?, "-_8");

    // 3. Chunked streaming decode
    let mut decoder = Decoder::new(STANDARD);
    let mut output = Vec::new();
    decoder.feed(b"aGV", &mut output)?;
    decoder.feed(b"sbG8=", &mut output)?;
    decoder.finish(&mut output)?;
    assert_eq!(output, b"hello");
    Ok(())
}
```

### API Overview

| Category | Methods | Description |
|---|---|---|
| **Zero-Allocation Slice & Uninit** | `Codec::encode`, `Codec::decode`, `encode_into_uninit`, `decode_into_uninit`, `encoded_len` | Writes directly into caller-provided `&mut [u8]` or `&mut [MaybeUninit<u8>]` buffers without zero-filling. |
| **Raw-Pointer (`unsafe`)** | `encode_unchecked`, `encode_raw`, `decode_unchecked`, `decode_raw` | Zero capacity-check / FFI pointer entry points while retaining 100% strict RFC 4648 validation on decode. |
| **Owned & Append** | `encode_to_string`, `append_encode`, `decode_to_vec`, `append_decode`, `encode_data_url` | Writes directly into spare `Vec` capacity without pre-zeroing. |
| **Streaming & I/O** | `Codec::encode_streaming`, `Codec::decode_streaming`, `Codec::encode_to_writer`, `Decoder::new / feed / finish` | 32/64-byte NT cold encode/decode (`≥ 4 KiB`, 4-byte aligned encode / any-alignment Bézout decode), bounded-RSS `Write` sink (`64 KiB` chunk buffer), and stateful chunked decoder. |
| **Validation** | `Codec::validate` | Verifies alphabet, padding, and trailing bits in place, returning the exact decoded byte length. |
| **Parallel** *(optional)* | `encode_parallel`, `decode_parallel`, `*_with_threads` | Persistent spin-then-park pool + LLC-aware multi-core NT streaming (**108.3 GB/s** enc / **79.7 GB/s** dec on i7-10700 8C; **252.5 GB/s** enc / **240.4 GB/s** dec on Zen 5 4C). |

> **Validation & Error Contract**: `STANDARD` requires canonical `=` padding and rejects whitespace. Setting `ignore_whitespace: true` skips **only** ASCII space (`' '`), tab (`'\t'`), CR (`'\r'`), and LF (`'\n'`). Setting `padding: false` forbids `=`. Every mode rejects non-zero trailing padding bits and reports the exact original byte and offset on `Error::InvalidByte { offset, byte }`. Caller-provided buffers and streaming `Decoder` outputs may contain partial bytes on error and should be discarded when whole-message validity is required.

---

## Architecture

![Decode Pipeline](docs/figures/decode-pipeline.svg)

![CPU Dispatch and Fallback](docs/figures/cpu-dispatch.svg)

![Cache-Aware Encode and Non-Temporal Streaming](docs/figures/encode-streaming.svg)

---

## Performance

### AVX-512 and other CPUs (v0.5.2)

Strict encode / decode 3-process medians in GB/s on AMD EPYC Zen 5 (InstaBox VM, AVX-512 VBMI/VBMI2), one core: `yolow64` / `base64-turbo` / `simdutf`. Higher is better; the bold value is the fastest.

| Input | Encode | Decode |
|---:|---|---|
| **768 B** | **94.9** / 67.4 / 86.4 | **74.7** / 25.5 / 26.0 |
| **1536 B** | **131.2** / 81.6 / 82.0 | **92.5** / 40.6 / 37.7 |
| **8 KiB** | **141.3** / 125.6 / 99.4 | **105.6** / 84.3 / 53.3 |
| **16 KiB** | **147.0** / 136.4 / 120.1 | **109.1** / 87.5 / 58.0 |
| **64 KiB** | 79.4 / 76.9 / **79.5** | **90.6** / 82.0 / 61.1 |
| **256 KiB** | **94.9** / 93.2 / 94.3 | **100.7** / 88.2 / 60.1 |
| **1 MiB** | **51.9** / 42.6 / 47.4 | **50.9** / 43.5 / 46.3 |
| **4 MiB** | **41.4** / 34.1 / 29.9 | 41.5 / 42.4 / **42.8** |

On this same Zen 5 host (v0.5.2): short encode **1.89–2.61 ns** and short decode **2.41–3.70 ns** (#1 in all 18/18 sizes); CRLF MIME-76 decode **11.5–58.3 GB/s** (256 B–4 MiB, #1 in all 5/5 sizes, up to 2.93× `simdutf`). 4-core parallel (measured on v0.5.0, same host): **252.5 GB/s** encode / **240.4 GB/s** decode at 1 MiB and **74.7 GB/s** decode at 16 MiB (4T NT64). Skylake-SP (BW tier, v0.4.0) and Zen 3 (AVX2, v0.4.0) measurements are in [`benchmarks/cross-arch.md`](benchmarks/cross-arch.md).

### Intel i7-10700 (AVX2) benchmarks, measured on v0.5.0

Re-measured on 2026-12-01 with v0.5.0 (three-process medians for `yolow64-compare` across 7 crates and cold streaming; six-process medians for `yolow64` `decode_quick`; `Turbo-Base64` columns from the v0.4.0 run on the identical `Intel Core i7-10700` Comet Lake host, Linux x86-64, Rust 1.99.0, `lto = "fat"`, `codegen-units = 1`, pinned via `taskset -c 4`). Full reproduction commands and raw CSVs are in [`benchmarks/README.md`](benchmarks/README.md) and [`research/`](research/README.md).

### 1. Short Input Latency (8 B – 128 B, ns/call, lower is better)

| Input | Encoded | `yolow64` v0.5.0 enc | Fastest enc | `yolow64` v0.5.0 dec | Fastest dec | Runner-up dec |
|---:|---:|---:|---|---:|---|---|
| **8 B** | 12 chars | **4.38** | **4.38 (`yolow64`)** | **4.43** | **4.43 (`yolow64`)** | 7.91 (`Turbo-Base64`) |
| **12 B** | 16 chars | **4.16** | **4.16 (`yolow64`)** | **3.94** | **3.94 (`yolow64`)** | 8.89 (`Turbo-Base64`) |
| **16 B** | 24 chars | **4.81** | **4.81 (`yolow64`)** | **4.62** | **4.62 (`yolow64`)** | 8.58 (`Turbo-Base64`) |
| **24 B** | 32 chars | **4.58** | **4.58 (`yolow64`)** | **4.16** | **4.16 (`yolow64`)** | 10.60 (`Turbo-Base64`) |
| **32 B** | 44 chars | **5.69** | **5.69 (`yolow64`)** | **5.69** | **5.69 (`yolow64`)** | 10.38 (`base64-simd`) |
| **48 B** | 64 chars | **5.46** | **5.46 (`yolow64`)** | **5.33** | **5.33 (`yolow64`)** | 12.70 (`Turbo-Base64`) |
| **64 B** | 88 chars | **6.76** | **6.76 (`yolow64`)** | **7.04** | **7.04 (`yolow64`)** | 12.80 (`Turbo-Base64`) |
| **96 B** | 128 chars | **6.99** | **6.99 (`yolow64`)** | **7.63** | **7.63 (`yolow64`)** | 16.83 (`Turbo-Base64`) |
| **128 B** | 172 chars | **9.56** | **9.56 (`yolow64`)** | **10.24** | **10.24 (`yolow64`)** | 18.78 (`base64-turbo`) |

![Short Decode Latency — All 9 Sizes](docs/figures/short-all.svg)

In v0.5.0, `yolow64` cuts short encode latency by **18–33%** over v0.4.0 and ranks **#1 across all 9 short encode and all 9 short decode sizes**.

---

### 2. Bulk Decode Throughput (8 KiB – 4 MiB, GB/s, higher is better)

Under equal 100% block validation (`FULLCHECK=1` for `Turbo-Base64`; see [`research/turbo-check.md`](research/turbo-check.md)), `yolow64` v0.5.0 leads **every size from 8 KiB through 4 MiB**:

| Input | `yolow64` v0.5.0 | `Turbo (FULLCHECK)`* | `encodify` | `base64-turbo` | `simdutf` | `base64-simd` |
|---:|---:|---:|---:|---:|---:|---:|
| **8 KiB** | **21.95** | 19.39 | 19.63 | 18.91 | 15.92 | 8.07 |
| **16 KiB** | **21.93** | 19.75 | 18.82 | 18.25 | 14.63 | 8.01 |
| **64 KiB** | **22.38** | 19.52 | 18.62 | 18.11 | 14.70 | 7.98 |
| **256 KiB** | **22.45** | 16.17 | 16.69 | 16.53 | 13.34 | 7.86 |
| **1 MiB** | **22.37** | 16.24 | 16.66 | 16.48 | 13.40 | 7.82 |
| **4 MiB** | **18.47** | 12.40 | 11.49 | 12.41 | 11.00 | 6.46 |

\* `Turbo-Base64 (FULLCHECK)` recorded on the same i7-10700 host in v0.4.0.

![Bulk Decode Throughput](docs/figures/decode-all.svg)

---

### 3. Bulk Encode Throughput (GB/s, higher is better)

| Input | `yolow64` v0.5.0 | `Turbo-Base64`* | `encodify` | `base64-turbo` | `simdutf` | `base64-simd` |
|---:|---:|---:|---:|---:|---:|---:|
| **8 KiB** | **24.72** | 23.8 | 21.88 | 21.41 | 19.55 | 11.01 |
| **64 KiB** | **24.61** | 23.5 | 21.61 | 21.36 | 19.15 | 10.76 |
| **1 MiB** | **23.42** | 20.1 | 19.40 | 19.27 | 17.10 | 10.38 |
| **4 MiB** | **19.13** | 14.0 | 15.27 | 14.56 | 13.63 | 9.16 |

With 4×2 modulo-scheduled software pipelining, `yolow64` v0.5.0 reaches **24.6–24.7 GB/s** at 8–64 KiB and **19.1 GB/s** at 4 MiB (+31% over v0.4.0), leading every bulk encode size.

![22-Library Encode Leaderboard](docs/figures/encode-all.svg)

### 4. CRLF-Tolerant Decode (GB/s, higher is better)

| Input | `yolow64` v0.5.0 (native) | `encodify` (native) | `simdutf` (native) | `base64-turbo` (filter+strict) |
|---:|---:|---:|---:|---:|
| **4 KiB** | **13.42** | 9.69 | 7.91 | 0.79 |
| **64 KiB** | **16.51** | 10.47 | 8.15 | 0.88 |
| **1 MiB** | **16.64** | 10.08 | 7.88 | 0.86 |
| **4 MiB** | **14.05** | 8.07 | 7.05 | 0.81 |

---

## Story & License

While building [PageSift](https://github.com/YOLOW92/pagesift), we needed Base64 for browser screenshots, MCP resources, and proxy authentication—workloads where strict RFC validation, allocation control, and real-world throughput are equally critical. `yolow64` extracts that codec into an independent library.

Licensed under [MIT](LICENSE). Third-party benchmark attribution and notices: [THIRD-PARTY.md](THIRD-PARTY.md).
