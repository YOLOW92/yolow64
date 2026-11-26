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

- **AVX-512 kernels (new in 0.4)**: Runtime-dispatched VBMI2 / VBMI / BW tiers in `src/avx512/` (`vpmultishiftqb` + `vpermb` encode, `vpermt2b` decode, branchless `vpcompressb` whitespace filter). On AMD Zen 5: 8 KiB encode **164.6 GB/s** and 16 KiB decode **101.4 GB/s** (`base64-turbo` 145.1 / 91.4, `simdutf` 110.5 / 62.2), first in all 9 short encode and 9 short decode sizes, and 2.8–4.9× the AVX2 path on the same core. On Skylake-SP (AVX-512 BW, no VBMI) 1.27–1.95× over AVX2 from 4 KiB. Details and caveats: [`benchmarks/cross-arch.md`](benchmarks/cross-arch.md).
- **#1 Short Encode & Decode Latency (18 / 18 cells, 8 B – 128 B)**: Hand-scheduled AVX2 short encoders and dedicated SIMD short decoders (`decode12`, `decode24`, `decode44`, `decode88`, and single-pass `decode172`) plus unpadded exact-length paths (`16 / 32 / 64 / 128` chars) rank **#1 in every single short encode and decode size** in the 8-library benchmark (`8 B` dec **4.62 ns**, `64 B` dec **7.00 ns**, `128 B` dec **10.04 ns**; `12 B` enc **6.05 ns**, `64 B` enc **8.66 ns**, `128 B` enc **11.60 ns**).
- **#1 Full-Validation Bulk Decode (8 KiB – 4 MiB)**: Hand-scheduled 4-shuffle AVX2 System V assembly kernels (`decode_asm.rs`) using De Morgan `vpandn` full-domain validation, `vpminub 63` Standard `'/'` clamping (12 vector ALU uops / 4 `vpshufb` per 32 B block), and Port-5-free saturating `vpaddusb` error accumulation sustain **21.0–21.7 GB/s** across 8 KiB–1 MiB and **17.50 GB/s** at 4 MiB while validating **100% of blocks and trailing padding bits**.
- **#1 CRLF / MIME-76 Whitespace-Tolerant Decode (4 KiB – 4 MiB)**: Nibble-automaton `vpshufb` whitespace classification and fused 2-line MIME-76 tail packing (5 YMM blocks per 2 lines) sustain **12.8–15.7 GB/s** at 4 KiB–1 MiB (**1.3–1.6×** faster than `encodify`, **1.6–2.1×** faster than `simdutf`).
- **23.4 GB/s Peak Encode + Cache-Aware Non-Temporal Streaming**: Anti-4K-aliasing AVX2 assembly encode kernels (`encode_asm.rs`) reach **23.4 GB/s** (4 KiB), **23.3 GB/s** (16 KiB and 64 KiB), and **22.6 GB/s** (1 MiB). In the recorded cold-buffer tests, `encode_streaming` improved encode throughput by **1.45–1.62×** at 4 KiB–4 MiB. The v0.4.0 `decode_streaming` run improved cold decode throughput by **1.21–1.41×** at 16 KiB–4 MiB. `encode_to_writer` bounds peak RSS via a 64 KiB chunk buffer.
- **Independent Hardware Dispatch & Zero Runtime Dependencies**: Uses only the Rust standard library (`std`) at runtime. The CPU is classified once into a single tier (AVX-512 VBMI2 > VBMI > BW > AVX2 > scalar) and `BMI2` is detected independently; `AArch64 NEON` and portable scalar fallbacks share identical validation semantics and error offsets.

---

## Installation

```toml
[dependencies]
yolow64 = "0.4"
```

To enable cache-aware multi-threaded encoding and decoding:

```toml
[dependencies]
yolow64 = { version = "0.4", features = ["parallel"] }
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
| **Zero-Allocation Slice** | `Codec::encode`, `Codec::decode`, `Codec::encoded_len`, `Codec::max_decoded_len` | Writes directly into caller-provided `&mut [u8]` buffers and returns bytes written. |
| **Owned & Append** | `encode_to_string`, `append_encode`, `decode_to_vec`, `append_decode`, `encode_data_url` | Writes directly into spare `Vec` capacity without pre-zeroing. |
| **Streaming & I/O** | `Codec::encode_streaming`, `Codec::decode_streaming`, `Codec::encode_to_writer`, `Decoder::new / feed / finish` | One-shot non-temporal cold encode/decode (`≥ 4 KiB`), bounded-RSS `Write` sink (`64 KiB` chunk buffer), and stateful chunked decoder. |
| **Validation** | `Codec::validate` | Verifies alphabet, padding, and trailing bits in place, returning the exact decoded byte length. |
| **Parallel** *(optional)* | `encode_parallel`, `decode_parallel`, `*_with_threads` | Cache-aware worker selection based on input size and detected CPU LLC (**38.6–40.7 GB/s** encode, **37.2–39.6 GB/s** decode at 4 MiB). |

> **Validation & Error Contract**: `STANDARD` requires canonical `=` padding and rejects whitespace. Setting `ignore_whitespace: true` skips **only** ASCII space (`' '`), tab (`'\t'`), CR (`'\r'`), and LF (`'\n'`). Setting `padding: false` forbids `=`. Every mode rejects non-zero trailing padding bits and reports the exact original byte and offset on `Error::InvalidByte { offset, byte }`. Caller-provided buffers and streaming `Decoder` outputs may contain partial bytes on error and should be discarded when whole-message validity is required.

---

## Architecture

![Decode Pipeline](docs/figures/decode-pipeline.svg)

![CPU Dispatch and Fallback](docs/figures/cpu-dispatch.svg)

![Cache-Aware Encode and Non-Temporal Streaming](docs/figures/encode-streaming.svg)

---

## Performance

### AVX-512 and other CPUs (v0.4.0)

Strict encode / decode in GB/s on AMD EPYC Zen 5 (AVX-512 VBMI/VBMI2), one core: `yolow64` / `base64-turbo` / `simdutf`. Higher is better; the bold value is the fastest.

| Input | Encode | Decode |
|---:|---|---|
| **1536 B** | **129.1** / 64.8 / 71.5 | **97.6** / 43.4 / 41.5 |
| **8 KiB** | **164.6** / 145.1 / 110.5 | **98.3** / 91.6 / 58.3 |
| **16 KiB** | **163.0** / 146.6 / 130.8 | **101.4** / 91.4 / 62.2 |
| **64 KiB** | 81.0 / **84.8** / 85.0 | 82.5 / **89.4** / 65.5 |
| **1 MiB** | **54.9** / 47.3 / 52.4 | **54.9** / 47.5 / 49.3 |
| **4 MiB** | **40.9** / 34.1 / 27.3 | 39.5 / 40.3 / **43.7** |

Skylake-SP (BW tier): 1.27–1.95× over AVX2 from 4 KiB (the tier is only used from 512 B). Zen 3 (AVX2 tier) is first in all 9 short decode sizes and leads most bulk sizes, with a few exceptions listed in [`benchmarks/cross-arch.md`](benchmarks/cross-arch.md). The Zen 5 and Skylake-SP numbers are cloud VM medians from single sessions and are noisy above 1 MiB.

### Intel i7-10700 (AVX2) 8-library tables, measured on v0.4.0

Re-measured on 2026-11-27 with v0.4.0 (three processes for the 8-library harness, six for `yolow64` decode). All 8-library comparisons ran on the same machine, inputs, and 64-byte aligned preallocated buffers (`Intel Core i7-10700` Comet Lake, AVX2 + BMI2, no AVX-512, Linux x86-64, Rust 1.99.0, `lto = "fat"`, `codegen-units = 1`, pinned via `taskset -c 4`). Full reproduction commands, raw per-round CSVs, and hardware counter analyses are in [`benchmarks/README.md`](benchmarks/README.md) and [`research/`](research/README.md).

### 1. Short Input Latency (8 B – 128 B, ns/call, lower is better)

| Input | Encoded | `yolow64` enc | Fastest enc | `yolow64` dec | Fastest dec | Runner-up dec |
|---:|---:|---:|---|---:|---|---|
| **8 B** | 12 chars | **6.56** | **6.56 (`yolow64`)** | **4.62** | **4.62 (`yolow64`)** | 7.91 (`Turbo-Base64`) |
| **12 B** | 16 chars | **6.05** | **6.05 (`yolow64`)** | **3.94** | **3.94 (`yolow64`)** | 8.89 (`Turbo-Base64`) |
| **16 B** | 24 chars | **6.72** | **6.72 (`yolow64`)** | **4.62** | **4.62 (`yolow64`)** | 8.58 (`Turbo-Base64`) |
| **24 B** | 32 chars | **6.41** | **6.41 (`yolow64`)** | **4.38** | **4.38 (`yolow64`)** | 10.60 (`Turbo-Base64`) |
| **32 B** | 44 chars | **7.90** | **7.90 (`yolow64`)** | **5.69** | **5.69 (`yolow64`)** | 10.48 (`base64-simd`) |
| **48 B** | 64 chars | **7.44** | **7.44 (`yolow64`)** | **5.48** | **5.48 (`yolow64`)** | 12.70 (`Turbo-Base64`) |
| **64 B** | 88 chars | **8.66** | **8.66 (`yolow64`)** | **7.00** | **7.00 (`yolow64`)** | 12.80 (`Turbo-Base64`) |
| **96 B** | 128 chars | **9.45** | **9.45 (`yolow64`)** | **7.42** | **7.42 (`yolow64`)** | 16.83 (`Turbo-Base64`) |
| **128 B** | 172 chars | **11.60** | **11.60 (`yolow64`)** | **10.04** | **10.04 (`yolow64`)** | 18.84 (`base64-turbo`) |

![Short Decode Latency — All 9 Sizes](docs/figures/short-all.svg)

In v0.4.0, `yolow64` is **#1 across 9 out of 9 short decode sizes** (even against `Turbo-Base64`'s default partial-check build) and **#1 across 9 out of 9 short encode sizes** in the 8-library harness.

---

### 2. Bulk Decode Throughput (8 KiB – 4 MiB, GB/s, higher is better)

Under equal 100% block validation (`FULLCHECK=1` for `Turbo-Base64`; see [`research/turbo-check.md`](research/turbo-check.md) for disassembly verification of its default 25%-check mode), `yolow64` v0.4.0 leads **every size from 8 KiB through 4 MiB** (and from 256 KiB upward even exceeds default 25%-check `Turbo-Base64`):

| Input | `yolow64` v0.4.0 | `Turbo (FULLCHECK)` | `encodify` | `base64-turbo` | `simdutf` | `base64 (SIMD)` | `base64-simd` | `base64 (scalar)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **8 KiB** | **21.66** | 19.39 | 19.73 | 18.92 | 16.10 | 12.38 | 8.08 | 2.09 |
| **16 KiB** | **21.04** | 19.75 | 18.58 | 17.87 | 14.54 | 12.25 | 7.96 | 2.08 |
| **64 KiB** | **21.49** | 19.52 | 18.02 | 17.80 | 14.29 | 12.22 | 7.92 | 2.07 |
| **256 KiB** | **21.47** | 16.17 | 16.63 | 16.35 | 13.28 | 11.74 | 7.85 | 2.08 |
| **1 MiB** | **21.52** | 16.24 | 16.19 | 15.95 | 12.76 | 10.71 | 7.68 | 2.07 |
| **4 MiB** | **17.50** | 12.40 | 9.39 | 10.38 | 9.35 | 8.11 | 6.03 | 1.88 |

![Bulk Decode Throughput](docs/figures/decode-all.svg)

---

### 3. Bulk Encode Throughput & 22-Library Leaderboard (GB/s, higher is better)

| Input | `yolow64` v0.4.0 | `Turbo-Base64` | `encodify` | `base64-turbo` | `simdutf` | `base64-simd` | `base64 (SIMD)` | `base64 (scalar)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **8 KiB** | 23.0 | **23.8** | 21.4 | 21.0 | 19.4 | 10.8 | 10.1 | 2.5 |
| **64 KiB** | 23.3 | **23.5** | 21.3 | 21.1 | 19.2 | 10.7 | 10.0 | 2.5 |
| **1 MiB** | **22.6** | 20.1 | 18.9 | 18.3 | 16.8 | 10.1 | 9.2 | 2.5 |
| **4 MiB** | **14.6** | 14.0 | 13.0 | 10.5 | 11.3 | 7.7 | 7.3 | 2.3 |

On bulk encode, `Turbo-Base64` leads at 8, 16, and 64 KiB. `yolow64` leads at 256 KiB, 1 MiB, and 4 MiB. In the 22-library chart, the `yolow64` row uses the v0.4.0 run and the other rows use the earlier encode campaign.

![22-Library Encode Leaderboard](docs/figures/encode-all.svg)

### 4. CRLF-Tolerant Decode (GB/s, higher is better)

| Input | `yolow64` v0.4.0 (native) | `encodify` (native) | `simdutf` (native) | `Turbo-Base64` (filter+strict) |
|---:|---:|---:|---:|---:|
| **4 KiB** | **12.8** | 9.9 | 7.9 | 0.9 |
| **64 KiB** | **15.7** | 10.4 | 8.1 | 0.9 |
| **1 MiB** | **15.6** | 9.7 | 7.4 | 0.9 |
| **4 MiB** | **11.1** | 6.8 | 5.8 | 0.8 |

---

## Story & License

While building [PageSift](https://github.com/YOLOW92/pagesift), we needed Base64 for browser screenshots, MCP resources, and proxy authentication—workloads where strict RFC validation, allocation control, and real-world throughput are equally critical. `yolow64` extracts that codec into an independent library.

Licensed under [MIT](LICENSE). Third-party benchmark attribution and notices: [THIRD-PARTY.md](THIRD-PARTY.md).
