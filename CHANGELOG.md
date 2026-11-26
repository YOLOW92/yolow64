# Changelog

## 0.4.0 — 2026-11-27

AVX-512 kernels with a five-tier runtime dispatch, cross-OS x86-64 assembly, and AVX2 short-decode / mid-size encode tuning.

### AVX-512 (new, `src/avx512/`)

- Added hand-scheduled AVX-512 System V assembly for encode, strict decode, validate, MIME-76 / PEM-64 line decode and whitespace filtering:
  - **VBMI / VBMI2** (`Avx512Vbmi`, `Avx512Vbmi2`): `vpmultishiftqb` + `vpermb` encode, `vpermt2b` 128-entry lookup decode with `vpternlogd` error accumulation, three 64 B loads per 192 B encode block, `valignd`-stitched contiguous decode stores, masked tails, non-temporal paths with 64 B-aligned peel, and `prefetchw` on the destination above 48 KiB. Short fixed-length encoders (8–128 B) and decoders (12–172 chars). `vpcompressb` whitespace filter (VBMI2) with no data-dependent branches.
  - **BW/VL** (`Avx512Bw`, CPUs without VBMI such as Skylake-SP): 512-bit encode/decode/validate, used from 512 B upward (shorter inputs use AVX2 because of the licence downclock).
- Dispatch is one relaxed-atomic tier in `src/cpu.rs` (`Scalar < Avx2 < Avx512Bw < Avx512Vbmi < Avx512Vbmi2`); a thread-local cap makes every tier testable on any machine.
- Measured on AMD Zen 5: 8 KiB encode 164.6 GB/s and 16 KiB decode 101.4 GB/s (vs 145.1 / 91.4 for `base64-turbo`, 110.5 / 62.2 for `simdutf`); first in all 9 short encode and 9 short decode sizes; same-core speedup over AVX2 of 2.79–4.95× (encode) and 3.07–3.80× (decode). On Skylake-SP the BW tier is 1.27–1.95× over AVX2 from 4 KiB. See [`benchmarks/cross-arch.md`](benchmarks/cross-arch.md).

### x86-64 portability

- All x86-64 assembly now goes through one macro (`src/x86_asm.rs`) and `extern "sysv64"`, emitting ELF, Windows COFF and macOS Mach-O sections; constants are 64-byte aligned.
- Removed the legacy `src/avx2/lab.rs` experiments and unused Rust bulk encoders (about 3,000 lines).

### AVX2 changes

- Short decode: unified return types for tail calls and a single-`vpshufb` store in `decode16`; 12 B decode measured 5.25 → 4.4 ns on i7-10700.
- Mid-size encode: macro-fused `sub; ja` loop prologue replaces the magic-multiply block count, with JCC-erratum-safe alignment; 8 KiB encode 354.9 → 346 ns (23.69 GB/s).
- `Codec::decode_streaming` cold benchmark extended to 7 sizes (1.17–1.39× cold speedup at 16 KiB–4 MiB).

### Fixes and verification

- Fixed a dispatch bug where AVX2 power-of-two tail kernels bypassed the AVX-512 BW tier for `decode_to_vec`, `append_decode` and `decode_streaming`.
- Fixed `Codec::decode_short_slow` returning `InvalidByte { byte: 61 }` instead of `InvalidPadding` for an interior `=`.
- New tests: all five tiers against scalar through the public API (including 49151–49153 B, 65536 B, streaming decoder chunking), exhaustive 0–255 short inputs, and a 96 KiB `PROT_NONE` guard-page test.
- Verified on Intel Comet Lake, AMD Zen 3, AMD Zen 5 and Intel Skylake-SP hardware; `clippy -D warnings` on Linux, Windows and `aarch64-apple-darwin`.
- Not yet measured: Intel Ice Lake / Sapphire Rapids (the 48 KiB `prefetchw` threshold was tuned on Zen 5).

## 0.3.1 — 2026-11-26

Major AVX2 assembly kernel overhaul (De Morgan `vpandn` + `vpminub 63` 4-shuffle decode, anti-4K-aliasing encode, nibble-automaton MIME-76/CRLF decode), `Codec::decode_streaming`, and parallel safety fix.

### Decode & Validation Kernels

- Replaced the 5-shuffle bulk decode loop with hand-scheduled 4-shuffle AVX2 System V assembly kernels in `src/avx2/decode_asm.rs`:
  - Applies De Morgan's identity `bad = (~V) & H = vpandn(V, H)` for single-instruction full-domain validation across all 256 byte values.
  - Uses unsigned saturation clamp `vpminub(raw, 63)` on the Standard alphabet to map `'/'` (`66 -> 63`) in one Port 0/1 cycle, cutting Port 5 `vpshufb` pressure from 5 to 4 per 32-byte block and total vector ALU demand to 12 uops (4.0 cycles/block theoretical floor).
  - Isolates error accumulation onto Port 0/1 via saturating `vpaddusb` instead of `vpor` to prevent Port 5 contention.
  - Sustains **21.13–21.69 GB/s** across 8 KiB–1 MiB and **18.56 GB/s** at 4 MiB under 100% block validation (outperforming v0.3.0 by 5.3%–8.5%, and even exceeding default 25%-check `Turbo-Base64` from 256 KiB upward).
- Split dedicated fixed-length short decoders into `src/avx2/decode_short.rs`, flattened `Codec::decode` short dispatch, and added straight-line `decode172` (128 B payload):
  - Retains **#1 across all 9 short decode sizes (8 B – 128 B)** while cutting latency by 11%–34% across 8/9 sizes (`8 B: 4.82 ns`, `24 B: 5.50 ns`, `32 B: 5.91 ns`, `48 B: 6.91 ns`, `64 B: 7.46 ns`, `96 B: 8.66 ns`, `128 B: 10.34 ns`).
- Rewrote `src/avx2/whitespace.rs` with a nibble-automaton `vpshufb` whitespace classifier and fused two-line MIME-76 tail packing (2 lines -> 5 YMM blocks), lifting CRLF-tolerant decode by **68%–81%** (`4 KiB: 12.8 GB/s`, `64 KiB: 15.8 GB/s`, `1 MiB: 15.5 GB/s`, `4 MiB: 11.6 GB/s`) to rank **#1 across all CRLF sizes** in the 8-library benchmark.

### Encode & Streaming

- Added hand-scheduled AVX2 assembly encode kernels (`src/avx2/encode_asm.rs`) with register-resident constants, grouped 4-load / 4-store scheduling to avoid Intel false 4K aliasing stalls, and `sfence`-ordered non-temporal streaming stores (`yolow64_encode_avx2_nt`).
- Now ranks **#1 across all 9 short encode sizes (8 B – 128 B)** (`12 B: 5.60 ns`, `24 B: 5.84 ns`, `48 B: 6.96 ns`, `64 B: 7.84 ns`, `96 B: 8.61 ns`, `128 B: 11.34 ns`) and lifts bulk encode peak to **23.45 GB/s** (16 KiB) / **23.36 GB/s** (64 KiB) / **22.53 GB/s** (1 MiB).
- Added **`Codec::decode_streaming`** for one-shot cold-buffer decoding with non-temporal stores from 4 KiB upward.

### Parallel, Safety & Verification

- **Fixed a parallel decode chunk-boundary padding bug** in `src/parallel.rs`: interior chunks now force `padding: false` and verify exact output lengths so invalid interior `=` padding at worker boundaries is strictly rejected with `Error::InvalidPadding`.
- Improved parallel scheduling: calling thread now processes chunk 0 (avoiding one thread spawn), 64-byte cache-line chunk alignment, and symmetric 4-worker LLC-aware decode scaling (**37.2–39.6 GB/s** decode and **38.6–40.7 GB/s** encode at 4 MiB).
- Added Linux MMU hardware guard-page test (`guard_page_no_oob_reads_or_writes`), malformed MIME-76/PEM-64 edge tests, extreme whitespace streaming tests, and verified `clippy -D warnings` across Linux x86-64, Windows x86-64, and `aarch64-apple-darwin`.

## 0.3.0 — 2026-11-12

Architecture decoupling, new short/tail SIMD decode kernels, and documentation overhaul.

### Decode Kernels

- Added dedicated padded short-input SIMD kernels in `src/avx2/decode.rs`:
  - `decode12` (8 B payload, 12 chars): safe 11-byte + `'A'` load into 128-bit XMM, single-pass hash translation/validation/pack, and `_mm_extract_epi8::<8>` trailing padding-bit check (**5.47 ns**, 2.61× faster than v0.2).
  - `decode24` (16 B payload, 24 chars): overlapping `0..16` and `8..24` (`"=="` replaced by `"AA"`) combined into a single 256-bit AVX2 vector pass with `_mm_extract_epi8::<4>` padding-bit check (**5.69 ns**, 1.50× faster).
  - `decode44` (32 B payload, 44 chars): fused 256-bit AVX2 block (`0..32`) + overlapping 128-bit XMM block (`28..44`) sharing LUT registers and a single `vptest` (**6.89 ns**, 2.78× faster).
  - `decode88` (64 B payload, 88 chars): fused 2×256-bit AVX2 blocks (`0..64`) + 128-bit XMM block (`64..80`) + BMI2 `pext6_be` tail (`80..86`) (**10.96 ns**, 2.11× faster).
- Added fused bulk + tail kernels `decode_hash4_tail44` (`groups * 128 + 44` chars, covering 128 B and 8 KiB) and `decode_hash4_tail88` (`groups * 128 + 88` chars, covering 16 KiB–4 MiB), lifting 8 KiB decode to **20.41 GB/s** and 64 KiB–1 MiB decode to **20.36–20.40 GB/s** (#1 across all 9 short sizes and all 6 full-validation bulk sizes).

### Architecture & Safety Fixes

- Decoupled monolithic `src/lib.rs` and `src/avx2.rs` into focused modules: `src/cpu.rs`, `src/tables.rs`, `src/encode.rs`, `src/decode.rs`, `src/stream.rs`, `src/parallel.rs`, and `src/avx2/{mod,encode,decode,whitespace,lab}.rs`.
- Fixed `Decoder::feed` partial buffer fill bug where a buffered 1–3 byte prefix was not completed before returning when the new strict chunk had `< 4` bytes.
- Fixed `decode_parallel_with_threads` silently clamping `max_threads` to 2 and documented that parallel chunk errors may leave partial output in caller slices.
- Removed dead constant loads from the `decode_hash4` assembly loop and isolated experimental kernels into `#[cfg(test)] mod lab`.

## 0.2.1 — 2026-11-11

Documentation-only patch.

- Point installation at crates.io (`yolow64 = "0.2"`).
- No code, validation or benchmark changes.

## 0.2.0 — 2026-11-11

Performance and compatibility release.

### Decode

- Replaced the bulk decode kernel with a four-block AVX2 hash loop using
  clean-room translation/validation tables, speculative validation, and
  per-quad/pack constants held in registers.
- Added a BMI2 `pext` tail for padded 24- and 172-character inputs, and a
  single-call 24-character `avx2+bmi2` kernel. Exact-length no-padding
  16/32/64/128-character inputs bypass the general dispatch.
- Short-decode cells are first at 12, 16, 24, 48, 96 and 128 bytes in the
  recorded eight-library run; the bulk path is first from 64 KiB through 4 MiB
  under equal full validation.
- Full validation is retained for every block. Padding-bit checks reject
  non-zero trailing bits.

### Encode

- Added adaptive non-temporal stores above `3/7` of the detected LLC, a
  streaming encode API, and a memory-bounded `encode_to_writer`.
- Short 8/16/32-byte fast paths use a single conversion and overwrite the
  padding characters instead of running the generic tail.
- The optional `parallel` feature uses cache-aware workers; large inputs stay
  on the single-thread streaming path when that is faster.

### Compatibility and safety

- AVX2 and BMI2 are detected independently. BMI2 `pext` paths run only when
  both features are present; AVX2-only and scalar CPUs fall back without
  executing BMI2 instructions.
- Added exact-output canary tests for caller-provided decode buffers and
  streaming encode buffers, plus explicit non-zero-trailing-bit tests and a
  test-only no-BMI2 fallback switch.
- MSRV is Rust 1.89; CI covers Linux x86-64, aarch64 cross-check and Windows
  cross-check.

### Benchmarks and records

- The internal R&D record, including rejected kernels, moved to
  [`research/`](research/README.md).
- Benchmark numbers are snapshots from a shared Intel i7-10700; see
  [`benchmarks/README.md`](benchmarks/README.md) and
  [`research/decode.md`](research/decode.md).
- Turbo-Base64 comparisons in the release tables use `FULLCHECK=1` for equal
  validation. Its default build checks only the first of four blocks in the
  256-byte hot loop; the verification is in
  [`research/turbo-check.md`](research/turbo-check.md).
