# Changelog

## 0.5.2 — 2026-12-01

Complete root-cause elimination of AMD EPYC Zen 5 AVX-512 4 KiB page-boundary stalls, L1d writeback Store-Queue bottlenecks, and L3 `prefetchw` regressions across all VBMI short, medium, bulk, NT-peel, MIME-76, and whitespace paths.

### AVX-512 VBMI Zen 5 Microarchitectural Fixes (`src/avx512/`, `src/decode.rs`)

- **Eliminated all masked memory loads/stores & overlapping cross-page stores across every VBMI path (`decode_vbmi_asm.rs`, `encode_asm.rs`, `decode.rs`, `encode.rs`, `whitespace.rs`)**:
  - Hardware PMU (`perf stat`) analysis on AMD EPYC Zen 5 revealed two severe microarchitectural cliffs: (1) any masked store (`vmovdqu8 %xmm/%ymm/%zmm, mem{%k}`) or overlapping unaligned store crossing a 4 KiB page boundary onto a mapped page triggers a **~24–49 cycle ROB-drain (`retq`) stall** (causing `768 B` decode in v0.5.1 to collapse from `2.96×` to `1.21×` `base64-turbo`, and short kernels to drop 4×–6× at page boundaries); (2) any masked load or masked store whose vector footprint touches an **untouched/unmapped** next page (`mmap` file ends, demand-zero buffers, guard pages) incurs a **~750-cycle fault-suppression microcode assist** (`16 KiB` encode fell from `141 GB/s` to `46.8 GB/s`).
  - Rewrote all 9 short VBMI decoders (`decode12..decode172`), all 9 short VBMI encoders (`encode_8..encode_128`) + `encode_up_to_48`, bulk tails (`ENC_VBMI_TAIL_MASKED` / `.Ldv_pad_final` with zero-extra-`vpermb` shift fusion into `shuf0` / `pack_lo48` and exact power-of-2 unmasked stores), `yolow64_encode_vbmi_nt` peel/tail, `MIME76_VBMI_4LINES` / `MIME76_VBMI_1LINE`, and `first_special` / `filter_whitespace_vbmi2` to use **zero masked memory loads or stores** and contiguous non-overlapping writes.
  - 64-byte aligned the `Stage512` stack scratch buffer in `decode_whitespace_short` (`src/decode.rs`).
- **`vmovdqa32 {%k5/%k6/%k7}` contiguous 3×64 B decode packing & L1d/L3 regime tuning (`decode_vbmi_asm.rs`, `encode_asm.rs`)**:
  - Replaced `valignd` / memory-mask stitching in `DEC_VBMI_4_CONTIG`, `DEC_VBMI_4_INTER`, `DEC_VBMI_DRAIN_4_CONTIG`, and `PEM64_VBMI_4LINES` with 16-bit dword merge-masking `vmovdqa32 {%k5/%k6/%k7}` (cutting `DecodeVbmiParams` by 192 B and eliminating shuffle-port contention).
  - Routed `<= 1536 B` decode (`1..=8` groups) to batched `DEC_VBMI_4_CONTIG`, `21–160 KiB` decode (`113..=853` groups) to interleaved `DEC_VBMI_4_INTER`, and `20–160 KiB` encode to a Store-Queue-paced loop with separated `vmovdqu64` + `vpermb` (10× lower `store_queue_rsrc_stall` than fused memory-operand `vpermb`).
  - Restored `prefetchw +2048 B` across Zen 5's L3 RFO window (`640 KiB–6 MiB` raw, prefetch-free above `6 MiB`).

### Measured Impact on AMD EPYC Zen 5 (3-process medians vs v0.5.1)

- **768 B decode**: `29.5 → 74.7 GB/s` (**+153%**, `1.21× → 2.93×` `base64-turbo`).
- **1536 B decode**: `70.2 → 92.5 GB/s` (**+32%**, `1.86× → 2.28×` `base64-turbo`).
- **64 KiB decode / encode**: `71.9 → 90.6 GB/s` (**+26%**, `0.91× → 1.11×` `base64-turbo`) / `72.3 → 79.4 GB/s` (**+10%**, `1.03×` `base64-turbo`).
- **1 MiB encode / decode**: `46.1 → 51.9 GB/s` (`1.22×` turbo) / `46.5 → 50.9 GB/s` (`1.17×` turbo).
- **4 MiB encode**: `35.1 → 41.4 GB/s` (**+18%**, `1.21×` turbo, `1.38×` `simdutf`).
- **Short inputs (8–128 B)**: encode **`1.89–2.61 ns`** (`48 B` `1.89 ns`), decode **`2.41–3.70 ns`** (`12 B` `2.41 ns`, `24 B` `2.53 ns`, `96 B` `2.65 ns`) — #1 in all 18/18 sizes with zero 4 KiB page-crossing cliffs.
- **CRLF MIME-76 decode**: `256 B` **`11.5 GB/s`** (now #1 over `simdutf`), `64 KiB` **`58.3 GB/s`** (`2.93×` `simdutf`) — #1 in all 5/5 sizes.
- **Untouched-next-page cliff (`mmap`/fresh allocations)**: `16 KiB` encode jumped from `46.8` to **`141.1 GB/s`** (+201%) in isolated page-boundary probes.

### Verification

- Expanded `tests/scalar.rs` (`guard_page_no_oob_reads_or_writes`) backing buffers from 3 MiB to **9 MiB** with `PROT_NONE` guard pages covering every new regime boundary (`8/9`, `112/113`, `853/854`, `3413/3414`, `32768/32769` groups and `20 KiB / 160 KiB / 640 KiB / 6 MiB` encode boundaries), plus exhaustive `1..=47` padded/masked-tail canary tests in `src/avx512/mod.rs`.
- Verified **60 / 60 tests** natively on both Intel i7-10700 (AVX2) and AMD EPYC Zen 5 (AVX-512 VBMI/VBMI2), `cargo clippy --all-targets --all-features -- -D warnings` clean, and cross-compile verified on `aarch64-apple-darwin` and `x86_64-pc-windows-gnu`.

## 0.5.1 — 2026-12-01

Critical AArch64 NEON bug fix, cross-API / cross-tier error parity and parallel-pool hardening, plus Zen 5 AVX-512 medium-encode and L3 contiguous-store decode improvements.

### Critical & Correctness Fixes

- **Fixed fatal AArch64 NEON decode truncation / UB / silent validation bypass (`src/decode.rs`, `src/neon.rs`)**:
  - In v0.5.0, `neon::decode` was rewritten to consume 64-byte blocks while `src/decode.rs` still calculated `bulk_len` in 16-byte multiples, ignored `neon::decode`'s returned consumed count, and decoded only `&input[bulk_len..]` — leaving 12–36 uninitialized bytes in the output buffer and silently accepting invalid bytes in the skipped gap on ~75% of inputs `>= 64 B` (including every power-of-two length).
  - Rewrote the AArch64 decode glue to compute exact 64-byte bulk chunks, verify `consumed == bulk_len`, process the remainder non-recursively via a 64-byte scratch buffer (`decode_short` / `decode_whitespace`), and preserve exact first-offset error reporting (`decode_short_slow` on strict tail error).
  - Upgraded `src/neon.rs` with 2× unrolled `vsliq_n_u8` encode (`96 B → 128 B`) and decode (`128 B → 96 B` with dual error accumulators), added SIMD `neon::validate_bulk` (64 B + 16 B) wired into `Codec::validate`, and verified all **41/41 tests** (unit + `tests/scalar.rs` + `tests/parallel.rs`, including `PROT_NONE` guard pages and exhaustive 0..255 NEON tests) under `qemu-aarch64` (`aarch64-unknown-linux-gnu`).
- **Fixed `len % 4 == 1` error-variant parity (`src/decode.rs`, `src/parallel.rs`)**:
  - `decode_unchecked`, `decode_raw`, AVX2/AVX-512 strict decoders, and `decode_parallel` previously returned `Error::InvalidLength` before checking invalid bytes on malformed `len % 4 == 1` inputs (e.g., `b"A!AAA"`), disagreeing with `validate` and `Scalar` (`Error::InvalidByte { byte: b'!', offset: 1 }`). All APIs, SIMD tiers, and parallel decode now report identical errors.
- **Hardened persistent parallel pool (`src/parallel.rs`)**:
  - `dispatch_tasks` now recovers cleanly from `TryLockError::Poisoned` (safe because `WaitGuard::drop` always drains active workers before unlocking) and releases `dispatch_lock` before `resume_unwind`, preventing a worker panic from permanently disabling parallelism.
  - `WaitGuard::wait_all` now yields (`std::thread::yield_now()`) after `WAIT_SPIN_ITERS = 4_096` spins to avoid livelock/starvation under CPU oversubscription.

### AVX-512 Zen 5 Performance (`src/avx512/`)

- **Medium encode fast path (`encode_asm.rs`)**: Load only the 3 core VBMI constants (`zmm16..18`) at entry and handle `< 576 B` with a 4-load `vpermb` fast path (zero `shuf1..3` loads, zero `vpermi2b`, masked 48 B load on `192..207 B`). On AMD EPYC Zen 5 (3-process medians): `192 B` `29.1 → 37.2 GB/s` (#1), `384 B` `52.2 → 59.2 GB/s` (#1), `512 B` `60.7 → 66.9 GB/s` (#1).
- **L3 contiguous-store decode & two-tier `prefetchw` (`decode_vbmi_asm.rs`, `encode_asm.rs`)**:
  - Switched VBMI decode above 512 KiB encoded from overlapping stores to 3×64 B contiguous non-splitting stores (`DEC_VBMI_4_CONTIG`), eliminating split-line Store Queue stalls on L3 RFO misses.
  - Applied `+4096 B` write-intent `prefetchw` only in the L2-exit window (`384 KiB..1.5 MiB` encode / `512 KiB..2 MiB` decode) and dropped software prefetch above `1.5 MiB` / `2 MiB` to avoid STLB/MAB contention with hardware stream prefetchers.
  - On AMD EPYC Zen 5 (3-process medians): **4 MiB decode** jumped from `36.8` to **`42.5 GB/s`** (#1 over `simdutf` `40.0` and `base64-turbo` `36.3`), **1 MiB decode** `46.5 GB/s` (#1), **16 KiB** `142.2 GB/s` encode / `104.2 GB/s` decode (#1), leading **52 of 55** benchmark cells across short, medium, large, and CRLF workloads.

### Documentation & Tests

- Removed non-existent `Codec::max_decoded_len` from `README.md` and `docs/README.zh-CN.md`; corrected `docs/API.md` parallel threshold wording to the actual `256 KiB` (note: the v0.5.0 changelog line stating `128 KiB / 192 KiB` was inaccurate) and updated obsolete BMI2 `pext` text.
- Expanded `tests/scalar.rs`, `tests/parallel.rs`, `src/threshold_tests.rs`, `src/avx512/mod.rs`, and `src/neon.rs` to 59 x86-64 tests and 41 AArch64 tests (including 3 MiB `PROT_NONE` guard pages, `len % 4 == 1` parity, concurrent contention / park-unpark stress, and exhaustive 0..255 NEON encode/decode/validate).

## 0.5.0 — 2026-12-01

Cross-disciplinary algorithmic, microarchitectural, and concurrency overhaul across AVX2, AVX-512, AArch64 NEON, scalar, and parallel paths, plus zero-overhead uninitialized and raw-pointer public APIs.

### Modulo-Scheduled Software Pipelining & AVX2 Kernels (`src/avx2/`)

- **Encode (`encode_asm.rs`, `encode.rs`)**:
  - Replaced the 4-block bulk loop with **4×2 ping-pong modulo-scheduled software pipelining** (Lam, PLDI 1988; Rau, MICRO 1994), overlapping the next 4-block load bank with the current 4-block store bank to hide L1/L2 load latency and eliminate Intel false 4K aliasing stalls.
  - Upgraded `yolow64_encode_avx2_nt` to **32-byte `vmovntdq %ymm`** with 4×2 software pipelining and **modular alignment peeling** using $\gcd(4, 32) = 4$, enabling NT32 streaming for every 4-byte-aligned output buffer (4× broader than v0.4.0's 16-byte requirement).
  - Removed all `std::hint::black_box` barriers in short encoders via pinned pure `asm!` `vpmullw`/`vpmulhuw` helpers; rewrote `encode_8` as pure 128-bit XMM (zero `vzeroupper`, in-register `'='` blend) and eliminated redundant padding writes in `encode_16/32/64/128`.
  - Measured on Intel i7-10700 (Comet Lake, `taskset -c 4`): short encode latency dropped **17.6–33.2%** across all 9 sizes (`8 B: 6.56 → 4.38 ns`, `12 B: 6.05 → 4.16 ns`, `16 B: 6.72 → 4.81 ns`, `24 B: 6.41 → 4.58 ns`, `32 B: 7.90 → 5.69 ns`, `48 B: 7.44 → 5.46 ns`, `64 B: 8.66 → 6.76 ns`, `96 B: 9.45 → 6.99 ns`, `128 B: 11.60 → 9.56 ns`); bulk encode jumped to **24.72 GB/s** (8 KiB), **24.61 GB/s** (64 KiB), **23.42 GB/s** (1 MiB), **19.13 GB/s** (4 MiB, +31%); warm NT32 streaming rose from `18.6–19.5` to **22.2–22.9 GB/s** and cold NT32 reached **11.0–12.4 GB/s** (1.51–1.84× cold cached).
- **Decode (`decode_asm.rs`, `decode.rs`, `decode_short.rs`)**:
  - Unified bulk + remainder + padded tail into single-call **`yolow64_decode_std_any`** and **`yolow64_decode_url_any`** with **2×2 ping-pong software pipelining**, L1/L2 vs L3/DRAM prefetch gating for both Standard and URL-safe alphabets, and a unified zero-spill XMM padded tail (`pad_mode ∈ {0, 1, 2}`).
  - Upgraded **`yolow64_decode_std4_nt`** and **`yolow64_decode_url4_nt`** to **`vpermd + vpblendd` 3×32-byte `vmovntdq %ymm`** (cutting Port-5 packing uops per 4 blocks from 14 to 4) paired with **Bézout's identity alignment peeling** ($\gcd(3, 32) = 1$, $3^{-1} \equiv 11 \pmod{32}$) so **100% of output addresses** (every residue `dst % 32 ∈ 0..31`) enter 32-byte streaming stores.
  - Added 2-line fused-tail MIME-76 pairing to URL-safe whitespace decoding, reordered MIME-76 stores and PEM-64 2-line unrolling with interior spill and L1/L2 prefetch gating.
  - Marked `encode_uninit_with` / `decode_uninit_with` `#[inline(never)]` and `Codec::encode` / `Codec::decode` / `*_into_uninit` `#[inline(always)]` to eliminate callee-saved register spills on short paths.
  - Measured on Intel i7-10700: 6-process median bulk decode reached **21.95 GB/s** (8 KiB), **21.93 GB/s** (16 KiB), **22.38 GB/s** (64 KiB), **22.45 GB/s** (256 KiB), **22.37 GB/s** (1 MiB), **18.47 GB/s** (4 MiB); 4 KiB medium decode rose `19.3 → 21.92 GB/s` (+13.6%); CRLF MIME-76 decode reached **16.51–16.64 GB/s** (64 KiB–1 MiB) and **14.05 GB/s** (4 MiB, +26.6%); `decode_streaming` warm-stream jumped **+46–62%** (`11.9–12.2 → 17.6–19.3 GB/s`) and cold-stream reached **10.7–11.4 GB/s** at 64 KiB–16 MiB.

### AVX-512 VBMI / BW Refinements (`src/avx512/`)

- Replaced `valignd`-stitched cached stores in `yolow64_decode_vbmi_any` with **overlapping 64-byte stores** + **4×2 ping-pong software pipelining** inside L1/L2 (eliminating 3 permute-pipe ops per 4 blocks) and switched above Zen 5's 1 MiB L2 (`> 512 KiB` encoded) to 4-block overlapping + write-intent `prefetchw +2048` only (RFO asymmetry: avoiding software `prefetcht0` competition for L1d MABs).
- Upgraded `yolow64_encode_vbmi` with 4×2 software pipelining inside L1/L2 (`≤ 384 KiB`) and 4-block `prefetchw +2048` above L2 (`> 384 KiB`).
- Extended NT64 streaming alignment peeling to **4-byte aligned outputs** on encode ($\gcd(4, 64) = 4$, both VBMI and BW) and **all 64 output alignment classes** on VBMI decode via **Bézout's identity** ($\gcd(3, 64) = 1$, $3^{-1} \equiv 43 \pmod{64}$).
- Measured on AMD EPYC Zen 5 (InstaBox, 4-core VM): short encode **2.83–3.83 ns** and short decode **2.50–4.11 ns** (#1 in all 18/18 sizes); 3-process median decode **99.70 GB/s** (8 KiB) and **101.83 GB/s** (16 KiB, +24–25% over `base64-turbo` on the same core); `encode_streaming` cold **18.8–21.6 GB/s** (2.15–2.30× cold cached) and `decode_streaming` warm-stream **36.6–38.6 GB/s** / cold **17.4–22.1 GB/s** (1.76–2.20× cold cached).

### Persistent Spin-Then-Park Parallel Pool & LLC-Aware Multi-Core Streaming (`src/parallel.rs`)

- Replaced per-call `std::thread::scope` OS thread creation with a zero-dependency `const`-initialized persistent worker pool (64-byte cache-line-padded `WorkerSlot`s, **ski-rental** spin-then-park waiting based on Karlin–Manasse–McGeoch–Sleator 1994, `SeqCst` park/unpark handshake immune to lost wakeups, `try_lock` contention/re-entrancy fallback, and panic-unwind `WaitGuard` lifetime safety).
- Lowered parallel thresholds to **128 KiB** (encode) / **192 KiB** (decode) and added **Little's Law** multi-core non-temporal streaming above LLC (`MAX_STREAM_WORKERS = 4`) so high-channel DDR5/EPYC systems saturate memory bandwidth across cores.
- Measured 3-run medians:
  - Intel i7-10700 (8C, `taskset -c 0-7`): encode **108.31 GB/s** (1 MiB, 6.20×) and **70.79 GB/s** (4 MiB, 4.28×); decode **79.68 GB/s** (512 KiB, 5.35×), **71.54 GB/s** (1 MiB, 4.65×), and **67.65 GB/s** (4 MiB, 4.46×).
  - AMD EPYC Zen 5 (4C, `taskset -c 0-3`): encode **252.52 GB/s** (1 MiB, 5.10× super-linear L2 residency) and **151.76 GB/s** (4 MiB, 3.49×); decode **240.43 GB/s** (1 MiB, 5.34×), **107.57 GB/s** (4 MiB, 2.68×), **74.66 GB/s** (16 MiB 4T NT64, 3.46×), and **52.75 GB/s** (32 MiB 4T NT64, 2.44×).

### AArch64 NEON, Scalar, Dispatch & New Public APIs

- **New zero-overhead public APIs** (`src/encode.rs`, `src/decode.rs`):
  - `Codec::encode_into_uninit` & `Codec::decode_into_uninit` (safe `&mut [MaybeUninit<u8>]` slice entry points with full short-path dispatch).
  - `pub unsafe fn Codec::encode_unchecked`, `encode_raw`, `decode_unchecked`, `decode_raw` (zero capacity-check / raw-pointer FFI entry points while preserving 100% strict RFC 4648 validation on decode).
- **AArch64 NEON (`src/neon.rs`)**: Rewrote `encode` (`vld3q_u8` + `vqtbl4q_u8` + `vst4q_u8`, 48 B → 64 B/iter) and `decode` (`vld4q_u8` + `vqtbl4q_u8`/`vqtbx4q_u8` 128-byte LUT + MSB error accumulation + `vst3q_u8`, 64 B → 48 B/iter, zero stack spill; Muła & Lemire, ACM TWEB 2018). Cross-compiled cleanly to `aarch64-apple-darwin` (not yet runtime-benchmarked on ARM64 silicon).
- **Scalar & Dispatch (`src/tables.rs`, `src/cpu.rs`)**: Added pre-shifted 4×256 `u32` decode tables with bit-31 error bit and 2× unrolled raw-pointer scalar encode/decode loops; replaced `x86_simd()` 5-way match with unchecked cached enum transmute and replaced `stream_floor()` `OnceLock` with lock-free `AtomicUsize`.
- **Verification**: All 56 unit/integration tests pass natively on Intel Comet Lake (i7-10700) and AMD EPYC Zen 5 (including Linux MMU `PROT_NONE` guard pages, exhaustive 0..64 byte NT peeling canaries, and all 6 new public APIs); `clippy -D warnings` and library builds verified on Linux x86-64, Windows x86-64 (`x86_64-pc-windows-gnu`), and `aarch64-apple-darwin`.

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
