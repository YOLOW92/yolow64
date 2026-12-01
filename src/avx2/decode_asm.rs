//! Hand-scheduled x86-64 System V AVX2 assembly kernels for Base64 decoding
//! and validation.
//!
//! # Mathematical & Microarchitectural Design
//!
//! On Intel Skylake / Comet Lake (and similar 1-shuffle-port AVX2 CPUs),
//! `vpshufb` executes exclusively on Port 5 (1 uop/cycle), while arithmetic /
//! compare / multiply-add instructions use Ports 0, 1, and 5 (3 uops/cycle total).
//!
//! The kernels here achieve 4.0 cycles/block Port-5 floor AND 12 vector ALU uops
//! via four combined techniques:
//!
//! 1. **De Morgan `vpandn` validation**:
//!    `bad = (~vpshufb(low_lut, c)) & vpshufb(high_lut, (c >> 4) & 0x0f)` is zero
//!    iff `c` is a valid alphabet byte across all `0..=255`.
//! 2. **Unsigned saturation clamp (`vpminub 63`)** for Standard Base64:
//!    maps `'/'` (`47 + 19 = 66`) -> `63` in one 1-cycle `p01` instruction.
//! 3. **Modulo-scheduled 2×2 ping-pong software pipelining** (Lam PLDI 1988;
//!    Rau MICRO 1994): preloading the next two 32-byte input blocks into the
//!    alternate register bank (`ymm2..3` / `ymm0..1`) *before* storing the
//!    current two decoded blocks eliminates 4K-aliasing store-to-load hazards.
//! 4. **Unified single-call decode + Bézout NT32 streaming**:
//!    `yolow64_decode_{std,url}_any` shares `ymm7..15` across the pipelined bulk
//!    loop, `<128B` remainder, and optional `=`/`==` padded XMM tail in one call.
//!    `yolow64_decode_{std,url}4_nt` packs 4×24B into 3 contiguous 32-byte
//!    `vmovntdq %ymm` stores (aligned for *any* output address via Bézout's
//!    identity `gcd(3, 32) = 1`, `3^-1 ≡ 11 (mod 32)`).

use super::decode::{STANDARD_MEMBERSHIP, URL_MEMBERSHIP};

const fn repeat16(bytes: [u8; 16]) -> [u8; 32] {
    let mut out = [0; 32];
    let mut i = 0;
    while i < 16 {
        out[i] = bytes[i];
        out[i + 16] = bytes[i];
        i += 1;
    }
    out
}

const fn repeat1(byte: u8) -> [u8; 32] {
    [byte; 32]
}

const HIGH_LUT_DM: [u8; 16] = [
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
];

/// Roll offsets indexed directly by `hi = (c >> 4) & 0x0f` for Standard Base64.
const ROLL_STD_MINUB: [u8; 16] = [
    0,
    0,
    19,
    4,
    (-65i8) as u8,
    (-65i8) as u8,
    (-71i8) as u8,
    (-71i8) as u8,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
];

/// Roll offsets indexed by `hi - (c > 94)` for URL-safe Base64.
const ROLL_URL_SPLIT: [u8; 16] = [
    0,
    0,
    17,
    4,
    (-65i8) as u8,
    (-65i8) as u8,
    (-32i8) as u8,
    (-71i8) as u8,
    (-71i8) as u8,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
];

/// Fixed-layout 32-byte-aligned constants for the 4-shuffle De Morgan AVX2
/// decode/validate loops and `vpermd + vpblendd` 32-byte NT32 packing.
#[repr(C, align(32))]
pub(super) struct DecodeAsmParams {
    mask0f: [u8; 32],   // offset 0
    low_lut: [u8; 32],  // offset 32
    high_lut: [u8; 32], // offset 64
    roll_lut: [u8; 32], // offset 96
    extra: [u8; 32],    // offset 128 (63 for std `vpminub`, 94 for url `vpcmpgtb`)
    pair: [u8; 32],     // offset 160
    quad: [u8; 32],     // offset 192
    pack: [u8; 32],     // offset 224
    perm0: [u32; 8],    // offset 256: B0 -> dwords 0..5
    perm1: [u32; 8],    // offset 288: B1 -> dwords 6..7 (lo8) and 0..3 (hi16)
    perm2: [u32; 8],    // offset 320: B2 -> dwords 4..7 (lo16) and 0..1 (hi8)
    perm3: [u32; 8],    // offset 352: B3 -> dwords 2..7
}

const fn make_params(low_lut: [u8; 16], roll_lut: [u8; 16], extra_byte: u8) -> DecodeAsmParams {
    let mut pair = [0u8; 32];
    let mut quad = [0u8; 32];
    let mut i = 0;
    while i < 16 {
        pair[i * 2] = 0x40;
        pair[i * 2 + 1] = 0x01;
        i += 1;
    }
    let mut i = 0;
    while i < 8 {
        quad[i * 4] = 0x00;
        quad[i * 4 + 1] = 0x10;
        quad[i * 4 + 2] = 0x01;
        quad[i * 4 + 3] = 0x00;
        i += 1;
    }
    DecodeAsmParams {
        mask0f: repeat1(0x0f),
        low_lut: repeat16(low_lut),
        high_lut: repeat16(HIGH_LUT_DM),
        roll_lut: repeat16(roll_lut),
        extra: repeat1(extra_byte),
        pair,
        quad,
        pack: repeat16([2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 128, 128, 128, 128]),
        perm0: [0, 1, 2, 4, 5, 6, 3, 7],
        perm1: [2, 4, 5, 6, 3, 7, 0, 1],
        perm2: [5, 6, 3, 7, 0, 1, 2, 4],
        perm3: [3, 7, 0, 1, 2, 4, 5, 6],
    }
}

pub(super) static STD_PARAMS: DecodeAsmParams =
    make_params(STANDARD_MEMBERSHIP, ROLL_STD_MINUB, 63);

pub(super) static URL_PARAMS: DecodeAsmParams = make_params(URL_MEMBERSHIP, ROLL_URL_SPLIT, 94);

unsafe extern "sysv64" {
    /// Unified cached Standard Base64 decoder (zero trailing spill).
    /// - `pad_mode == 0`: `len >= 32`, `len % 4 == 0`, writes `len / 4 * 3` bytes.
    /// - `pad_mode == 1`: `len >= 48`, `len % 4 == 0`, ends in `[^=]=`, writes `len / 4 * 3 - 1` bytes.
    /// - `pad_mode == 2`: `len >= 48`, `len % 4 == 0`, ends in `==`, writes `len / 4 * 3 - 2` bytes.
    ///
    /// Returns `usize::MAX` on success, `usize::MAX - 1` on invalid byte,
    /// or `usize::MAX - 2` on non-zero trailing padding bits.
    pub(super) fn yolow64_decode_std_any(
        src: *const u8,
        dst: *mut u8,
        len: usize,
        params: *const DecodeAsmParams,
        pad_mode: usize,
    ) -> usize;

    /// Unified cached URL-safe Base64 decoder (same contract as `yolow64_decode_std_any`).
    pub(super) fn yolow64_decode_url_any(
        src: *const u8,
        dst: *mut u8,
        len: usize,
        params: *const DecodeAsmParams,
        pad_mode: usize,
    ) -> usize;

    /// Non-temporal streaming Standard 4-block decoder (`dst` MUST be 32-byte aligned,
    /// writes strictly `groups * 96` bytes via 3×32B `vmovntdq %ymm`, ends with `sfence`).
    pub(super) fn yolow64_decode_std4_nt(
        src: *const u8,
        dst: *mut u8,
        groups: usize,
        params: *const DecodeAsmParams,
    ) -> usize;

    /// Non-temporal streaming URL-safe 4-block decoder (`dst` MUST be 32-byte aligned).
    pub(super) fn yolow64_decode_url4_nt(
        src: *const u8,
        dst: *mut u8,
        groups: usize,
        params: *const DecodeAsmParams,
    ) -> usize;

    /// Validate `groups * 128` Base64 bytes (Standard or URL-safe via `params`).
    /// Returns `usize::MAX` if all bytes are valid, `usize::MAX - 1` otherwise.
    pub(super) fn yolow64_validate4(
        src: *const u8,
        groups: usize,
        params: *const DecodeAsmParams,
    ) -> usize;

    /// Single-pass zero-copy MIME-76 Standard Base64 decoder.
    pub(super) fn yolow64_decode_mime76_std(
        src: *const u8,
        dst: *mut u8,
        max_lines: usize,
        params: *const DecodeAsmParams,
        crlf: usize,
    ) -> usize;

    /// Single-pass zero-copy MIME-76 URL-safe Base64 decoder.
    pub(super) fn yolow64_decode_mime76_url(
        src: *const u8,
        dst: *mut u8,
        max_lines: usize,
        params: *const DecodeAsmParams,
        crlf: usize,
    ) -> usize;

    /// Single-pass zero-copy PEM-64 Standard Base64 decoder (`64 chars + EOL` -> 48B/line).
    pub(super) fn yolow64_decode_pem64_std(
        src: *const u8,
        dst: *mut u8,
        max_lines: usize,
        params: *const DecodeAsmParams,
        crlf: usize,
    ) -> usize;

    /// Single-pass zero-copy PEM-64 URL-safe Base64 decoder.
    pub(super) fn yolow64_decode_pem64_url(
        src: *const u8,
        dst: *mut u8,
        max_lines: usize,
        params: *const DecodeAsmParams,
        crlf: usize,
    ) -> usize;
}

x86_global_asm!(
    r#"
    .macro LOAD_DEC_CONSTS
    vmovdqa        0(%rcx), %ymm7
    vmovdqa        32(%rcx), %ymm8
    vmovdqa        64(%rcx), %ymm9
    vmovdqa        96(%rcx), %ymm10
    vmovdqa        128(%rcx), %ymm11
    vmovdqa        160(%rcx), %ymm12
    vmovdqa        192(%rcx), %ymm13
    vmovdqa        224(%rcx), %ymm14
    vpxor          %ymm15, %ymm15, %ymm15
    .endm

    // Decode two Standard Base64 blocks already in (r0, r1) using scratch (s0, s1, t0, t1, t2).
    .macro STD_PAIR_COMPUTE r0, r1, s0, s1, t0, t1, t2
    vpshufb    %ymm\r0, %ymm8, %ymm\t0
    vpsrlw     $4, %ymm\r0, %ymm\s0
    vpsrlw     $4, %ymm\r1, %ymm\s1
    vpshufb    %ymm\r1, %ymm8, %ymm\t2
    vpand      %ymm7, %ymm\s0, %ymm\s0
    vpand      %ymm7, %ymm\s1, %ymm\s1
    vpshufb    %ymm\s0, %ymm9, %ymm\t1
    vpandn     %ymm\t1, %ymm\t0, %ymm\t0
    vpshufb    %ymm\s1, %ymm9, %ymm\t1
    vpaddusb   %ymm\t0, %ymm15, %ymm15
    vpandn     %ymm\t1, %ymm\t2, %ymm\t2
    vpshufb    %ymm\s0, %ymm10, %ymm\s0
    vpshufb    %ymm\s1, %ymm10, %ymm\s1
    vpaddusb   %ymm\t2, %ymm15, %ymm15
    vpaddb     %ymm\r0, %ymm\s0, %ymm\r0
    vpaddb     %ymm\r1, %ymm\s1, %ymm\r1
    vpminub    %ymm11, %ymm\r0, %ymm\r0
    vpminub    %ymm11, %ymm\r1, %ymm\r1
    vpmaddubsw %ymm12, %ymm\r0, %ymm\r0
    vpmaddubsw %ymm12, %ymm\r1, %ymm\r1
    vpmaddwd   %ymm13, %ymm\r0, %ymm\r0
    vpmaddwd   %ymm13, %ymm\r1, %ymm\r1
    vpshufb    %ymm14, %ymm\r0, %ymm\r0
    vpshufb    %ymm14, %ymm\r1, %ymm\r1
    .endm

    // Decode two URL-safe Base64 blocks already in (r0, r1) using scratch (s0, s1, t0, t1, t2).
    .macro URL_PAIR_COMPUTE r0, r1, s0, s1, t0, t1, t2
    vpshufb    %ymm\r0, %ymm8, %ymm\t0
    vpsrlw     $4, %ymm\r0, %ymm\s0
    vpsrlw     $4, %ymm\r1, %ymm\s1
    vpshufb    %ymm\r1, %ymm8, %ymm\t2
    vpand      %ymm7, %ymm\s0, %ymm\s0
    vpand      %ymm7, %ymm\s1, %ymm\s1
    vpshufb    %ymm\s0, %ymm9, %ymm\t1
    vpandn     %ymm\t1, %ymm\t0, %ymm\t0
    vpshufb    %ymm\s1, %ymm9, %ymm\t1
    vpaddusb   %ymm\t0, %ymm15, %ymm15
    vpandn     %ymm\t1, %ymm\t2, %ymm\t2
    vpcmpgtb   %ymm11, %ymm\r0, %ymm\t0
    vpcmpgtb   %ymm11, %ymm\r1, %ymm\t1
    vpaddusb   %ymm\t2, %ymm15, %ymm15
    vpsubb     %ymm\t0, %ymm\s0, %ymm\s0
    vpsubb     %ymm\t1, %ymm\s1, %ymm\s1
    vpshufb    %ymm\s0, %ymm10, %ymm\s0
    vpshufb    %ymm\s1, %ymm10, %ymm\s1
    vpaddb     %ymm\r0, %ymm\s0, %ymm\r0
    vpaddb     %ymm\r1, %ymm\s1, %ymm\r1
    vpmaddubsw %ymm12, %ymm\r0, %ymm\r0
    vpmaddubsw %ymm12, %ymm\r1, %ymm\r1
    vpmaddwd   %ymm13, %ymm\r0, %ymm\r0
    vpmaddwd   %ymm13, %ymm\r1, %ymm\r1
    vpshufb    %ymm14, %ymm\r0, %ymm\r0
    vpshufb    %ymm14, %ymm\r1, %ymm\r1
    .endm

    // Decode two Standard blocks into ymm0, ymm1 without clobbering ymm6 (for NT32 / MIME).
    .macro STD_PAIR_NO6 in_off0, in_off1
    vmovdqu    \in_off0(%rdi), %ymm0
    vmovdqu    \in_off1(%rdi), %ymm1
    vpshufb    %ymm0, %ymm8, %ymm4
    vpsrlw     $4, %ymm0, %ymm2
    vpsrlw     $4, %ymm1, %ymm3
    vpand      %ymm7, %ymm2, %ymm2
    vpand      %ymm7, %ymm3, %ymm3
    vpshufb    %ymm2, %ymm9, %ymm5
    vpandn     %ymm5, %ymm4, %ymm4
    vpaddusb   %ymm4, %ymm15, %ymm15
    vpshufb    %ymm1, %ymm8, %ymm4
    vpshufb    %ymm3, %ymm9, %ymm5
    vpandn     %ymm5, %ymm4, %ymm4
    vpshufb    %ymm2, %ymm10, %ymm2
    vpshufb    %ymm3, %ymm10, %ymm3
    vpaddusb   %ymm4, %ymm15, %ymm15
    vpaddb     %ymm0, %ymm2, %ymm0
    vpaddb     %ymm1, %ymm3, %ymm1
    vpminub    %ymm11, %ymm0, %ymm0
    vpminub    %ymm11, %ymm1, %ymm1
    vpmaddubsw %ymm12, %ymm0, %ymm0
    vpmaddubsw %ymm12, %ymm1, %ymm1
    vpmaddwd   %ymm13, %ymm0, %ymm0
    vpmaddwd   %ymm13, %ymm1, %ymm1
    vpshufb    %ymm14, %ymm0, %ymm0
    vpshufb    %ymm14, %ymm1, %ymm1
    .endm

    // Decode two URL-safe blocks into ymm0, ymm1 without clobbering ymm6 (for NT32 / MIME).
    .macro URL_PAIR_NO6 in_off0, in_off1
    vmovdqu    \in_off0(%rdi), %ymm0
    vmovdqu    \in_off1(%rdi), %ymm1
    vpshufb    %ymm0, %ymm8, %ymm4
    vpsrlw     $4, %ymm0, %ymm2
    vpsrlw     $4, %ymm1, %ymm3
    vpand      %ymm7, %ymm2, %ymm2
    vpand      %ymm7, %ymm3, %ymm3
    vpshufb    %ymm2, %ymm9, %ymm5
    vpandn     %ymm5, %ymm4, %ymm4
    vpaddusb   %ymm4, %ymm15, %ymm15
    vpshufb    %ymm1, %ymm8, %ymm4
    vpshufb    %ymm3, %ymm9, %ymm5
    vpandn     %ymm5, %ymm4, %ymm4
    vpaddusb   %ymm4, %ymm15, %ymm15
    vpcmpgtb   %ymm11, %ymm0, %ymm4
    vpcmpgtb   %ymm11, %ymm1, %ymm5
    vpsubb     %ymm4, %ymm2, %ymm2
    vpsubb     %ymm5, %ymm3, %ymm3
    vpshufb    %ymm2, %ymm10, %ymm2
    vpshufb    %ymm3, %ymm10, %ymm3
    vpaddb     %ymm0, %ymm2, %ymm0
    vpaddb     %ymm1, %ymm3, %ymm1
    vpmaddubsw %ymm12, %ymm0, %ymm0
    vpmaddubsw %ymm12, %ymm1, %ymm1
    vpmaddwd   %ymm13, %ymm0, %ymm0
    vpmaddwd   %ymm13, %ymm1, %ymm1
    vpshufb    %ymm14, %ymm0, %ymm0
    vpshufb    %ymm14, %ymm1, %ymm1
    .endm

    // Decode one 32-byte Standard block in ymm0 (in-place).
    .macro STD_ONE_YMM0
    vpshufb    %ymm0, %ymm8, %ymm4
    vpsrlw     $4, %ymm0, %ymm2
    vpand      %ymm7, %ymm2, %ymm2
    vpshufb    %ymm2, %ymm9, %ymm5
    vpandn     %ymm5, %ymm4, %ymm4
    vpaddusb   %ymm4, %ymm15, %ymm15
    vpshufb    %ymm2, %ymm10, %ymm2
    vpaddb     %ymm0, %ymm2, %ymm0
    vpminub    %ymm11, %ymm0, %ymm0
    vpmaddubsw %ymm12, %ymm0, %ymm0
    vpmaddwd   %ymm13, %ymm0, %ymm0
    vpshufb    %ymm14, %ymm0, %ymm0
    .endm

    // Decode one 32-byte URL-safe block in ymm0 (in-place).
    .macro URL_ONE_YMM0
    vpshufb    %ymm0, %ymm8, %ymm4
    vpsrlw     $4, %ymm0, %ymm2
    vpand      %ymm7, %ymm2, %ymm2
    vpshufb    %ymm2, %ymm9, %ymm5
    vpandn     %ymm5, %ymm4, %ymm4
    vpaddusb   %ymm4, %ymm15, %ymm15
    vpcmpgtb   %ymm11, %ymm0, %ymm4
    vpsubb     %ymm4, %ymm2, %ymm2
    vpshufb    %ymm2, %ymm10, %ymm2
    vpaddb     %ymm0, %ymm2, %ymm0
    vpmaddubsw %ymm12, %ymm0, %ymm0
    vpmaddwd   %ymm13, %ymm0, %ymm0
    vpshufb    %ymm14, %ymm0, %ymm0
    .endm

    // Decode one 16-byte Standard block in xmm0 (preserves upper lane of ymm15!).
    .macro STD_ONE_XMM0
    vpshufb    %xmm0, %xmm8, %xmm4
    vpsrlw     $4, %xmm0, %xmm2
    vpand      %xmm7, %xmm2, %xmm2
    vpshufb    %xmm2, %xmm9, %xmm5
    vpandn     %xmm5, %xmm4, %xmm4
    vpaddusb   %ymm4, %ymm15, %ymm15
    vpshufb    %xmm2, %xmm10, %xmm2
    vpaddb     %xmm0, %xmm2, %xmm0
    vpminub    %xmm11, %xmm0, %xmm0
    vpmaddubsw %xmm12, %xmm0, %xmm0
    vpmaddwd   %xmm13, %xmm0, %xmm0
    vpshufb    %xmm14, %xmm0, %xmm0
    .endm

    // Decode one 16-byte URL-safe block in xmm0 (preserves upper lane of ymm15!).
    .macro URL_ONE_XMM0
    vpshufb    %xmm0, %xmm8, %xmm4
    vpsrlw     $4, %xmm0, %xmm2
    vpand      %xmm7, %xmm2, %xmm2
    vpshufb    %xmm2, %xmm9, %xmm5
    vpandn     %xmm5, %xmm4, %xmm4
    vpaddusb   %ymm4, %ymm15, %ymm15
    vpcmpgtb   %xmm11, %xmm0, %xmm4
    vpsubb     %xmm4, %xmm2, %xmm2
    vpshufb    %xmm2, %xmm10, %xmm2
    vpaddb     %xmm0, %xmm2, %xmm0
    vpmaddubsw %xmm12, %xmm0, %xmm0
    vpmaddwd   %xmm13, %xmm0, %xmm0
    vpshufb    %xmm14, %xmm0, %xmm0
    .endm

    // Store two packed 24-byte blocks (48 bytes total, 4-byte spill at +48..+52).
    .macro STORE_PAIR_SPILL reg0, reg1, out0, out1, out2, out3
    vmovdqu      %xmm\reg0, \out0(%rsi)
    vextracti128 $1, %ymm\reg0, \out1(%rsi)
    vmovdqu      %xmm\reg1, \out2(%rsi)
    vextracti128 $1, %ymm\reg1, \out3(%rsi)
    .endm

    // Store two packed 24-byte blocks strictly inside 48 bytes (zero spill).
    .macro STORE_PAIR_EXACT reg0, reg1, tmp, out0, out1, out2, out3, out4
    vmovdqu      %xmm\reg0, \out0(%rsi)
    vextracti128 $1, %ymm\reg0, \out1(%rsi)
    vmovdqu      %xmm\reg1, \out2(%rsi)
    vextracti128 $1, %ymm\reg1, %xmm\tmp
    vmovq        %xmm\tmp, \out3(%rsi)
    vpextrd      $2, %xmm\tmp, \out4(%rsi)
    .endm

    // Store one packed 24-byte block in ymm0 (4-byte spill at +24..+28).
    .macro STORE_ONE_SPILL out0, out1
    vmovdqu      %xmm0, \out0(%rsi)
    vextracti128 $1, %ymm0, \out1(%rsi)
    .endm

    // Store one packed 24-byte block in ymm0 strictly inside 24 bytes (zero spill).
    .macro STORE_ONE_EXACT out0, out1, out2
    vmovdqu      %xmm0, \out0(%rsi)
    vextracti128 $1, %ymm0, %xmm1
    vmovq        %xmm1, \out1(%rsi)
    vpextrd      $2, %xmm1, \out2(%rsi)
    .endm

    // Modulo-scheduled 2x2 ping-pong group (128B in -> 96B out, spill safe).
    // Invariant: ymm0, ymm1 hold raw input [0..64) on entry and next [128..192) on exit.
    .macro STD_SWPIPE_GROUP
    STD_PAIR_COMPUTE 0, 1, 2, 3, 4, 5, 6
    vmovdqu      64(%rdi), %ymm2
    vmovdqu      96(%rdi), %ymm3
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    STD_PAIR_COMPUTE 2, 3, 0, 1, 4, 5, 6
    vmovdqu      128(%rdi), %ymm0
    vmovdqu      160(%rdi), %ymm1
    STORE_PAIR_SPILL 2, 3, 48, 60, 72, 84
    .endm

    .macro URL_SWPIPE_GROUP
    URL_PAIR_COMPUTE 0, 1, 2, 3, 4, 5, 6
    vmovdqu      64(%rdi), %ymm2
    vmovdqu      96(%rdi), %ymm3
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    URL_PAIR_COMPUTE 2, 3, 0, 1, 4, 5, 6
    vmovdqu      128(%rdi), %ymm0
    vmovdqu      160(%rdi), %ymm1
    STORE_PAIR_SPILL 2, 3, 48, 60, 72, 84
    .endm

    // Pack Pair 0 (B0 in ymm0, B1 in ymm1) -> 32B aligned vmovntdq at 0(%rsi)
    // using only 2 Port-5 `vpermd` + 1 p015 `vpblendd`, keeping B1[8..24] in ymm6.
    .macro STORE_PAIR0_NT32
    vmovdqa      256(%rcx), %ymm2
    vmovdqa      288(%rcx), %ymm3
    vpermd       %ymm0, %ymm2, %ymm0
    vpermd       %ymm1, %ymm3, %ymm6
    vpblendd     $0xc0, %ymm6, %ymm0, %ymm0
    vmovntdq     %ymm0, 0(%rsi)
    .endm

    // Pack Pair 1 (B2 in ymm0, B3 in ymm1) with ymm6 -> two 32B aligned
    // vmovntdq stores at 32(%rsi) and 64(%rsi) using 2 `vpermd` + 2 `vpblendd`.
    .macro STORE_PAIR1_NT32
    vmovdqa      320(%rcx), %ymm2
    vmovdqa      352(%rcx), %ymm3
    vpermd       %ymm0, %ymm2, %ymm0
    vpermd       %ymm1, %ymm3, %ymm1
    vpblendd     $0xf0, %ymm0, %ymm6, %ymm6
    vpblendd     $0xfc, %ymm1, %ymm0, %ymm0
    vmovntdq     %ymm6, 32(%rsi)
    vmovntdq     %ymm0, 64(%rsi)
    .endm

    // =========================================================================
    // Unified Cached Standard Base64 Decoder (2x2 swpipe + rem + padded tail)
    // Args: rdi = src, rsi = dst, rdx = len, rcx = params, r8 = pad_mode (0/1/2)
    // Returns: -1 = ok, -2 = invalid byte, -3 = invalid trailing padding bits
    // =========================================================================
    YOLOW_FN yolow64_decode_std_any
    LOAD_DEC_CONSTS
    // If pad_mode != 0, reserve final 16 bytes for the patched XMM tail.
    test %r8, %r8
    jz .Ldsa_body
    sub $16, %rdx
.Ldsa_body:
    mov %rdx, %r9
    shr $7, %r9                          // r9 = groups = body_len / 128
    and $127, %rdx                       // rdx = rem = body_len % 128 (0..124, mult of 4)
    test %r9, %r9
    jz .Ldsa_rem32

    // Enter modulo-scheduled 2x2 ping-pong loop: preload first pair [0..64).
    vmovdqu 0(%rdi), %ymm0
    vmovdqu 32(%rdi), %ymm1
    dec %r9
    jz .Ldsa_drain_last
    cmp $96, %r9
    jbe .Ldsa_loop
    sub $9, %r9
    .p2align 5
.Ldsa_pf_loop:
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    STD_SWPIPE_GROUP
    add $128, %rdi
    add $96, %rsi
    dec %r9
    jnz .Ldsa_pf_loop
    mov $9, %r9
    .p2align 5
.Ldsa_loop:
    STD_SWPIPE_GROUP
    add $128, %rdi
    add $96, %rsi
    dec %r9
    jnz .Ldsa_loop

.Ldsa_drain_last:
    STD_PAIR_COMPUTE 0, 1, 2, 3, 4, 5, 6
    vmovdqu 64(%rdi), %ymm2
    vmovdqu 96(%rdi), %ymm3
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    STD_PAIR_COMPUTE 2, 3, 0, 1, 4, 5, 6
    // Spill on the final 128B group is safe iff >= 4 output bytes follow
    // (pad_mode != 0 guarantees >= 10B; pad_mode == 0 needs rem >= 8 => >= 6B).
    test %r8, %r8
    jnz .Ldsa_last_spill
    cmp $8, %rdx
    jae .Ldsa_last_spill
    STORE_PAIR_EXACT 2, 3, 0, 48, 60, 72, 84, 92
    add $128, %rdi
    add $96, %rsi
    jmp .Ldsa_rem32
.Ldsa_last_spill:
    STORE_PAIR_SPILL 2, 3, 48, 60, 72, 84
    add $128, %rdi
    add $96, %rsi

.Ldsa_rem32:
    cmp $32, %rdx
    jb .Ldsa_overlap
.Ldsa_rem32_loop:
    vmovdqu 0(%rdi), %ymm0
    STD_ONE_YMM0
    test %r8, %r8
    jnz .Ldsa_r32_spill
    cmp $40, %rdx
    jae .Ldsa_r32_spill
    STORE_ONE_EXACT 0, 12, 20
    jmp .Ldsa_r32_next
.Ldsa_r32_spill:
    STORE_ONE_SPILL 0, 12
.Ldsa_r32_next:
    add $32, %rdi
    add $24, %rsi
    sub $32, %rdx
    cmp $32, %rdx
    jae .Ldsa_rem32_loop

.Ldsa_overlap:
    test %rdx, %rdx
    jz .Ldsa_pad_check
    add %rdx, %rdi
    mov %rdx, %rax
    shr $2, %rax
    lea (%rax, %rax, 2), %rax
    add %rax, %rsi
    vmovdqu -32(%rdi), %ymm0
    STD_ONE_YMM0
    test %r8, %r8
    jnz .Ldsa_ov_spill
    STORE_ONE_EXACT -24, -12, -4
    jmp .Ldsa_check
.Ldsa_ov_spill:
    STORE_ONE_SPILL -24, -12

.Ldsa_pad_check:
    test %r8, %r8
    jz .Ldsa_check
    vmovdqu 0(%rdi), %xmm0
    cmp $1, %r8
    jne .Ldsa_pad2
    mov $0x41, %eax
    vpinsrb $15, %eax, %xmm0, %xmm0
    STD_ONE_XMM0
    vptest %ymm15, %ymm15
    jnz .Ldsa_err
    vpextrb $11, %xmm0, %eax
    test %eax, %eax
    jnz .Ldsa_err_pad
    vmovq %xmm0, 0(%rsi)
    vpsrldq $7, %xmm0, %xmm1
    vmovd %xmm1, 7(%rsi)
    mov $-1, %rax
    vzeroupper
    ret
.Ldsa_pad2:
    mov $0x4141, %eax
    vpinsrw $7, %eax, %xmm0, %xmm0
    STD_ONE_XMM0
    vptest %ymm15, %ymm15
    jnz .Ldsa_err
    vpextrb $10, %xmm0, %eax
    test %eax, %eax
    jnz .Ldsa_err_pad
    vmovq %xmm0, 0(%rsi)
    vpextrw $4, %xmm0, 8(%rsi)
    mov $-1, %rax
    vzeroupper
    ret

.Ldsa_check:
    vptest %ymm15, %ymm15
    jnz .Ldsa_err
    mov $-1, %rax
    vzeroupper
    ret
.Ldsa_err:
    mov $-2, %rax
    vzeroupper
    ret
.Ldsa_err_pad:
    mov $-3, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_decode_std_any

    // =========================================================================
    // Unified Cached URL-safe Base64 Decoder (2x2 swpipe + rem + padded tail)
    // =========================================================================
    YOLOW_FN yolow64_decode_url_any
    LOAD_DEC_CONSTS
    test %r8, %r8
    jz .Ldua_body
    sub $16, %rdx
.Ldua_body:
    mov %rdx, %r9
    shr $7, %r9
    and $127, %rdx
    test %r9, %r9
    jz .Ldua_rem32

    vmovdqu 0(%rdi), %ymm0
    vmovdqu 32(%rdi), %ymm1
    dec %r9
    jz .Ldua_drain_last
    cmp $96, %r9
    jbe .Ldua_loop
    sub $9, %r9
    .p2align 5
.Ldua_pf_loop:
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    URL_SWPIPE_GROUP
    add $128, %rdi
    add $96, %rsi
    dec %r9
    jnz .Ldua_pf_loop
    mov $9, %r9
    .p2align 5
.Ldua_loop:
    URL_SWPIPE_GROUP
    add $128, %rdi
    add $96, %rsi
    dec %r9
    jnz .Ldua_loop

.Ldua_drain_last:
    URL_PAIR_COMPUTE 0, 1, 2, 3, 4, 5, 6
    vmovdqu 64(%rdi), %ymm2
    vmovdqu 96(%rdi), %ymm3
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    URL_PAIR_COMPUTE 2, 3, 0, 1, 4, 5, 6
    test %r8, %r8
    jnz .Ldua_last_spill
    cmp $8, %rdx
    jae .Ldua_last_spill
    STORE_PAIR_EXACT 2, 3, 0, 48, 60, 72, 84, 92
    add $128, %rdi
    add $96, %rsi
    jmp .Ldua_rem32
.Ldua_last_spill:
    STORE_PAIR_SPILL 2, 3, 48, 60, 72, 84
    add $128, %rdi
    add $96, %rsi

.Ldua_rem32:
    cmp $32, %rdx
    jb .Ldua_overlap
.Ldua_rem32_loop:
    vmovdqu 0(%rdi), %ymm0
    URL_ONE_YMM0
    test %r8, %r8
    jnz .Ldua_r32_spill
    cmp $40, %rdx
    jae .Ldua_r32_spill
    STORE_ONE_EXACT 0, 12, 20
    jmp .Ldua_r32_next
.Ldua_r32_spill:
    STORE_ONE_SPILL 0, 12
.Ldua_r32_next:
    add $32, %rdi
    add $24, %rsi
    sub $32, %rdx
    cmp $32, %rdx
    jae .Ldua_rem32_loop

.Ldua_overlap:
    test %rdx, %rdx
    jz .Ldua_pad_check
    add %rdx, %rdi
    mov %rdx, %rax
    shr $2, %rax
    lea (%rax, %rax, 2), %rax
    add %rax, %rsi
    vmovdqu -32(%rdi), %ymm0
    URL_ONE_YMM0
    test %r8, %r8
    jnz .Ldua_ov_spill
    STORE_ONE_EXACT -24, -12, -4
    jmp .Ldua_check
.Ldua_ov_spill:
    STORE_ONE_SPILL -24, -12

.Ldua_pad_check:
    test %r8, %r8
    jz .Ldua_check
    vmovdqu 0(%rdi), %xmm0
    cmp $1, %r8
    jne .Ldua_pad2
    mov $0x41, %eax
    vpinsrb $15, %eax, %xmm0, %xmm0
    URL_ONE_XMM0
    vptest %ymm15, %ymm15
    jnz .Ldua_err
    vpextrb $11, %xmm0, %eax
    test %eax, %eax
    jnz .Ldua_err_pad
    vmovq %xmm0, 0(%rsi)
    vpsrldq $7, %xmm0, %xmm1
    vmovd %xmm1, 7(%rsi)
    mov $-1, %rax
    vzeroupper
    ret
.Ldua_pad2:
    mov $0x4141, %eax
    vpinsrw $7, %eax, %xmm0, %xmm0
    URL_ONE_XMM0
    vptest %ymm15, %ymm15
    jnz .Ldua_err
    vpextrb $10, %xmm0, %eax
    test %eax, %eax
    jnz .Ldua_err_pad
    vmovq %xmm0, 0(%rsi)
    vpextrw $4, %xmm0, 8(%rsi)
    mov $-1, %rax
    vzeroupper
    ret

.Ldua_check:
    vptest %ymm15, %ymm15
    jnz .Ldua_err
    mov $-1, %rax
    vzeroupper
    ret
.Ldua_err:
    mov $-2, %rax
    vzeroupper
    ret
.Ldua_err_pad:
    mov $-3, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_decode_url_any

    // =========================================================================
    // Standard Base64 — non-temporal streaming 4-block loop (32B aligned, 3x32B NT)
    // =========================================================================
    YOLOW_FN yolow64_decode_std4_nt
    test %rdx, %rdx
    jz .Ldsnt_done
    LOAD_DEC_CONSTS
    cmp $34, %rdx
    jbe .Ldsnt_loop_nopf
    sub $34, %rdx
    .p2align 5
.Ldsnt_loop_pf:
    prefetcht0 4096(%rdi)
    prefetcht0 4160(%rdi)
    STD_PAIR_NO6 0, 32
    STORE_PAIR0_NT32
    STD_PAIR_NO6 64, 96
    STORE_PAIR1_NT32
    add $128, %rdi
    add $96, %rsi
    dec %rdx
    jnz .Ldsnt_loop_pf
    mov $34, %rdx
    .p2align 5
.Ldsnt_loop_nopf:
    STD_PAIR_NO6 0, 32
    STORE_PAIR0_NT32
    STD_PAIR_NO6 64, 96
    STORE_PAIR1_NT32
    add $128, %rdi
    add $96, %rsi
    dec %rdx
    jnz .Ldsnt_loop_nopf
    sfence
    vptest %ymm15, %ymm15
    jnz .Ldsnt_err
.Ldsnt_done:
    mov $-1, %rax
    vzeroupper
    ret
.Ldsnt_err:
    mov $-2, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_decode_std4_nt

    // =========================================================================
    // URL-safe Base64 — non-temporal streaming 4-block loop (32B aligned, 3x32B NT)
    // =========================================================================
    YOLOW_FN yolow64_decode_url4_nt
    test %rdx, %rdx
    jz .Ldunt_done
    LOAD_DEC_CONSTS
    cmp $34, %rdx
    jbe .Ldunt_loop_nopf
    sub $34, %rdx
    .p2align 5
.Ldunt_loop_pf:
    prefetcht0 4096(%rdi)
    prefetcht0 4160(%rdi)
    URL_PAIR_NO6 0, 32
    STORE_PAIR0_NT32
    URL_PAIR_NO6 64, 96
    STORE_PAIR1_NT32
    add $128, %rdi
    add $96, %rsi
    dec %rdx
    jnz .Ldunt_loop_pf
    mov $34, %rdx
    .p2align 5
.Ldunt_loop_nopf:
    URL_PAIR_NO6 0, 32
    STORE_PAIR0_NT32
    URL_PAIR_NO6 64, 96
    STORE_PAIR1_NT32
    add $128, %rdi
    add $96, %rsi
    dec %rdx
    jnz .Ldunt_loop_nopf
    sfence
    vptest %ymm15, %ymm15
    jnz .Ldunt_err
.Ldunt_done:
    mov $-1, %rax
    vzeroupper
    ret
.Ldunt_err:
    mov $-2, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_decode_url4_nt

    // =========================================================================
    // Pure AVX2 Validation — 6 vector ALU uops / 2 vpshufb per 32-byte block
    // =========================================================================
    YOLOW_FN yolow64_validate4
    test %rsi, %rsi
    jz .Lv_done
    vmovdqa        0(%rdx), %ymm7
    vmovdqa        32(%rdx), %ymm8
    vmovdqa        64(%rdx), %ymm9
    vpxor          %ymm15, %ymm15, %ymm15
    cmp $96, %rsi
    jbe .Lv_loop_nopf
    sub $9, %rsi
    .p2align 5
.Lv_loop_pf:
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    vmovdqu    0(%rdi), %ymm0
    vmovdqu    32(%rdi), %ymm1
    vpshufb    %ymm0, %ymm8, %ymm4
    vpsrlw     $4, %ymm0, %ymm2
    vpsrlw     $4, %ymm1, %ymm3
    vpshufb    %ymm1, %ymm8, %ymm6
    vpand      %ymm7, %ymm2, %ymm2
    vpand      %ymm7, %ymm3, %ymm3
    vpshufb    %ymm2, %ymm9, %ymm5
    vpshufb    %ymm3, %ymm9, %ymm2
    vpandn     %ymm5, %ymm4, %ymm4
    vpandn     %ymm2, %ymm6, %ymm6
    vpor       %ymm4, %ymm15, %ymm15
    vpor       %ymm6, %ymm15, %ymm15

    vmovdqu    64(%rdi), %ymm0
    vmovdqu    96(%rdi), %ymm1
    vpshufb    %ymm0, %ymm8, %ymm4
    vpsrlw     $4, %ymm0, %ymm2
    vpsrlw     $4, %ymm1, %ymm3
    vpshufb    %ymm1, %ymm8, %ymm6
    vpand      %ymm7, %ymm2, %ymm2
    vpand      %ymm7, %ymm3, %ymm3
    vpshufb    %ymm2, %ymm9, %ymm5
    vpshufb    %ymm3, %ymm9, %ymm2
    vpandn     %ymm5, %ymm4, %ymm4
    vpandn     %ymm2, %ymm6, %ymm6
    vpor       %ymm4, %ymm15, %ymm15
    vpor       %ymm6, %ymm15, %ymm15

    add $128, %rdi
    dec %rsi
    jnz .Lv_loop_pf
    mov $9, %rsi
    .p2align 5
.Lv_loop_nopf:
    vmovdqu    0(%rdi), %ymm0
    vmovdqu    32(%rdi), %ymm1
    vpshufb    %ymm0, %ymm8, %ymm4
    vpsrlw     $4, %ymm0, %ymm2
    vpsrlw     $4, %ymm1, %ymm3
    vpshufb    %ymm1, %ymm8, %ymm6
    vpand      %ymm7, %ymm2, %ymm2
    vpand      %ymm7, %ymm3, %ymm3
    vpshufb    %ymm2, %ymm9, %ymm5
    vpshufb    %ymm3, %ymm9, %ymm2
    vpandn     %ymm5, %ymm4, %ymm4
    vpandn     %ymm2, %ymm6, %ymm6
    vpor       %ymm4, %ymm15, %ymm15
    vpor       %ymm6, %ymm15, %ymm15

    vmovdqu    64(%rdi), %ymm0
    vmovdqu    96(%rdi), %ymm1
    vpshufb    %ymm0, %ymm8, %ymm4
    vpsrlw     $4, %ymm0, %ymm2
    vpsrlw     $4, %ymm1, %ymm3
    vpshufb    %ymm1, %ymm8, %ymm6
    vpand      %ymm7, %ymm2, %ymm2
    vpand      %ymm7, %ymm3, %ymm3
    vpshufb    %ymm2, %ymm9, %ymm5
    vpshufb    %ymm3, %ymm9, %ymm2
    vpandn     %ymm5, %ymm4, %ymm4
    vpandn     %ymm2, %ymm6, %ymm6
    vpor       %ymm4, %ymm15, %ymm15
    vpor       %ymm6, %ymm15, %ymm15

    add $128, %rdi
    dec %rsi
    jnz .Lv_loop_nopf
    vptest %ymm15, %ymm15
    jnz .Lv_err
.Lv_done:
    mov $-1, %rax
    vzeroupper
    ret
.Lv_err:
    mov $-2, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_validate4

    // =========================================================================
    // MIME-76 & PEM-64 helpers:
    // Reorder Line 0 fused tail (`vmovdqu %xmm0, 45(%rsi)`) BEFORE Line 1 head
    // store (`57(%rsi)`), saving Port-5 `vpextrd` + 1 store per 2 lines while
    // maintaining zero spill past byte 114!
    // =========================================================================
    .macro MIME76_STD_2LINES stride
    STD_PAIR_NO6 0, 32
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    vmovdqu      60(%rdi), %xmm0
    vinserti128  $1, (\stride + 60)(%rdi), %ymm0, %ymm0
    STD_ONE_YMM0
    vmovdqu      %xmm0, 45(%rsi)         // writes 45..61; spill 57..61 overwritten below!
    vextracti128 $1, %ymm0, %xmm6        // preserved across STD_PAIR_NO6!
    STD_PAIR_NO6 \stride, (\stride + 32)
    STORE_PAIR_SPILL 0, 1, 57, 69, 81, 93
    vmovq        %xmm6, 102(%rsi)
    vpextrd      $2, %xmm6, 110(%rsi)
    .endm

    .macro MIME76_URL_2LINES stride
    URL_PAIR_NO6 0, 32
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    vmovdqu      60(%rdi), %xmm0
    vinserti128  $1, (\stride + 60)(%rdi), %ymm0, %ymm0
    URL_ONE_YMM0
    vmovdqu      %xmm0, 45(%rsi)
    vextracti128 $1, %ymm0, %xmm6
    URL_PAIR_NO6 \stride, (\stride + 32)
    STORE_PAIR_SPILL 0, 1, 57, 69, 81, 93
    vmovq        %xmm6, 102(%rsi)
    vpextrd      $2, %xmm6, 110(%rsi)
    .endm

    .macro MIME76_STD_1LINE
    STD_PAIR_NO6 0, 32
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    vmovdqu      60(%rdi), %xmm0
    STD_ONE_XMM0
    vmovq        %xmm0, 45(%rsi)
    vpextrd      $2, %xmm0, 53(%rsi)
    .endm

    .macro MIME76_URL_1LINE
    URL_PAIR_NO6 0, 32
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    vmovdqu      60(%rdi), %xmm0
    URL_ONE_XMM0
    vmovq        %xmm0, 45(%rsi)
    vpextrd      $2, %xmm0, 53(%rsi)
    .endm

    // =========================================================================
    // Single-pass zero-copy MIME-76 Standard decoder (76 chars + CRLF/LF -> 57B)
    // =========================================================================
    YOLOW_FN yolow64_decode_mime76_std
    xor %r9, %r9
    test %rdx, %rdx
    jz .Lm76s_ret
    LOAD_DEC_CONSTS
    test %r8, %r8
    jz .Lm76s_lf_check

    // --- CRLF (stride 78) ---
    cmp $2, %rdx
    jb .Lm76s_crlf_1
    cmp $256, %rdx
    jbe .Lm76s_crlf_2_nopf
    .p2align 5
.Lm76s_crlf_2_pf:
    cmpw $0x0a0d, 76(%rdi)
    jne .Lm76s_done
    cmpw $0x0a0d, 154(%rdi)
    jne .Lm76s_crlf_1
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    prefetcht0 1152(%rdi)
    MIME76_STD_2LINES 78
    add $156, %rdi
    add $114, %rsi
    add $2, %r9
    sub $2, %rdx
    cmp $20, %rdx
    ja .Lm76s_crlf_2_pf
    cmp $2, %rdx
    jb .Lm76s_crlf_1_check
    .p2align 5
.Lm76s_crlf_2_nopf:
    cmpw $0x0a0d, 76(%rdi)
    jne .Lm76s_done
    cmpw $0x0a0d, 154(%rdi)
    jne .Lm76s_crlf_1
    MIME76_STD_2LINES 78
    add $156, %rdi
    add $114, %rsi
    add $2, %r9
    sub $2, %rdx
    cmp $2, %rdx
    jae .Lm76s_crlf_2_nopf
.Lm76s_crlf_1_check:
    test %rdx, %rdx
    jz .Lm76s_done
.Lm76s_crlf_1:
    cmpw $0x0a0d, 76(%rdi)
    jne .Lm76s_done
    MIME76_STD_1LINE
    add $78, %rdi
    add $57, %rsi
    inc %r9
    dec %rdx
    jnz .Lm76s_crlf_1
    jmp .Lm76s_done

    // --- LF (stride 77) ---
.Lm76s_lf_check:
    cmp $2, %rdx
    jb .Lm76s_lf_1
    cmp $256, %rdx
    jbe .Lm76s_lf_2_nopf
    .p2align 5
.Lm76s_lf_2_pf:
    cmpb $0x0a, 76(%rdi)
    jne .Lm76s_done
    cmpb $0x0a, 153(%rdi)
    jne .Lm76s_lf_1
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    prefetcht0 1152(%rdi)
    MIME76_STD_2LINES 77
    add $154, %rdi
    add $114, %rsi
    add $2, %r9
    sub $2, %rdx
    cmp $20, %rdx
    ja .Lm76s_lf_2_pf
    cmp $2, %rdx
    jb .Lm76s_lf_1_check
    .p2align 5
.Lm76s_lf_2_nopf:
    cmpb $0x0a, 76(%rdi)
    jne .Lm76s_done
    cmpb $0x0a, 153(%rdi)
    jne .Lm76s_lf_1
    MIME76_STD_2LINES 77
    add $154, %rdi
    add $114, %rsi
    add $2, %r9
    sub $2, %rdx
    cmp $2, %rdx
    jae .Lm76s_lf_2_nopf
.Lm76s_lf_1_check:
    test %rdx, %rdx
    jz .Lm76s_done
.Lm76s_lf_1:
    cmpb $0x0a, 76(%rdi)
    jne .Lm76s_done
    MIME76_STD_1LINE
    add $77, %rdi
    add $57, %rsi
    inc %r9
    dec %rdx
    jnz .Lm76s_lf_1

.Lm76s_done:
    vptest %ymm15, %ymm15
    jnz .Lm76s_err
.Lm76s_ret:
    mov %r9, %rax
    vzeroupper
    ret
.Lm76s_err:
    mov $-1, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_decode_mime76_std

    // =========================================================================
    // Single-pass zero-copy MIME-76 URL-safe decoder (2-line fused-tail pairing)
    // =========================================================================
    YOLOW_FN yolow64_decode_mime76_url
    xor %r9, %r9
    test %rdx, %rdx
    jz .Lm76u_ret
    LOAD_DEC_CONSTS
    test %r8, %r8
    jz .Lm76u_lf_check

    cmp $2, %rdx
    jb .Lm76u_crlf_1
    cmp $256, %rdx
    jbe .Lm76u_crlf_2_nopf
    .p2align 5
.Lm76u_crlf_2_pf:
    cmpw $0x0a0d, 76(%rdi)
    jne .Lm76u_done
    cmpw $0x0a0d, 154(%rdi)
    jne .Lm76u_crlf_1
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    prefetcht0 1152(%rdi)
    MIME76_URL_2LINES 78
    add $156, %rdi
    add $114, %rsi
    add $2, %r9
    sub $2, %rdx
    cmp $20, %rdx
    ja .Lm76u_crlf_2_pf
    cmp $2, %rdx
    jb .Lm76u_crlf_1_check
    .p2align 5
.Lm76u_crlf_2_nopf:
    cmpw $0x0a0d, 76(%rdi)
    jne .Lm76u_done
    cmpw $0x0a0d, 154(%rdi)
    jne .Lm76u_crlf_1
    MIME76_URL_2LINES 78
    add $156, %rdi
    add $114, %rsi
    add $2, %r9
    sub $2, %rdx
    cmp $2, %rdx
    jae .Lm76u_crlf_2_nopf
.Lm76u_crlf_1_check:
    test %rdx, %rdx
    jz .Lm76u_done
.Lm76u_crlf_1:
    cmpw $0x0a0d, 76(%rdi)
    jne .Lm76u_done
    MIME76_URL_1LINE
    add $78, %rdi
    add $57, %rsi
    inc %r9
    dec %rdx
    jnz .Lm76u_crlf_1
    jmp .Lm76u_done

.Lm76u_lf_check:
    cmp $2, %rdx
    jb .Lm76u_lf_1
    cmp $256, %rdx
    jbe .Lm76u_lf_2_nopf
    .p2align 5
.Lm76u_lf_2_pf:
    cmpb $0x0a, 76(%rdi)
    jne .Lm76u_done
    cmpb $0x0a, 153(%rdi)
    jne .Lm76u_lf_1
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    prefetcht0 1152(%rdi)
    MIME76_URL_2LINES 77
    add $154, %rdi
    add $114, %rsi
    add $2, %r9
    sub $2, %rdx
    cmp $20, %rdx
    ja .Lm76u_lf_2_pf
    cmp $2, %rdx
    jb .Lm76u_lf_1_check
    .p2align 5
.Lm76u_lf_2_nopf:
    cmpb $0x0a, 76(%rdi)
    jne .Lm76u_done
    cmpb $0x0a, 153(%rdi)
    jne .Lm76u_lf_1
    MIME76_URL_2LINES 77
    add $154, %rdi
    add $114, %rsi
    add $2, %r9
    sub $2, %rdx
    cmp $2, %rdx
    jae .Lm76u_lf_2_nopf
.Lm76u_lf_1_check:
    test %rdx, %rdx
    jz .Lm76u_done
.Lm76u_lf_1:
    cmpb $0x0a, 76(%rdi)
    jne .Lm76u_done
    MIME76_URL_1LINE
    add $77, %rdi
    add $57, %rsi
    inc %r9
    dec %rdx
    jnz .Lm76u_lf_1

.Lm76u_done:
    vptest %ymm15, %ymm15
    jnz .Lm76u_err
.Lm76u_ret:
    mov %r9, %rax
    vzeroupper
    ret
.Lm76u_err:
    mov $-1, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_decode_mime76_url

    // =========================================================================
    // Single-pass zero-copy PEM-64 Standard decoder (2-line unroll, zero spill)
    // =========================================================================
    .macro PEM64_STD_2LINES stride
    vmovdqu 0(%rdi), %ymm0
    vmovdqu 32(%rdi), %ymm1
    STD_PAIR_COMPUTE 0, 1, 2, 3, 4, 5, 6
    vmovdqu \stride(%rdi), %ymm2
    vmovdqu (\stride + 32)(%rdi), %ymm3
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    STD_PAIR_COMPUTE 2, 3, 0, 1, 4, 5, 6
    STORE_PAIR_EXACT 2, 3, 0, 48, 60, 72, 84, 92
    .endm

    .macro PEM64_URL_2LINES stride
    vmovdqu 0(%rdi), %ymm0
    vmovdqu 32(%rdi), %ymm1
    URL_PAIR_COMPUTE 0, 1, 2, 3, 4, 5, 6
    vmovdqu \stride(%rdi), %ymm2
    vmovdqu (\stride + 32)(%rdi), %ymm3
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    URL_PAIR_COMPUTE 2, 3, 0, 1, 4, 5, 6
    STORE_PAIR_EXACT 2, 3, 0, 48, 60, 72, 84, 92
    .endm

    YOLOW_FN yolow64_decode_pem64_std
    xor %r9, %r9
    test %rdx, %rdx
    jz .Lp64s_ret
    LOAD_DEC_CONSTS
    test %r8, %r8
    jz .Lp64s_lf_check

    cmp $2, %rdx
    jb .Lp64s_crlf_1
    cmp $256, %rdx
    jbe .Lp64s_crlf_2_nopf
    .p2align 5
.Lp64s_crlf_2_pf:
    cmpw $0x0a0d, 64(%rdi)
    jne .Lp64s_done
    cmpw $0x0a0d, 130(%rdi)
    jne .Lp64s_crlf_1
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    PEM64_STD_2LINES 66
    add $132, %rdi
    add $96, %rsi
    add $2, %r9
    sub $2, %rdx
    cmp $20, %rdx
    ja .Lp64s_crlf_2_pf
    cmp $2, %rdx
    jb .Lp64s_crlf_1_check
    .p2align 5
.Lp64s_crlf_2_nopf:
    cmpw $0x0a0d, 64(%rdi)
    jne .Lp64s_done
    cmpw $0x0a0d, 130(%rdi)
    jne .Lp64s_crlf_1
    PEM64_STD_2LINES 66
    add $132, %rdi
    add $96, %rsi
    add $2, %r9
    sub $2, %rdx
    cmp $2, %rdx
    jae .Lp64s_crlf_2_nopf
.Lp64s_crlf_1_check:
    test %rdx, %rdx
    jz .Lp64s_done
.Lp64s_crlf_1:
    cmpw $0x0a0d, 64(%rdi)
    jne .Lp64s_done
    STD_PAIR_NO6 0, 32
    STORE_PAIR_EXACT 0, 1, 2, 0, 12, 24, 36, 44
    add $66, %rdi
    add $48, %rsi
    inc %r9
    dec %rdx
    jnz .Lp64s_crlf_1
    jmp .Lp64s_done

.Lp64s_lf_check:
    cmp $2, %rdx
    jb .Lp64s_lf_1
    cmp $256, %rdx
    jbe .Lp64s_lf_2_nopf
    .p2align 5
.Lp64s_lf_2_pf:
    cmpb $0x0a, 64(%rdi)
    jne .Lp64s_done
    cmpb $0x0a, 129(%rdi)
    jne .Lp64s_lf_1
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    PEM64_STD_2LINES 65
    add $130, %rdi
    add $96, %rsi
    add $2, %r9
    sub $2, %rdx
    cmp $20, %rdx
    ja .Lp64s_lf_2_pf
    cmp $2, %rdx
    jb .Lp64s_lf_1_check
    .p2align 5
.Lp64s_lf_2_nopf:
    cmpb $0x0a, 64(%rdi)
    jne .Lp64s_done
    cmpb $0x0a, 129(%rdi)
    jne .Lp64s_lf_1
    PEM64_STD_2LINES 65
    add $130, %rdi
    add $96, %rsi
    add $2, %r9
    sub $2, %rdx
    cmp $2, %rdx
    jae .Lp64s_lf_2_nopf
.Lp64s_lf_1_check:
    test %rdx, %rdx
    jz .Lp64s_done
.Lp64s_lf_1:
    cmpb $0x0a, 64(%rdi)
    jne .Lp64s_done
    STD_PAIR_NO6 0, 32
    STORE_PAIR_EXACT 0, 1, 2, 0, 12, 24, 36, 44
    add $65, %rdi
    add $48, %rsi
    inc %r9
    dec %rdx
    jnz .Lp64s_lf_1

.Lp64s_done:
    vptest %ymm15, %ymm15
    jnz .Lp64s_err
.Lp64s_ret:
    mov %r9, %rax
    vzeroupper
    ret
.Lp64s_err:
    mov $-1, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_decode_pem64_std

    // =========================================================================
    // Single-pass zero-copy PEM-64 URL-safe decoder (2-line unroll, zero spill)
    // =========================================================================
    YOLOW_FN yolow64_decode_pem64_url
    xor %r9, %r9
    test %rdx, %rdx
    jz .Lp64u_ret
    LOAD_DEC_CONSTS
    test %r8, %r8
    jz .Lp64u_lf_check

    cmp $2, %rdx
    jb .Lp64u_crlf_1
    cmp $256, %rdx
    jbe .Lp64u_crlf_2_nopf
    .p2align 5
.Lp64u_crlf_2_pf:
    cmpw $0x0a0d, 64(%rdi)
    jne .Lp64u_done
    cmpw $0x0a0d, 130(%rdi)
    jne .Lp64u_crlf_1
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    PEM64_URL_2LINES 66
    add $132, %rdi
    add $96, %rsi
    add $2, %r9
    sub $2, %rdx
    cmp $20, %rdx
    ja .Lp64u_crlf_2_pf
    cmp $2, %rdx
    jb .Lp64u_crlf_1_check
    .p2align 5
.Lp64u_crlf_2_nopf:
    cmpw $0x0a0d, 64(%rdi)
    jne .Lp64u_done
    cmpw $0x0a0d, 130(%rdi)
    jne .Lp64u_crlf_1
    PEM64_URL_2LINES 66
    add $132, %rdi
    add $96, %rsi
    add $2, %r9
    sub $2, %rdx
    cmp $2, %rdx
    jae .Lp64u_crlf_2_nopf
.Lp64u_crlf_1_check:
    test %rdx, %rdx
    jz .Lp64u_done
.Lp64u_crlf_1:
    cmpw $0x0a0d, 64(%rdi)
    jne .Lp64u_done
    URL_PAIR_NO6 0, 32
    STORE_PAIR_EXACT 0, 1, 2, 0, 12, 24, 36, 44
    add $66, %rdi
    add $48, %rsi
    inc %r9
    dec %rdx
    jnz .Lp64u_crlf_1
    jmp .Lp64u_done

.Lp64u_lf_check:
    cmp $2, %rdx
    jb .Lp64u_lf_1
    cmp $256, %rdx
    jbe .Lp64u_lf_2_nopf
    .p2align 5
.Lp64u_lf_2_pf:
    cmpb $0x0a, 64(%rdi)
    jne .Lp64u_done
    cmpb $0x0a, 129(%rdi)
    jne .Lp64u_lf_1
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    PEM64_URL_2LINES 65
    add $130, %rdi
    add $96, %rsi
    add $2, %r9
    sub $2, %rdx
    cmp $20, %rdx
    ja .Lp64u_lf_2_pf
    cmp $2, %rdx
    jb .Lp64u_lf_1_check
    .p2align 5
.Lp64u_lf_2_nopf:
    cmpb $0x0a, 64(%rdi)
    jne .Lp64u_done
    cmpb $0x0a, 129(%rdi)
    jne .Lp64u_lf_1
    PEM64_URL_2LINES 65
    add $130, %rdi
    add $96, %rsi
    add $2, %r9
    sub $2, %rdx
    cmp $2, %rdx
    jae .Lp64u_lf_2_nopf
.Lp64u_lf_1_check:
    test %rdx, %rdx
    jz .Lp64u_done
.Lp64u_lf_1:
    cmpb $0x0a, 64(%rdi)
    jne .Lp64u_done
    URL_PAIR_NO6 0, 32
    STORE_PAIR_EXACT 0, 1, 2, 0, 12, 24, 36, 44
    add $65, %rdi
    add $48, %rsi
    inc %r9
    dec %rdx
    jnz .Lp64u_lf_1

.Lp64u_done:
    vptest %ymm15, %ymm15
    jnz .Lp64u_err
.Lp64u_ret:
    mov %r9, %rax
    vzeroupper
    ret
.Lp64u_err:
    mov $-1, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_decode_pem64_url
"#
);
