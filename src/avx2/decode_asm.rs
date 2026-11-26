//! Hand-scheduled x86-64 System V AVX2 assembly kernels for Base64 decoding
//! and validation.
//!
//! # Mathematical & Microarchitectural Design
//!
//! On Intel Skylake / Comet Lake (and similar 1-shuffle-port AVX2 CPUs),
//! `vpshufb` executes exclusively on Port 5 (1 uop/cycle), while arithmetic /
//! compare / multiply-add instructions use Ports 0, 1, and 5 (3 uops/cycle total).
//!
//! Previous 4-block hash loops (`decode_hash4`) used 5 `vpshufb` per 32-byte
//! block (2 check + 2 translate + 1 pack), hard-capping throughput at
//! 5.0 cycles/block (~20.4 GB/s on i7-10700).
//!
//! The kernels here cut Port 5 demand to 4.0 cycles/block AND vector ALU demand
//! to 12 uops (4.0 cycles/block across p0/p1/p5) via two algebraic identities:
//!
//! 1. **De Morgan `vpandn` validation**:
//!    Let `V = vpshufb(low_lut, c)` (hardware-zeroes any byte with bit 7 set,
//!    i.e. `c >= 128`) and `H = vpshufb(high_lut, (c >> 4) & 0x0f)` where
//!    `high_lut[0..8] = 1 << hi` and `high_lut[8..16] = 0xff`.
//!    Then `bad = (~V) & H = vpandn(V, H)` is zero iff `c` is a valid alphabet
//!    character across all 256 byte values, eliminating `vpcmpeqb(..., 0)`.
//!
//! 2. **Unsigned saturation clamp (`vpminub 63`) for Standard Base64**:
//!    Indexing `roll_lut` directly by `hi = (c >> 4) & 0x0f` with `roll[2] = +19`
//!    maps 63 of the 64 valid Standard characters to exact sextets `0..=62` and
//!    maps `'/'` (`0x2f`) to `47 + 19 = 66`. Because `{0..=62}` and `{66}` are
//!    disjoint with `63` between them, `vpminub(raw, 63)` maps `66 -> 63` in
//!    one 1-cycle `p01` instruction, eliminating both `vpcmpgtb` and `vpsubb`.

#![cfg(target_os = "linux")]

use std::arch::global_asm;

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
/// `'+'` (0x2b) -> 43 + 19 = 62; `'/'` (0x2f) -> 47 + 19 = 66, clamped to 63
/// by `vpminub(..., 63)`.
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
/// decode/validate loops.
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
    }
}

pub(super) static STD_PARAMS: DecodeAsmParams =
    make_params(STANDARD_MEMBERSHIP, ROLL_STD_MINUB, 63);

pub(super) static URL_PARAMS: DecodeAsmParams = make_params(URL_MEMBERSHIP, ROLL_URL_SPLIT, 94);

unsafe extern "C" {
    /// Decode `groups` groups of 4×32B Standard Base64 blocks (`groups * 128` ->
    /// `groups * 96` bytes). Writes 4 extra bytes past `groups * 96` on the
    /// final block (caller must ensure at least 4 bytes of trailing room).
    /// Returns `usize::MAX` on success, `usize::MAX - 1` on invalid byte.
    pub(super) fn yolow64_decode_std4(
        src: *const u8,
        dst: *mut u8,
        groups: usize,
        params: *const DecodeAsmParams,
    ) -> usize;

    /// Exact-output variant of `yolow64_decode_std4`: writes strictly
    /// `groups * 96` bytes with zero trailing spill.
    pub(super) fn yolow64_decode_std4_exact(
        src: *const u8,
        dst: *mut u8,
        groups: usize,
        params: *const DecodeAsmParams,
    ) -> usize;

    /// Non-temporal streaming variant of `yolow64_decode_std4`: writes strictly
    /// `groups * 96` bytes via 16-byte `vmovntdq` stores (`dst` must be 16-byte
    /// aligned). Issues `sfence` before returning.
    pub(super) fn yolow64_decode_std4_nt(
        src: *const u8,
        dst: *mut u8,
        groups: usize,
        params: *const DecodeAsmParams,
    ) -> usize;

    /// Decode `groups` groups of 4×32B URL-safe Base64 blocks (4-byte spill).
    pub(super) fn yolow64_decode_url4(
        src: *const u8,
        dst: *mut u8,
        groups: usize,
        params: *const DecodeAsmParams,
    ) -> usize;

    /// Exact-output variant of `yolow64_decode_url4` (zero trailing spill).
    pub(super) fn yolow64_decode_url4_exact(
        src: *const u8,
        dst: *mut u8,
        groups: usize,
        params: *const DecodeAsmParams,
    ) -> usize;

    /// Non-temporal streaming variant of `yolow64_decode_url4` (`dst` 16-byte
    /// aligned, zero spill, ends with `sfence`).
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
    /// Processes up to `max_lines` lines of `76 chars + EOL` (`crlf != 0` =>
    /// `"\r\n"`, stride 78; `crlf == 0` => `"\n"`, stride 77) directly into
    /// `dst` (57 bytes/line, zero spill). Stops at the first non-matching line
    /// ending and returns the number of decoded lines, or `usize::MAX` if any
    /// payload byte in those lines was invalid.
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

    /// Single-pass zero-copy PEM-64 Standard Base64 decoder (`64 chars + EOL`
    /// -> 48 bytes/line, zero spill).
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

global_asm!(
    r#"
    .macro LOAD_STD_CONSTS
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

    // Decode two 32-byte Standard Base64 blocks into packed ymm0, ymm1 (0 memory ALU ops).
    .macro STD_PAIR_REG in_off0, in_off1
    vmovdqu    \in_off0(%rdi), %ymm0
    vmovdqu    \in_off1(%rdi), %ymm1
    vpshufb    %ymm0, %ymm8, %ymm4
    vpsrlw     $4, %ymm0, %ymm2
    vpsrlw     $4, %ymm1, %ymm3
    vpshufb    %ymm1, %ymm8, %ymm6
    vpand      %ymm7, %ymm2, %ymm2
    vpand      %ymm7, %ymm3, %ymm3
    vpshufb    %ymm2, %ymm9, %ymm5
    vpandn     %ymm5, %ymm4, %ymm4
    vpshufb    %ymm3, %ymm9, %ymm5
    vpaddusb   %ymm4, %ymm15, %ymm15
    vpandn     %ymm5, %ymm6, %ymm6
    vpshufb    %ymm2, %ymm10, %ymm2
    vpshufb    %ymm3, %ymm10, %ymm3
    vpaddusb   %ymm6, %ymm15, %ymm15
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

    .macro LOAD_URL_CONSTS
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

    // Decode two 32-byte URL-safe Base64 blocks into packed ymm0, ymm1.
    .macro URL_PAIR_BODY in_off0, in_off1
    vmovdqu    \in_off0(%rdi), %ymm0
    vmovdqu    \in_off1(%rdi), %ymm1
    vpshufb    %ymm0, %ymm8, %ymm4
    vpsrlw     $4, %ymm0, %ymm2
    vpsrlw     $4, %ymm1, %ymm3
    vpshufb    %ymm1, %ymm8, %ymm6
    vpand      %ymm7, %ymm2, %ymm2
    vpand      %ymm7, %ymm3, %ymm3
    vpshufb    %ymm2, %ymm9, %ymm5
    vpandn     %ymm5, %ymm4, %ymm4
    vpshufb    %ymm3, %ymm9, %ymm5
    vpaddusb   %ymm4, %ymm15, %ymm15
    vpandn     %ymm5, %ymm6, %ymm6
    vpcmpgtb   %ymm11, %ymm0, %ymm4
    vpcmpgtb   %ymm11, %ymm1, %ymm5
    vpaddusb   %ymm6, %ymm15, %ymm15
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

    // Pack two 24-byte blocks (48 bytes) into three 16-byte aligned NT stores.
    .macro STORE_PAIR_NT out0, out1, out2
    vextracti128 $1, %ymm0, %xmm2
    vextracti128 $1, %ymm1, %xmm3
    vpslldq      $12, %xmm2, %xmm4
    vpor         %xmm4, %xmm0, %xmm0
    vmovntdq     %xmm0, \out0(%rsi)
    vpsrldq      $4, %xmm2, %xmm2
    vpunpcklqdq  %xmm1, %xmm2, %xmm2
    vmovntdq     %xmm2, \out1(%rsi)
    vpsrldq      $8, %xmm1, %xmm1
    vpslldq      $4, %xmm3, %xmm3
    vpor         %xmm3, %xmm1, %xmm1
    vmovntdq     %xmm1, \out2(%rsi)
    .endm

    // =========================================================================
    // Standard Base64 — cached 4-block loop (4-byte spill on final block)
    // Split L1/L2 (no software prefetch) vs L3/DRAM (prefetcht0) loops.
    // =========================================================================
    .globl yolow64_decode_std4
    .hidden yolow64_decode_std4
    .type yolow64_decode_std4,@function
    .p2align 5
yolow64_decode_std4:
    test %rdx, %rdx
    jz .Lds_done
    LOAD_STD_CONSTS
    cmp $96, %rdx
    ja .Lds_pf_loop
    .p2align 5
.Lds_loop:
    STD_PAIR_REG 0, 32
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    STD_PAIR_REG 64, 96
    STORE_PAIR_SPILL 0, 1, 48, 60, 72, 84
    add $128, %rdi
    add $96, %rsi
    dec %rdx
    jnz .Lds_loop
    vptest %ymm15, %ymm15
    jnz .Lds_err
    mov $-1, %rax
    vzeroupper
    ret
    .p2align 5
.Lds_pf_loop:
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    STD_PAIR_REG 0, 32
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    STD_PAIR_REG 64, 96
    STORE_PAIR_SPILL 0, 1, 48, 60, 72, 84
    add $128, %rdi
    add $96, %rsi
    dec %rdx
    jnz .Lds_pf_loop
    vptest %ymm15, %ymm15
    jnz .Lds_err
.Lds_done:
    mov $-1, %rax
    vzeroupper
    ret
.Lds_err:
    mov $-2, %rax
    vzeroupper
    ret
    .size yolow64_decode_std4, .-yolow64_decode_std4

    // =========================================================================
    // Standard Base64 — cached 4-block loop (exact output, zero spill)
    // =========================================================================
    .globl yolow64_decode_std4_exact
    .hidden yolow64_decode_std4_exact
    .type yolow64_decode_std4_exact,@function
    .p2align 5
yolow64_decode_std4_exact:
    test %rdx, %rdx
    jz .Ldse_done
    LOAD_STD_CONSTS
    dec %rdx
    jz .Ldse_last
    cmp $96, %rdx
    ja .Ldse_pf_loop
    .p2align 5
.Ldse_loop:
    STD_PAIR_REG 0, 32
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    STD_PAIR_REG 64, 96
    STORE_PAIR_SPILL 0, 1, 48, 60, 72, 84
    add $128, %rdi
    add $96, %rsi
    dec %rdx
    jnz .Ldse_loop
    jmp .Ldse_last
    .p2align 5
.Ldse_pf_loop:
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    STD_PAIR_REG 0, 32
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    STD_PAIR_REG 64, 96
    STORE_PAIR_SPILL 0, 1, 48, 60, 72, 84
    add $128, %rdi
    add $96, %rsi
    dec %rdx
    jnz .Ldse_pf_loop
.Ldse_last:
    STD_PAIR_REG 0, 32
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    STD_PAIR_REG 64, 96
    STORE_PAIR_EXACT 0, 1, 2, 48, 60, 72, 84, 92
    vptest %ymm15, %ymm15
    jnz .Ldse_err
.Ldse_done:
    mov $-1, %rax
    vzeroupper
    ret
.Ldse_err:
    mov $-2, %rax
    vzeroupper
    ret
    .size yolow64_decode_std4_exact, .-yolow64_decode_std4_exact

    // =========================================================================
    // Standard Base64 — non-temporal streaming 4-block loop (16B aligned, 0 spill)
    // =========================================================================
    .globl yolow64_decode_std4_nt
    .hidden yolow64_decode_std4_nt
    .type yolow64_decode_std4_nt,@function
    .p2align 5
yolow64_decode_std4_nt:
    test %rdx, %rdx
    jz .Ldsnt_done
    LOAD_STD_CONSTS
    .p2align 5
.Ldsnt_loop:
    prefetcht0 4096(%rdi)
    prefetcht0 4160(%rdi)
    STD_PAIR_REG 0, 32
    STORE_PAIR_NT 0, 16, 32
    STD_PAIR_REG 64, 96
    STORE_PAIR_NT 48, 64, 80
    add $128, %rdi
    add $96, %rsi
    dec %rdx
    jnz .Ldsnt_loop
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
    .size yolow64_decode_std4_nt, .-yolow64_decode_std4_nt

    // =========================================================================
    // URL-safe Base64 — cached 4-block loop (4-byte spill on final block)
    // =========================================================================
    .globl yolow64_decode_url4
    .hidden yolow64_decode_url4
    .type yolow64_decode_url4,@function
    .p2align 5
yolow64_decode_url4:
    test %rdx, %rdx
    jz .Ldu_done
    LOAD_URL_CONSTS
    .p2align 5
.Ldu_loop:
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    URL_PAIR_BODY 0, 32
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    URL_PAIR_BODY 64, 96
    STORE_PAIR_SPILL 0, 1, 48, 60, 72, 84
    add $128, %rdi
    add $96, %rsi
    dec %rdx
    jnz .Ldu_loop
    vptest %ymm15, %ymm15
    jnz .Ldu_err
.Ldu_done:
    mov $-1, %rax
    vzeroupper
    ret
.Ldu_err:
    mov $-2, %rax
    vzeroupper
    ret
    .size yolow64_decode_url4, .-yolow64_decode_url4

    // =========================================================================
    // URL-safe Base64 — cached 4-block loop (exact output, zero spill)
    // =========================================================================
    .globl yolow64_decode_url4_exact
    .hidden yolow64_decode_url4_exact
    .type yolow64_decode_url4_exact,@function
    .p2align 5
yolow64_decode_url4_exact:
    test %rdx, %rdx
    jz .Ldue_done
    LOAD_URL_CONSTS
    dec %rdx
    jz .Ldue_last
    .p2align 5
.Ldue_loop:
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    URL_PAIR_BODY 0, 32
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    URL_PAIR_BODY 64, 96
    STORE_PAIR_SPILL 0, 1, 48, 60, 72, 84
    add $128, %rdi
    add $96, %rsi
    dec %rdx
    jnz .Ldue_loop
.Ldue_last:
    URL_PAIR_BODY 0, 32
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    URL_PAIR_BODY 64, 96
    STORE_PAIR_EXACT 0, 1, 2, 48, 60, 72, 84, 92
    vptest %ymm15, %ymm15
    jnz .Ldue_err
.Ldue_done:
    mov $-1, %rax
    vzeroupper
    ret
.Ldue_err:
    mov $-2, %rax
    vzeroupper
    ret
    .size yolow64_decode_url4_exact, .-yolow64_decode_url4_exact

    // =========================================================================
    // URL-safe Base64 — non-temporal streaming 4-block loop (16B aligned, 0 spill)
    // =========================================================================
    .globl yolow64_decode_url4_nt
    .hidden yolow64_decode_url4_nt
    .type yolow64_decode_url4_nt,@function
    .p2align 5
yolow64_decode_url4_nt:
    test %rdx, %rdx
    jz .Ldunt_done
    LOAD_URL_CONSTS
    .p2align 5
.Ldunt_loop:
    prefetcht0 4096(%rdi)
    prefetcht0 4160(%rdi)
    URL_PAIR_BODY 0, 32
    STORE_PAIR_NT 0, 16, 32
    URL_PAIR_BODY 64, 96
    STORE_PAIR_NT 48, 64, 80
    add $128, %rdi
    add $96, %rsi
    dec %rdx
    jnz .Ldunt_loop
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
    .size yolow64_decode_url4_nt, .-yolow64_decode_url4_nt

    // =========================================================================
    // Pure AVX2 Validation — 6 vector ALU uops / 2 vpshufb per 32-byte block
    // =========================================================================
    .globl yolow64_validate4
    .hidden yolow64_validate4
    .type yolow64_validate4,@function
    .p2align 5
yolow64_validate4:
    test %rsi, %rsi
    jz .Lv_done
    vmovdqa        0(%rdx), %ymm7
    vmovdqa        32(%rdx), %ymm8
    vmovdqa        64(%rdx), %ymm9
    vpxor          %ymm15, %ymm15, %ymm15
    .p2align 5
.Lv_loop:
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
    jnz .Lv_loop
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
    .size yolow64_validate4, .-yolow64_validate4

    // Decode overlapping XMM tail [60..76) for Standard MIME-76 -> bytes 45..57 (zero spill)
    .macro MIME76_STD_TAIL
    vmovdqu    60(%rdi), %xmm2
    vpshufb    %xmm2, %xmm8, %xmm4
    vpsrlw     $4, %xmm2, %xmm3
    vpand      %xmm7, %xmm3, %xmm3
    vpshufb    %xmm3, %xmm9, %xmm5
    vpandn     %xmm5, %xmm4, %xmm4
    vpaddusb   %ymm4, %ymm15, %ymm15     // 256-bit add preserves upper lane of ymm15!
    vpshufb    %xmm3, %xmm10, %xmm3
    vpaddb     %xmm2, %xmm3, %xmm2
    vpminub    %xmm11, %xmm2, %xmm2
    vpmaddubsw %xmm12, %xmm2, %xmm2
    vpmaddwd   %xmm13, %xmm2, %xmm2
    vpshufb    %xmm14, %xmm2, %xmm2
    vmovq      %xmm2, 45(%rsi)
    vpextrd    $2, %xmm2, 53(%rsi)
    .endm

    // Decode overlapping XMM tail [60..76) for URL-safe MIME-76 -> bytes 45..57 (zero spill)
    .macro MIME76_URL_TAIL
    vmovdqu    60(%rdi), %xmm2
    vpshufb    %xmm2, %xmm8, %xmm4
    vpsrlw     $4, %xmm2, %xmm3
    vpand      %xmm7, %xmm3, %xmm3
    vpshufb    %xmm3, %xmm9, %xmm5
    vpandn     %xmm5, %xmm4, %xmm4
    vpaddusb   %ymm4, %ymm15, %ymm15     // 256-bit add preserves upper lane of ymm15!
    vpcmpgtb   %xmm11, %xmm2, %xmm4
    vpsubb     %xmm4, %xmm3, %xmm3
    vpshufb    %xmm3, %xmm10, %xmm3
    vpaddb     %xmm2, %xmm3, %xmm2
    vpmaddubsw %xmm12, %xmm2, %xmm2
    vpmaddwd   %xmm13, %xmm2, %xmm2
    vpshufb    %xmm14, %xmm2, %xmm2
    vmovq      %xmm2, 45(%rsi)
    vpextrd    $2, %xmm2, 53(%rsi)
    .endm

    // Decode ONE 256-bit YMM block (holding two fused 16B MIME-76 tails) into ymm2.
    .macro MIME76_STD_TAIL_PAIR off0, off1, dst0_a, dst0_b, dst1_a, dst1_b
    vmovdqu       \off0(%rdi), %xmm2
    vinserti128   $1, \off1(%rdi), %ymm2, %ymm2
    vpshufb       %ymm2, %ymm8, %ymm4
    vpsrlw        $4, %ymm2, %ymm3
    vpand         %ymm7, %ymm3, %ymm3
    vpshufb       %ymm3, %ymm9, %ymm5
    vpandn        %ymm5, %ymm4, %ymm4
    vpaddusb      %ymm4, %ymm15, %ymm15
    vpshufb       %ymm3, %ymm10, %ymm3
    vpaddb        %ymm2, %ymm3, %ymm2
    vpminub       %ymm11, %ymm2, %ymm2
    vpmaddubsw    %ymm12, %ymm2, %ymm2
    vpmaddwd      %ymm13, %ymm2, %ymm2
    vpshufb       %ymm14, %ymm2, %ymm2
    vmovq         %xmm2, \dst0_a(%rsi)
    vpextrd       $2, %xmm2, \dst0_b(%rsi)
    vextracti128  $1, %ymm2, %xmm3
    vmovq         %xmm3, \dst1_a(%rsi)
    vpextrd       $2, %xmm3, \dst1_b(%rsi)
    .endm

    // =========================================================================
    // Single-pass zero-copy MIME-76 Standard decoder (76 chars + CRLF/LF -> 57B)
    // Uses 2-line fused-tail YMM pairing: 2 lines (152 chars -> 114B) in only
    // 5 YMM blocks (22.8 B/block = 95% of bulk SIMD density!).
    // =========================================================================
    .globl yolow64_decode_mime76_std
    .hidden yolow64_decode_mime76_std
    .type yolow64_decode_mime76_std,@function
    .p2align 5
yolow64_decode_mime76_std:
    xor %r9, %r9
    test %rdx, %rdx
    jz .Lm76s_ret
    LOAD_STD_CONSTS
    test %r8, %r8
    jz .Lm76s_lf_pair_check
    // --- CRLF 2-line paired hot loop (156B in -> 114B out) ---
    cmp $2, %rdx
    jb .Lm76s_crlf_single
    .p2align 5
.Lm76s_crlf_pair:
    cmpw $0x0a0d, 76(%rdi)
    jne .Lm76s_done
    cmpw $0x0a0d, 154(%rdi)
    jne .Lm76s_crlf_single
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    prefetcht0 1152(%rdi)
    STD_PAIR_REG 0, 32
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    STD_PAIR_REG 78, 110
    STORE_PAIR_SPILL 0, 1, 57, 69, 81, 93
    MIME76_STD_TAIL_PAIR 60, 138, 45, 53, 102, 110
    add $156, %rdi
    add $114, %rsi
    add $2, %r9
    sub $2, %rdx
    cmp $2, %rdx
    jae .Lm76s_crlf_pair
    test %rdx, %rdx
    jz .Lm76s_done
.Lm76s_crlf_single:
    cmpw $0x0a0d, 76(%rdi)
    jne .Lm76s_done
    STD_PAIR_REG 0, 32
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    MIME76_STD_TAIL
    add $78, %rdi
    add $57, %rsi
    inc %r9
    dec %rdx
    jnz .Lm76s_crlf_single
    jmp .Lm76s_done

.Lm76s_lf_pair_check:
    cmp $2, %rdx
    jb .Lm76s_lf_single
    .p2align 5
.Lm76s_lf_pair:
    cmpb $0x0a, 76(%rdi)
    jne .Lm76s_done
    cmpb $0x0a, 153(%rdi)
    jne .Lm76s_lf_single
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    prefetcht0 1152(%rdi)
    STD_PAIR_REG 0, 32
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    STD_PAIR_REG 77, 109
    STORE_PAIR_SPILL 0, 1, 57, 69, 81, 93
    MIME76_STD_TAIL_PAIR 60, 137, 45, 53, 102, 110
    add $154, %rdi
    add $114, %rsi
    add $2, %r9
    sub $2, %rdx
    cmp $2, %rdx
    jae .Lm76s_lf_pair
    test %rdx, %rdx
    jz .Lm76s_done
.Lm76s_lf_single:
    cmpb $0x0a, 76(%rdi)
    jne .Lm76s_done
    STD_PAIR_REG 0, 32
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    MIME76_STD_TAIL
    add $77, %rdi
    add $57, %rsi
    inc %r9
    dec %rdx
    jnz .Lm76s_lf_single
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
    .size yolow64_decode_mime76_std, .-yolow64_decode_mime76_std

    // =========================================================================
    // Single-pass zero-copy MIME-76 URL-safe decoder (76 chars + CRLF/LF -> 57B)
    // =========================================================================
    .globl yolow64_decode_mime76_url
    .hidden yolow64_decode_mime76_url
    .type yolow64_decode_mime76_url,@function
    .p2align 5
yolow64_decode_mime76_url:
    xor %r9, %r9
    test %rdx, %rdx
    jz .Lm76u_ret
    LOAD_URL_CONSTS
    test %r8, %r8
    jz .Lm76u_lf_loop
    .p2align 5
.Lm76u_crlf_loop:
    cmpw $0x0a0d, 76(%rdi)
    jne .Lm76u_done
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    URL_PAIR_BODY 0, 32
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    MIME76_URL_TAIL
    add $78, %rdi
    add $57, %rsi
    inc %r9
    dec %rdx
    jnz .Lm76u_crlf_loop
    jmp .Lm76u_done
    .p2align 5
.Lm76u_lf_loop:
    cmpb $0x0a, 76(%rdi)
    jne .Lm76u_done
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    URL_PAIR_BODY 0, 32
    STORE_PAIR_SPILL 0, 1, 0, 12, 24, 36
    MIME76_URL_TAIL
    add $77, %rdi
    add $57, %rsi
    inc %r9
    dec %rdx
    jnz .Lm76u_lf_loop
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
    .size yolow64_decode_mime76_url, .-yolow64_decode_mime76_url

    // =========================================================================
    // Single-pass zero-copy PEM-64 Standard decoder (64 chars + CRLF/LF -> 48B)
    // =========================================================================
    .globl yolow64_decode_pem64_std
    .hidden yolow64_decode_pem64_std
    .type yolow64_decode_pem64_std,@function
    .p2align 5
yolow64_decode_pem64_std:
    xor %r9, %r9
    test %rdx, %rdx
    jz .Lp64s_ret
    LOAD_STD_CONSTS
    test %r8, %r8
    jz .Lp64s_lf_loop
    .p2align 5
.Lp64s_crlf_loop:
    cmpw $0x0a0d, 64(%rdi)
    jne .Lp64s_done
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    STD_PAIR_REG 0, 32
    STORE_PAIR_EXACT 0, 1, 2, 0, 12, 24, 36, 44
    add $66, %rdi
    add $48, %rsi
    inc %r9
    dec %rdx
    jnz .Lp64s_crlf_loop
    jmp .Lp64s_done
    .p2align 5
.Lp64s_lf_loop:
    cmpb $0x0a, 64(%rdi)
    jne .Lp64s_done
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    STD_PAIR_REG 0, 32
    STORE_PAIR_EXACT 0, 1, 2, 0, 12, 24, 36, 44
    add $65, %rdi
    add $48, %rsi
    inc %r9
    dec %rdx
    jnz .Lp64s_lf_loop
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
    .size yolow64_decode_pem64_std, .-yolow64_decode_pem64_std

    // =========================================================================
    // Single-pass zero-copy PEM-64 URL-safe decoder (64 chars + CRLF/LF -> 48B)
    // =========================================================================
    .globl yolow64_decode_pem64_url
    .hidden yolow64_decode_pem64_url
    .type yolow64_decode_pem64_url,@function
    .p2align 5
yolow64_decode_pem64_url:
    xor %r9, %r9
    test %rdx, %rdx
    jz .Lp64u_ret
    LOAD_URL_CONSTS
    test %r8, %r8
    jz .Lp64u_lf_loop
    .p2align 5
.Lp64u_crlf_loop:
    cmpw $0x0a0d, 64(%rdi)
    jne .Lp64u_done
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    URL_PAIR_BODY 0, 32
    STORE_PAIR_EXACT 0, 1, 2, 0, 12, 24, 36, 44
    add $66, %rdi
    add $48, %rsi
    inc %r9
    dec %rdx
    jnz .Lp64u_crlf_loop
    jmp .Lp64u_done
    .p2align 5
.Lp64u_lf_loop:
    cmpb $0x0a, 64(%rdi)
    jne .Lp64u_done
    prefetcht0 1024(%rdi)
    prefetcht0 1088(%rdi)
    URL_PAIR_BODY 0, 32
    STORE_PAIR_EXACT 0, 1, 2, 0, 12, 24, 36, 44
    add $65, %rdi
    add $48, %rsi
    inc %r9
    dec %rdx
    jnz .Lp64u_lf_loop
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
    .size yolow64_decode_pem64_url, .-yolow64_decode_pem64_url
"#,
    options(att_syntax)
);
