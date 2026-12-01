//! Hand-scheduled x86-64 System V AVX-512 VBMI assembly kernels for Base64
//! decoding, bulk validation, and zero-copy MIME-76 / PEM-64 line decoding.
//!
//! # Mathematical Design
//!
//! A 128-byte lookup table split across `zmm16` (`0..63`) and `zmm17` (`64..127`)
//! maps every valid Base64 ASCII character to its 6-bit value (`0..63`, MSB = 0)
//! and every invalid ASCII byte (`0..127`) to `0x80` (MSB = 1).
//!
//! For every 64-byte input vector `raw`:
//! 1. `val = vpermt2b(tbl_hi, raw, tbl_lo)` maps `raw & 0x7f` via the 128B LUT.
//! 2. `err = vpternlogd($0xfe, raw, val, err)` computes `err |= raw | val`.
//!    Across all 256 byte values:
//!    - valid ASCII: `MSB(raw) == 0` and `MSB(val) == 0` => `MSB(raw | val) == 0`
//!    - invalid ASCII (`0..127`): `MSB(val) == 1` => `MSB(raw | val) == 1`
//!    - non-ASCII (`128..255`): `MSB(raw) == 1` => `MSB(raw | val) == 1`
//! 3. `vpmaddubsw` + `vpmaddwd` + `vpermb` packs 64 sextets into 48 contiguous
//!    decoded bytes in a single ZMM register.
//!
//! Both Standard and URL-safe alphabets execute the exact same instruction
//! sequence (only the 128-byte table pointer differs).

#[repr(C, align(64))]
pub(super) struct DecodeVbmiParams {
    tbl_lo: [u8; 64],      // offset 0:   ASCII 0..63  (0x80 = invalid)
    tbl_hi: [u8; 64],      // offset 64:  ASCII 64..127 (0x80 = invalid)
    pair: [u8; 64],        // offset 128: 32× [0x40, 0x01]
    quad: [u8; 64],        // offset 192: 16× [0x00, 0x10, 0x01, 0x00]
    pack_lo48: [u8; 64],   // offset 256: 48 decoded bytes at [0..48]
    pack_g0: [u8; 64],     // offset 320: 48 decoded bytes at [16..64]
    pack_g1: [u8; 64],     // offset 384: B1[0..16] at [0..16], B1[16..48] at [32..64]
    pack_g2: [u8; 64],     // offset 448: B2[0..32] at [0..32], B2[32..48] at [48..64]
    pack_lane12: [u8; 64], // offset 512: 4×12 bytes at [0..12, 16..28, 32..44, 48..60]
    all_a: [u8; 64],       // offset 576: [b'A'; 64] for masked tail padding
}

const fn make_vbmi_decode_params(url: bool) -> DecodeVbmiParams {
    let mut tbl_lo = [0x80u8; 64];
    let mut tbl_hi = [0x80u8; 64];

    let mut i = 0u8;
    while i < 26 {
        tbl_hi[(b'A' - 64 + i) as usize] = i;
        tbl_hi[(b'a' - 64 + i) as usize] = i + 26;
        i += 1;
    }
    let mut d = 0u8;
    while d < 10 {
        tbl_lo[(b'0' + d) as usize] = d + 52;
        d += 1;
    }
    if url {
        tbl_lo[b'-' as usize] = 62;
        tbl_hi[(b'_' - 64) as usize] = 63;
    } else {
        tbl_lo[b'+' as usize] = 62;
        tbl_lo[b'/' as usize] = 63;
    }

    let mut pair = [0u8; 64];
    let mut p = 0;
    while p < 32 {
        pair[p * 2] = 0x40;
        pair[p * 2 + 1] = 0x01;
        p += 1;
    }

    let mut quad = [0u8; 64];
    let mut q = 0;
    while q < 16 {
        quad[q * 4] = 0x00;
        quad[q * 4 + 1] = 0x10;
        quad[q * 4 + 2] = 0x01;
        quad[q * 4 + 3] = 0x00;
        q += 1;
    }

    let mut pack_lo48 = [0u8; 64];
    let mut g = 0;
    while g < 16 {
        let b = (g * 4) as u8;
        pack_lo48[g * 3] = b + 2;
        pack_lo48[g * 3 + 1] = b + 1;
        pack_lo48[g * 3 + 2] = b;
        g += 1;
    }

    let mut pack_g0 = [0u8; 64];
    let mut k = 0;
    while k < 48 {
        pack_g0[16 + k] = pack_lo48[k];
        k += 1;
    }

    let mut pack_g1 = [0u8; 64];
    let mut k = 0;
    while k < 16 {
        pack_g1[k] = pack_lo48[k];
        k += 1;
    }
    let mut k = 0;
    while k < 32 {
        pack_g1[32 + k] = pack_lo48[16 + k];
        k += 1;
    }

    let mut pack_g2 = [0u8; 64];
    let mut k = 0;
    while k < 32 {
        pack_g2[k] = pack_lo48[k];
        k += 1;
    }
    let mut k = 0;
    while k < 16 {
        pack_g2[48 + k] = pack_lo48[32 + k];
        k += 1;
    }

    // 4×12 bytes placed at the start of each 128-bit lane for fused MIME-76 tails.
    let mut pack_lane12 = [0u8; 64];
    let mut lane = 0;
    while lane < 4 {
        let mut j = 0;
        while j < 12 {
            pack_lane12[lane * 16 + j] = pack_lo48[lane * 12 + j];
            j += 1;
        }
        lane += 1;
    }

    DecodeVbmiParams {
        tbl_lo,
        tbl_hi,
        pair,
        quad,
        pack_lo48,
        pack_g0,
        pack_g1,
        pack_g2,
        pack_lane12,
        all_a: [b'A'; 64],
    }
}

pub(super) static STD_VBMI_DEC_PARAMS: DecodeVbmiParams = make_vbmi_decode_params(false);
pub(super) static URL_VBMI_DEC_PARAMS: DecodeVbmiParams = make_vbmi_decode_params(true);

unsafe extern "sysv64" {
    /// Decode `len` Base64 bytes (`len >= 64`, `len % 4 == 0`) in a single
    /// AVX-512 VBMI call using modulo-scheduled 4×2 ping-pong overlapping
    /// stores (zero `valignd` permute bottleneck, zero trailing output spill).
    /// - `pad_mode == 0`: unpadded (`len / 4 * 3` bytes)
    /// - `pad_mode == 1`: ends in `[^=]=` (`len / 4 * 3 - 1` bytes)
    /// - `pad_mode == 2`: ends in `==` (`len / 4 * 3 - 2` bytes)
    ///
    /// Returns `usize::MAX` on success, `usize::MAX - 1` on invalid byte, or
    /// `usize::MAX - 2` on non-zero trailing padding bits.
    pub(super) fn yolow64_decode_vbmi_any(
        src: *const u8,
        dst: *mut u8,
        len: usize,
        params: *const DecodeVbmiParams,
        pad_mode: usize,
    ) -> usize;

    /// Non-temporal streaming AVX-512 VBMI 4-block decoder (`dst` MUST be
    /// 64-byte aligned, runs 3×64B `vmovntdq %zmm`, zero spill, ends with `sfence`).
    pub(super) fn yolow64_decode_vbmi4_nt(
        src: *const u8,
        dst: *mut u8,
        groups: usize,
        params: *const DecodeVbmiParams,
    ) -> usize;

    /// Validate `groups * 256` Base64 bytes (Standard or URL-safe via `params`).
    /// Returns `usize::MAX` if all bytes are valid, `usize::MAX - 1` otherwise.
    pub(super) fn yolow64_validate_vbmi4(
        src: *const u8,
        groups: usize,
        params: *const DecodeVbmiParams,
    ) -> usize;

    /// Single-pass zero-copy AVX-512 VBMI MIME-76 decoder (76 chars + CRLF/LF -> 57B/line).
    /// Returns decoded line count, or `usize::MAX` if an invalid payload byte was seen.
    pub(super) fn yolow64_decode_mime76_vbmi(
        src: *const u8,
        dst: *mut u8,
        max_lines: usize,
        params: *const DecodeVbmiParams,
        crlf: usize,
    ) -> usize;

    /// Single-pass zero-copy AVX-512 VBMI PEM-64 decoder (64 chars + CRLF/LF -> 48B/line).
    /// Returns decoded line count, or `usize::MAX` if an invalid payload byte was seen.
    pub(super) fn yolow64_decode_pem64_vbmi(
        src: *const u8,
        dst: *mut u8,
        max_lines: usize,
        params: *const DecodeVbmiParams,
        crlf: usize,
    ) -> usize;
}

x86_global_asm!(
    r#"
    // =========================================================================
    // AVX-512 VBMI Decode constants
    //   zmm16 = tbl_lo     zmm17 = tbl_hi
    //   zmm18 = pair       zmm19 = quad
    //   zmm20 = pack_lo48 (also pack_g3)
    //   zmm21 = pack_g0    zmm22 = pack_g1    zmm23 = pack_g2
    //   zmm31 = error accumulator (MSB of any byte set iff any invalid byte)
    // =========================================================================
    .macro LOAD_VBMI_DEC_CONSTS
    vmovdqa64  0(%rcx), %zmm16
    vmovdqa64  64(%rcx), %zmm17
    vmovdqa64  128(%rcx), %zmm18
    vmovdqa64  192(%rcx), %zmm19
    vmovdqa64  256(%rcx), %zmm20
    vmovdqa64  320(%rcx), %zmm21
    vmovdqa64  384(%rcx), %zmm22
    vmovdqa64  448(%rcx), %zmm23
    vpxord     %zmm30, %zmm30, %zmm30
    vpxord     %zmm31, %zmm31, %zmm31
    .endm

    // Decode 4×64B = 256B -> 192B = 3 contiguous 64-byte stores (ZERO spill!).
    // All 4 loads precede all 3 stores (defeats 4K aliasing & cache-line splits).
    // Dual error accumulators (zmm30, zmm31) halve the dependency chain depth.
    .macro DEC_VBMI_4_CONTIG store_op
    vmovdqu64   0(%rdi), %zmm0
    vmovdqu64   64(%rdi), %zmm1
    vmovdqu64   128(%rdi), %zmm2
    vmovdqu64   192(%rdi), %zmm3
    vmovdqa64   %zmm16, %zmm4
    vmovdqa64   %zmm16, %zmm5
    vmovdqa64   %zmm16, %zmm6
    vmovdqa64   %zmm16, %zmm7
    vpermt2b    %zmm17, %zmm0, %zmm4
    vpermt2b    %zmm17, %zmm1, %zmm5
    vpermt2b    %zmm17, %zmm2, %zmm6
    vpermt2b    %zmm17, %zmm3, %zmm7
    vpternlogd  $0xfe, %zmm0, %zmm4, %zmm30
    vpternlogd  $0xfe, %zmm1, %zmm5, %zmm31
    vpternlogd  $0xfe, %zmm2, %zmm6, %zmm30
    vpternlogd  $0xfe, %zmm3, %zmm7, %zmm31
    vpmaddubsw  %zmm18, %zmm4, %zmm4
    vpmaddubsw  %zmm18, %zmm5, %zmm5
    vpmaddubsw  %zmm18, %zmm6, %zmm6
    vpmaddubsw  %zmm18, %zmm7, %zmm7
    vpmaddwd    %zmm19, %zmm4, %zmm4
    vpmaddwd    %zmm19, %zmm5, %zmm5
    vpmaddwd    %zmm19, %zmm6, %zmm6
    vpmaddwd    %zmm19, %zmm7, %zmm7
    vpermb      %zmm4, %zmm21, %zmm4
    vpermb      %zmm5, %zmm22, %zmm5
    vpermb      %zmm6, %zmm23, %zmm6
    vpermb      %zmm7, %zmm20, %zmm7
    valignd     $4, %zmm4, %zmm5, %zmm0
    valignd     $8, %zmm5, %zmm6, %zmm1
    valignd     $12, %zmm6, %zmm7, %zmm2
    \store_op   %zmm0, 0(%rsi)
    \store_op   %zmm1, 64(%rsi)
    \store_op   %zmm2, 128(%rsi)
    .endm

    // Decode a single 64B block -> 48B via masked store (k1 = 0x0000_ffff_ffff_ffff).
    .macro DEC_VBMI_1_MASKED in_off, out_off
    vmovdqu64   \in_off(%rdi), %zmm0
    vmovdqa64   %zmm16, %zmm4
    vpermt2b    %zmm17, %zmm0, %zmm4
    vpternlogd  $0xfe, %zmm0, %zmm4, %zmm31
    vpmaddubsw  %zmm18, %zmm4, %zmm4
    vpmaddwd    %zmm19, %zmm4, %zmm4
    vpermb      %zmm4, %zmm20, %zmm4
    vmovdqu8    %zmm4, \out_off(%rsi){{%k1}}
    .endm

    // Modulo-scheduled 4x2 ping-pong overlapping body (512B -> 384B, ZERO valignd!).
    // Invariant: zmm0..3 hold raw [0..256) on entry and next [512..768) on exit.
    // All 8 overlapping 64B stores land strictly within the 576B span covered by
    // this iteration (384B) + the guaranteed following drain group (192B).
    .macro DEC_VBMI_SWPIPE_8_OVLP
    vmovdqa64   %zmm16, %zmm4
    vmovdqa64   %zmm16, %zmm5
    vmovdqa64   %zmm16, %zmm6
    vmovdqa64   %zmm16, %zmm7
    vpermt2b    %zmm17, %zmm0, %zmm4
    vpermt2b    %zmm17, %zmm1, %zmm5
    vpermt2b    %zmm17, %zmm2, %zmm6
    vpermt2b    %zmm17, %zmm3, %zmm7
    vpternlogd  $0xfe, %zmm0, %zmm4, %zmm30
    vpternlogd  $0xfe, %zmm1, %zmm5, %zmm31
    vpternlogd  $0xfe, %zmm2, %zmm6, %zmm30
    vpternlogd  $0xfe, %zmm3, %zmm7, %zmm31
    vmovdqu64   256(%rdi), %zmm8
    vmovdqu64   320(%rdi), %zmm9
    vmovdqu64   384(%rdi), %zmm10
    vmovdqu64   448(%rdi), %zmm11
    vpmaddubsw  %zmm18, %zmm4, %zmm4
    vpmaddubsw  %zmm18, %zmm5, %zmm5
    vpmaddubsw  %zmm18, %zmm6, %zmm6
    vpmaddubsw  %zmm18, %zmm7, %zmm7
    vpmaddwd    %zmm19, %zmm4, %zmm4
    vpmaddwd    %zmm19, %zmm5, %zmm5
    vpmaddwd    %zmm19, %zmm6, %zmm6
    vpmaddwd    %zmm19, %zmm7, %zmm7
    vpermb      %zmm4, %zmm20, %zmm4
    vpermb      %zmm5, %zmm20, %zmm5
    vpermb      %zmm6, %zmm20, %zmm6
    vpermb      %zmm7, %zmm20, %zmm7
    vmovdqu64   %zmm4, 0(%rsi)
    vmovdqu64   %zmm5, 48(%rsi)
    vmovdqu64   %zmm6, 96(%rsi)
    vmovdqu64   %zmm7, 144(%rsi)
    vmovdqa64   %zmm16, %zmm12
    vmovdqa64   %zmm16, %zmm13
    vmovdqa64   %zmm16, %zmm14
    vmovdqa64   %zmm16, %zmm15
    vpermt2b    %zmm17, %zmm8, %zmm12
    vpermt2b    %zmm17, %zmm9, %zmm13
    vpermt2b    %zmm17, %zmm10, %zmm14
    vpermt2b    %zmm17, %zmm11, %zmm15
    vpternlogd  $0xfe, %zmm8, %zmm12, %zmm30
    vpternlogd  $0xfe, %zmm9, %zmm13, %zmm31
    vpternlogd  $0xfe, %zmm10, %zmm14, %zmm30
    vpternlogd  $0xfe, %zmm11, %zmm15, %zmm31
    vmovdqu64   512(%rdi), %zmm0
    vmovdqu64   576(%rdi), %zmm1
    vmovdqu64   640(%rdi), %zmm2
    vmovdqu64   704(%rdi), %zmm3
    vpmaddubsw  %zmm18, %zmm12, %zmm12
    vpmaddubsw  %zmm18, %zmm13, %zmm13
    vpmaddubsw  %zmm18, %zmm14, %zmm14
    vpmaddubsw  %zmm18, %zmm15, %zmm15
    vpmaddwd    %zmm19, %zmm12, %zmm12
    vpmaddwd    %zmm19, %zmm13, %zmm13
    vpmaddwd    %zmm19, %zmm14, %zmm14
    vpmaddwd    %zmm19, %zmm15, %zmm15
    vpermb      %zmm12, %zmm20, %zmm12
    vpermb      %zmm13, %zmm20, %zmm13
    vpermb      %zmm14, %zmm20, %zmm14
    vpermb      %zmm15, %zmm20, %zmm15
    vmovdqu64   %zmm12, 192(%rsi)
    vmovdqu64   %zmm13, 240(%rsi)
    vmovdqu64   %zmm14, 288(%rsi)
    vmovdqu64   %zmm15, 336(%rsi)
    .endm

    // Compute and store 4 preloaded blocks in zmm0..3 -> 192B (16B spill into next group).
    .macro DEC_VBMI_DRAIN_4_SPILL
    vmovdqa64   %zmm16, %zmm4
    vmovdqa64   %zmm16, %zmm5
    vmovdqa64   %zmm16, %zmm6
    vmovdqa64   %zmm16, %zmm7
    vpermt2b    %zmm17, %zmm0, %zmm4
    vpermt2b    %zmm17, %zmm1, %zmm5
    vpermt2b    %zmm17, %zmm2, %zmm6
    vpermt2b    %zmm17, %zmm3, %zmm7
    vpternlogd  $0xfe, %zmm0, %zmm4, %zmm30
    vpternlogd  $0xfe, %zmm1, %zmm5, %zmm31
    vpternlogd  $0xfe, %zmm2, %zmm6, %zmm30
    vpternlogd  $0xfe, %zmm3, %zmm7, %zmm31
    vpmaddubsw  %zmm18, %zmm4, %zmm4
    vpmaddubsw  %zmm18, %zmm5, %zmm5
    vpmaddubsw  %zmm18, %zmm6, %zmm6
    vpmaddubsw  %zmm18, %zmm7, %zmm7
    vpmaddwd    %zmm19, %zmm4, %zmm4
    vpmaddwd    %zmm19, %zmm5, %zmm5
    vpmaddwd    %zmm19, %zmm6, %zmm6
    vpmaddwd    %zmm19, %zmm7, %zmm7
    vpermb      %zmm4, %zmm20, %zmm4
    vpermb      %zmm5, %zmm20, %zmm5
    vpermb      %zmm6, %zmm20, %zmm6
    vpermb      %zmm7, %zmm20, %zmm7
    vmovdqu64   %zmm4, 0(%rsi)
    vmovdqu64   %zmm5, 48(%rsi)
    vmovdqu64   %zmm6, 96(%rsi)
    vmovdqu64   %zmm7, 144(%rsi)
    .endm

    // Compute and store 4 preloaded blocks in zmm0..3 -> 192B exact (0 spill via k1).
    .macro DEC_VBMI_DRAIN_4_EXACT
    vmovdqa64   %zmm16, %zmm4
    vmovdqa64   %zmm16, %zmm5
    vmovdqa64   %zmm16, %zmm6
    vmovdqa64   %zmm16, %zmm7
    vpermt2b    %zmm17, %zmm0, %zmm4
    vpermt2b    %zmm17, %zmm1, %zmm5
    vpermt2b    %zmm17, %zmm2, %zmm6
    vpermt2b    %zmm17, %zmm3, %zmm7
    vpternlogd  $0xfe, %zmm0, %zmm4, %zmm30
    vpternlogd  $0xfe, %zmm1, %zmm5, %zmm31
    vpternlogd  $0xfe, %zmm2, %zmm6, %zmm30
    vpternlogd  $0xfe, %zmm3, %zmm7, %zmm31
    vpmaddubsw  %zmm18, %zmm4, %zmm4
    vpmaddubsw  %zmm18, %zmm5, %zmm5
    vpmaddubsw  %zmm18, %zmm6, %zmm6
    vpmaddubsw  %zmm18, %zmm7, %zmm7
    vpmaddwd    %zmm19, %zmm4, %zmm4
    vpmaddwd    %zmm19, %zmm5, %zmm5
    vpmaddwd    %zmm19, %zmm6, %zmm6
    vpmaddwd    %zmm19, %zmm7, %zmm7
    vpermb      %zmm4, %zmm20, %zmm4
    vpermb      %zmm5, %zmm20, %zmm5
    vpermb      %zmm6, %zmm20, %zmm6
    vpermb      %zmm7, %zmm20, %zmm7
    vmovdqu64   %zmm4, 0(%rsi)
    vmovdqu64   %zmm5, 48(%rsi)
    vmovdqu64   %zmm6, 96(%rsi)
    vmovdqu8    %zmm7, 144(%rsi){{%k1}}
    .endm

    // =========================================================================
    // Unified cached AVX-512 VBMI decoder (`len >= 64`, `len % 4 == 0`)
    // Modulo-scheduled 4x2 ping-pong overlapping loop (zero valignd) + unified
    // `<256B` remainder + optional `=` / `==` masked padded tail with in-register
    // trailing-bit validation (vptestmb). Zero trailing output spill.
    // Args: rdi = src, rsi = dst, rdx = len, rcx = params, r8 = pad_mode (0/1/2)
    // Returns: -1 = ok, -2 = invalid byte, -3 = invalid trailing padding bits
    // =========================================================================
    YOLOW_FN yolow64_decode_vbmi_any
    mov %r8, %r10                        // r10 = pad_mode (0, 1, or 2)
    vmovdqa64  0(%rcx), %zmm16
    vmovdqa64  64(%rcx), %zmm17
    vmovdqa64  128(%rcx), %zmm18
    vmovdqa64  192(%rcx), %zmm19
    vmovdqa64  256(%rcx), %zmm20
    vpxord     %zmm30, %zmm30, %zmm30
    vpxord     %zmm31, %zmm31, %zmm31
    movabs $0x0000ffffffffffff, %rax
    kmovq  %rax, %k1                     // 48-byte exact mask

    test %r10, %r10
    jz .Ldv_body
    sub $64, %rdx                        // reserve final 64B when padded
.Ldv_body:
    mov %rdx, %r8
    shr $8, %r8                          // r8 = groups = body_len / 256
    and $255, %rdx                       // rdx = rem_bytes = body_len % 256 (0..252)
    // Once working set exits Zen 5's 1 MiB L2 (> 512 KiB encoded = 2048 groups),
    // switch from overlapping stores to 3x64B contiguous non-splitting stores
    // (`DEC_VBMI_4_CONTIG`, eliminating split-line Store Queue stalls on L3 RFO
    // misses):
    // - 512 KiB..2 MiB encoded: +4096B write-intent `prefetchw` (L2-exit RFO window)
    // - > 2 MiB encoded:        pure contiguous stores with no software prefetch
    //   so hardware L2 stream prefetchers avoid STLB/MAB contention on large buffers.
    cmp $2048, %r8
    jbe .Ldv_swpipe_check
    vmovdqa64  320(%rcx), %zmm21
    vmovdqa64  384(%rcx), %zmm22
    vmovdqa64  448(%rcx), %zmm23
    cmp $8192, %r8
    jbe .Ldv_pfw4k_entry
    .p2align 5
.Ldv_contig_nopf_loop:
    DEC_VBMI_4_CONTIG vmovdqu64
    add $256, %rdi
    add $192, %rsi
    dec %r8
    jnz .Ldv_contig_nopf_loop
    jmp .Ldv_tail_dispatch
.Ldv_pfw4k_entry:
    sub $24, %r8
    .p2align 5
.Ldv_pfw4k_loop:
    prefetchw  4096(%rsi)
    prefetchw  4160(%rsi)
    prefetchw  4224(%rsi)
    DEC_VBMI_4_CONTIG vmovdqu64
    add $256, %rdi
    add $192, %rsi
    dec %r8
    jnz .Ldv_pfw4k_loop
    mov $24, %r8

.Ldv_swpipe_check:
    cmp $3, %r8
    jb .Ldv_rem_groups

    // Pipeline prologue: preload first 4 blocks [0..256) into zmm0..3.
    vmovdqu64 0(%rdi), %zmm0
    vmovdqu64 64(%rdi), %zmm1
    vmovdqu64 128(%rdi), %zmm2
    vmovdqu64 192(%rdi), %zmm3

    lea -1(%r8), %r9
    mov %r9, %r8
    shr $1, %r9                          // r9 = swpipe 8-block pairs (>= 1)
    and $1, %r8                          // r8 = extra 256B group after drain (0 or 1)
    .p2align 5
.Ldv_nopf_loop:
    DEC_VBMI_SWPIPE_8_OVLP
    add $512, %rdi
    add $384, %rsi
    dec %r9
    jnz .Ldv_nopf_loop

.Ldv_drain:
    test %r8, %r8
    jz .Ldv_drain_exact
    DEC_VBMI_DRAIN_4_SPILL
    add $256, %rdi
    add $192, %rsi
    jmp .Ldv_rem_groups
.Ldv_drain_exact:
    DEC_VBMI_DRAIN_4_EXACT
    add $256, %rdi
    add $192, %rsi

.Ldv_rem_groups:
    test %r8, %r8
    jz .Ldv_tail_dispatch
.Ldv_rem_group_loop:
    vmovdqu64 0(%rdi), %zmm0
    vmovdqu64 64(%rdi), %zmm1
    vmovdqu64 128(%rdi), %zmm2
    vmovdqu64 192(%rdi), %zmm3
    dec %r8
    jz .Ldv_rem_group_exact
    DEC_VBMI_DRAIN_4_SPILL
    add $256, %rdi
    add $192, %rsi
    jmp .Ldv_rem_group_loop
.Ldv_rem_group_exact:
    DEC_VBMI_DRAIN_4_EXACT
    add $256, %rdi
    add $192, %rsi

.Ldv_tail_dispatch:
    test %r10, %r10
    jnz .Ldv_padded_tail

    // --- Unpadded remainder (`rdx` in 0..252, multiple of 4) ---
    test %rdx, %rdx
    jz .Ldv_check
    cmp $64, %rdx
    jb .Ldv_overlap
.Ldv_rem64_loop:
    DEC_VBMI_1_MASKED 0, 0
    add $64, %rdi
    add $48, %rsi
    sub $64, %rdx
    cmp $64, %rdx
    jae .Ldv_rem64_loop
    test %rdx, %rdx
    jz .Ldv_check

.Ldv_overlap:
    add %rdx, %rdi
    mov %rdx, %rax
    shr $2, %rax
    lea (%rax, %rax, 2), %rax
    add %rax, %rsi
    DEC_VBMI_1_MASKED -64, -48
    jmp .Ldv_check

    // --- Padded remainder (`rdx + 64` in 64..316, ends in `=` or `==`) ---
.Ldv_padded_tail:
    add $64, %rdx
.Ldv_pad_rem64:
    cmp $64, %rdx
    jbe .Ldv_pad_final
    DEC_VBMI_1_MASKED 0, 0
    add $64, %rdi
    add $48, %rsi
    sub $64, %rdx
    jmp .Ldv_pad_rem64

.Ldv_pad_final:
    // rdx in 4..=64 (mult of 4), r10 in (1, 2). Load all_a BEFORE clobbering rcx!
    vmovdqa64  576(%rcx), %zmm0
    mov %rdx, %rcx
    sub %r10, %rcx                       // cl = valid_chars = rdx - pad_mode (2..=63)
    mov $1, %rax
    shl %cl, %rax
    dec %rax
    kmovq %rax, %k2                      // in_mask = (1 << valid_chars) - 1
    vmovdqu8    0(%rdi), %zmm0{{%k2}}
    vmovdqa64   %zmm16, %zmm4
    vpermt2b    %zmm17, %zmm0, %zmm4
    vpternlogd  $0xfe, %zmm0, %zmm4, %zmm31
    vpmaddubsw  %zmm18, %zmm4, %zmm4
    vpmaddwd    %zmm19, %zmm4, %zmm4
    vpermb      %zmm4, %zmm20, %zmm4

    // Check alphabet errors BEFORE trailing-bit check (exact RFC 4648 priority).
    vpord    %zmm30, %zmm31, %zmm31
    vpmovb2m %zmm31, %k0
    kortestq %k0, %k0
    jnz .Ldv_err

    // out_bytes = (rdx / 4) * 3 - pad_mode (1..=47).
    // The trailing padding bits reside in byte `out_bytes` of `zmm4`.
    mov %rdx, %rax
    shr $2, %rax
    lea (%rax, %rax, 2), %rcx
    sub %r10, %rcx                       // cl = out_bytes (1..=47)
    mov $1, %rax
    shl %cl, %rax                        // rax = 1 << out_bytes
    kmovq %rax, %k4
    vptestmb %zmm4, %zmm4, %k3{{%k4}}
    kortestq %k3, %k3
    jnz .Ldv_err_pad
    dec %rax                             // rax = (1 << out_bytes) - 1
    kmovq %rax, %k2
    vmovdqu8 %zmm4, 0(%rsi){{%k2}}
    mov $-1, %rax
    vzeroupper
    ret

.Ldv_check:
    vpord    %zmm30, %zmm31, %zmm31
    vpmovb2m %zmm31, %k0
    kortestq %k0, %k0
    jnz .Ldv_err
.Ldv_done:
    mov $-1, %rax
    vzeroupper
    ret
.Ldv_err:
    mov $-2, %rax
    vzeroupper
    ret
.Ldv_err_pad:
    mov $-3, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_decode_vbmi_any

    // =========================================================================
    // Streaming (64B aligned vmovntdq %zmm) AVX-512 VBMI 4-block decoder
    // Precondition: dst % 64 == 0 (caller aligns any dst % 64 via Bézout peel
    // gcd(3, 64) = 1, 3^-1 ≡ 43 mod 64). Runs 3x64B NT stores + sfence.
    // =========================================================================
    YOLOW_FN yolow64_decode_vbmi4_nt
    test %rdx, %rdx
    jz .Ldvnt_done
    LOAD_VBMI_DEC_CONSTS
    cmp $34, %rdx
    jbe .Ldvnt_loop_nopf
    sub $34, %rdx
    .p2align 5
.Ldvnt_loop_pf:
    prefetcht0 8192(%rdi)
    prefetcht0 8256(%rdi)
    prefetcht0 8320(%rdi)
    prefetcht0 8384(%rdi)
    DEC_VBMI_4_CONTIG vmovntdq
    add $256, %rdi
    add $192, %rsi
    dec %rdx
    jnz .Ldvnt_loop_pf
    mov $34, %rdx
    .p2align 5
.Ldvnt_loop_nopf:
    DEC_VBMI_4_CONTIG vmovntdq
    add $256, %rdi
    add $192, %rsi
    dec %rdx
    jnz .Ldvnt_loop_nopf
    sfence
    vpord    %zmm30, %zmm31, %zmm31
    vpmovb2m %zmm31, %k0
    kortestq %k0, %k0
    jnz .Ldvnt_err
.Ldvnt_done:
    mov $-1, %rax
    vzeroupper
    ret
.Ldvnt_err:
    mov $-2, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_decode_vbmi4_nt

    // =========================================================================
    // Pure AVX-512 VBMI Validator (256B/iter, only 2 ALU ops per 64 bytes!)
    // Args: rdi = src, rsi = groups, rdx = params
    // =========================================================================
    YOLOW_FN yolow64_validate_vbmi4
    test %rsi, %rsi
    jz .Lvv_done
    vmovdqa64  0(%rdx), %zmm16
    vmovdqa64  64(%rdx), %zmm17
    vpxord     %zmm30, %zmm30, %zmm30
    vpxord     %zmm31, %zmm31, %zmm31
    .p2align 5
.Lvv_loop:
    vmovdqu64  0(%rdi), %zmm0
    vmovdqu64  64(%rdi), %zmm1
    vmovdqu64  128(%rdi), %zmm2
    vmovdqu64  192(%rdi), %zmm3
    vmovdqa64  %zmm16, %zmm4
    vmovdqa64  %zmm16, %zmm5
    vmovdqa64  %zmm16, %zmm6
    vmovdqa64  %zmm16, %zmm7
    vpermt2b   %zmm17, %zmm0, %zmm4
    vpermt2b   %zmm17, %zmm1, %zmm5
    vpermt2b   %zmm17, %zmm2, %zmm6
    vpermt2b   %zmm17, %zmm3, %zmm7
    vpternlogd $0xfe, %zmm0, %zmm4, %zmm30
    vpternlogd $0xfe, %zmm1, %zmm5, %zmm31
    vpternlogd $0xfe, %zmm2, %zmm6, %zmm30
    vpternlogd $0xfe, %zmm3, %zmm7, %zmm31
    add $256, %rdi
    dec %rsi
    jnz .Lvv_loop
    vpord    %zmm30, %zmm31, %zmm31
    vpmovb2m %zmm31, %k0
    kortestq %k0, %k0
    jnz .Lvv_err
.Lvv_done:
    mov $-1, %rax
    vzeroupper
    ret
.Lvv_err:
    mov $-2, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_validate_vbmi4

    // =========================================================================
    // Single-pass zero-copy AVX-512 VBMI MIME-76 decoder (76 chars + EOL -> 57B)
    // 4-line fused-tail ZMM loop: 4 lines (304 chars -> 228B) in 5 ZMM blocks!
    // Args: rdi = src, rsi = dst, rdx = max_lines, rcx = params, r8 = crlf
    // =========================================================================
    .macro MIME76_VBMI_4LINES stride
    // Decode 4×64B heads -> bytes [0..48] of each 57-byte output line.
    // Lines 0..2 use full 64B stores (spill lands inside next line); line 3 uses
    // masked 48B store (k1) for zero spill past byte 228.
    vmovdqu64   (0 * \stride)(%rdi), %zmm0
    vmovdqu64   (1 * \stride)(%rdi), %zmm1
    vmovdqu64   (2 * \stride)(%rdi), %zmm2
    vmovdqu64   (3 * \stride)(%rdi), %zmm3
    vmovdqa64   %zmm16, %zmm4
    vmovdqa64   %zmm16, %zmm5
    vmovdqa64   %zmm16, %zmm6
    vmovdqa64   %zmm16, %zmm7
    vpermt2b    %zmm17, %zmm0, %zmm4
    vpermt2b    %zmm17, %zmm1, %zmm5
    vpermt2b    %zmm17, %zmm2, %zmm6
    vpermt2b    %zmm17, %zmm3, %zmm7
    vpternlogd  $0xfe, %zmm0, %zmm4, %zmm31
    vpternlogd  $0xfe, %zmm1, %zmm5, %zmm31
    vpternlogd  $0xfe, %zmm2, %zmm6, %zmm31
    vpternlogd  $0xfe, %zmm3, %zmm7, %zmm31
    vpmaddubsw  %zmm18, %zmm4, %zmm4
    vpmaddubsw  %zmm18, %zmm5, %zmm5
    vpmaddubsw  %zmm18, %zmm6, %zmm6
    vpmaddubsw  %zmm18, %zmm7, %zmm7
    vpmaddwd    %zmm19, %zmm4, %zmm4
    vpmaddwd    %zmm19, %zmm5, %zmm5
    vpmaddwd    %zmm19, %zmm6, %zmm6
    vpmaddwd    %zmm19, %zmm7, %zmm7
    vpermb      %zmm4, %zmm20, %zmm4
    vpermb      %zmm5, %zmm20, %zmm5
    vpermb      %zmm6, %zmm20, %zmm6
    vpermb      %zmm7, %zmm20, %zmm7
    vmovdqu64   %zmm4, 0(%rsi)
    vmovdqu64   %zmm5, 57(%rsi)
    vmovdqu64   %zmm6, 114(%rsi)
    vmovdqu8    %zmm7, 171(%rsi){{%k1}}

    // Fuse all four overlapping 16B tails [60..76) into ONE ZMM!
    vmovdqu         (0 * \stride + 60)(%rdi), %xmm0
    vinserti32x4    $1, (1 * \stride + 60)(%rdi), %zmm0, %zmm0
    vinserti32x4    $2, (2 * \stride + 60)(%rdi), %zmm0, %zmm0
    vinserti32x4    $3, (3 * \stride + 60)(%rdi), %zmm0, %zmm0
    vmovdqa64       %zmm16, %zmm4
    vpermt2b        %zmm17, %zmm0, %zmm4
    vpternlogd      $0xfe, %zmm0, %zmm4, %zmm31
    vpmaddubsw      %zmm18, %zmm4, %zmm4
    vpmaddwd        %zmm19, %zmm4, %zmm4
    vpermb          %zmm4, %zmm24, %zmm4      // pack_lane12: 4×12B at lane starts
    vmovdqu8        %xmm4, 45(%rsi){{%k2}}
    vextracti32x4   $1, %zmm4, %xmm5
    vmovdqu8        %xmm5, 102(%rsi){{%k2}}
    vextracti32x4   $2, %zmm4, %xmm6
    vmovdqu8        %xmm6, 159(%rsi){{%k2}}
    vextracti32x4   $3, %zmm4, %xmm7
    vmovdqu8        %xmm7, 216(%rsi){{%k2}}
    .endm

    .macro MIME76_VBMI_1LINE
    DEC_VBMI_1_MASKED 0, 0
    vmovdqa64   %zmm25, %zmm0            // pre-fill upper 48B with 'A'
    vmovdqu8    60(%rdi), %zmm0{{%k3}}   // merge low 16B tail
    vmovdqa64   %zmm16, %zmm4
    vpermt2b    %zmm17, %zmm0, %zmm4
    vpternlogd  $0xfe, %zmm0, %zmm4, %zmm31
    vpmaddubsw  %zmm18, %zmm4, %zmm4
    vpmaddwd    %zmm19, %zmm4, %zmm4
    vpermb      %zmm4, %zmm20, %zmm4
    vmovdqu8    %xmm4, 45(%rsi){{%k2}}
    .endm

    YOLOW_FN yolow64_decode_mime76_vbmi
    xor %r9, %r9
    test %rdx, %rdx
    jz .Lm76v_ret
    vmovdqa64  0(%rcx), %zmm16
    vmovdqa64  64(%rcx), %zmm17
    vmovdqa64  128(%rcx), %zmm18
    vmovdqa64  192(%rcx), %zmm19
    vmovdqa64  256(%rcx), %zmm20
    vmovdqa64  512(%rcx), %zmm24         // pack_lane12
    vmovdqa64  576(%rcx), %zmm25         // all_a
    vpxord     %zmm31, %zmm31, %zmm31
    movabs $0x0000ffffffffffff, %rax
    kmovq  %rax, %k1                     // 48-byte mask
    mov    $0x0fff, %eax
    kmovw  %eax, %k2                     // 12-byte mask
    mov    $0xffff, %eax
    kmovw  %eax, %k3                     // 16-byte mask

    test %r8, %r8
    jz .Lm76v_lf_check

    // --- CRLF (stride 78) ---
    cmp $4, %rdx
    jb .Lm76v_crlf_1
    .p2align 5
.Lm76v_crlf_4:
    cmpw $0x0a0d, 76(%rdi)
    jne .Lm76v_done
    cmpw $0x0a0d, 154(%rdi)
    jne .Lm76v_crlf_1
    cmpw $0x0a0d, 232(%rdi)
    jne .Lm76v_crlf_1
    cmpw $0x0a0d, 310(%rdi)
    jne .Lm76v_crlf_1
    MIME76_VBMI_4LINES 78
    add $312, %rdi
    add $228, %rsi
    add $4, %r9
    sub $4, %rdx
    cmp $4, %rdx
    jae .Lm76v_crlf_4
    test %rdx, %rdx
    jz .Lm76v_done
.Lm76v_crlf_1:
    cmpw $0x0a0d, 76(%rdi)
    jne .Lm76v_done
    MIME76_VBMI_1LINE
    add $78, %rdi
    add $57, %rsi
    inc %r9
    dec %rdx
    jnz .Lm76v_crlf_1
    jmp .Lm76v_done

    // --- LF (stride 77) ---
.Lm76v_lf_check:
    cmp $4, %rdx
    jb .Lm76v_lf_1
    .p2align 5
.Lm76v_lf_4:
    cmpb $0x0a, 76(%rdi)
    jne .Lm76v_done
    cmpb $0x0a, 153(%rdi)
    jne .Lm76v_lf_1
    cmpb $0x0a, 230(%rdi)
    jne .Lm76v_lf_1
    cmpb $0x0a, 307(%rdi)
    jne .Lm76v_lf_1
    MIME76_VBMI_4LINES 77
    add $308, %rdi
    add $228, %rsi
    add $4, %r9
    sub $4, %rdx
    cmp $4, %rdx
    jae .Lm76v_lf_4
    test %rdx, %rdx
    jz .Lm76v_done
.Lm76v_lf_1:
    cmpb $0x0a, 76(%rdi)
    jne .Lm76v_done
    MIME76_VBMI_1LINE
    add $77, %rdi
    add $57, %rsi
    inc %r9
    dec %rdx
    jnz .Lm76v_lf_1

.Lm76v_done:
    vpmovb2m %zmm31, %k0
    kortestq %k0, %k0
    jnz .Lm76v_err
.Lm76v_ret:
    mov %r9, %rax
    vzeroupper
    ret
.Lm76v_err:
    mov $-1, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_decode_mime76_vbmi

    // =========================================================================
    // Single-pass zero-copy AVX-512 VBMI PEM-64 decoder (64 chars + EOL -> 48B)
    // 4-line loop uses exact 3x64B contiguous valignd stores (zero spill!).
    // Args: rdi = src, rsi = dst, rdx = max_lines, rcx = params, r8 = crlf
    // =========================================================================
    .macro PEM64_VBMI_4LINES stride
    vmovdqu64   (0 * \stride)(%rdi), %zmm0
    vmovdqu64   (1 * \stride)(%rdi), %zmm1
    vmovdqu64   (2 * \stride)(%rdi), %zmm2
    vmovdqu64   (3 * \stride)(%rdi), %zmm3
    vmovdqa64   %zmm16, %zmm4
    vmovdqa64   %zmm16, %zmm5
    vmovdqa64   %zmm16, %zmm6
    vmovdqa64   %zmm16, %zmm7
    vpermt2b    %zmm17, %zmm0, %zmm4
    vpermt2b    %zmm17, %zmm1, %zmm5
    vpermt2b    %zmm17, %zmm2, %zmm6
    vpermt2b    %zmm17, %zmm3, %zmm7
    vpternlogd  $0xfe, %zmm0, %zmm4, %zmm31
    vpternlogd  $0xfe, %zmm1, %zmm5, %zmm31
    vpternlogd  $0xfe, %zmm2, %zmm6, %zmm31
    vpternlogd  $0xfe, %zmm3, %zmm7, %zmm31
    vpmaddubsw  %zmm18, %zmm4, %zmm4
    vpmaddubsw  %zmm18, %zmm5, %zmm5
    vpmaddubsw  %zmm18, %zmm6, %zmm6
    vpmaddubsw  %zmm18, %zmm7, %zmm7
    vpmaddwd    %zmm19, %zmm4, %zmm4
    vpmaddwd    %zmm19, %zmm5, %zmm5
    vpmaddwd    %zmm19, %zmm6, %zmm6
    vpmaddwd    %zmm19, %zmm7, %zmm7
    vpermb      %zmm4, %zmm21, %zmm4
    vpermb      %zmm5, %zmm22, %zmm5
    vpermb      %zmm6, %zmm23, %zmm6
    vpermb      %zmm7, %zmm20, %zmm7
    valignd     $4, %zmm4, %zmm5, %zmm0
    valignd     $8, %zmm5, %zmm6, %zmm1
    valignd     $12, %zmm6, %zmm7, %zmm2
    vmovdqu64   %zmm0, 0(%rsi)
    vmovdqu64   %zmm1, 64(%rsi)
    vmovdqu64   %zmm2, 128(%rsi)
    .endm

    YOLOW_FN yolow64_decode_pem64_vbmi
    xor %r9, %r9
    test %rdx, %rdx
    jz .Lp64v_ret
    LOAD_VBMI_DEC_CONSTS
    movabs $0x0000ffffffffffff, %rax
    kmovq  %rax, %k1

    test %r8, %r8
    jz .Lp64v_lf_check

    // --- CRLF (stride 66) ---
    cmp $4, %rdx
    jb .Lp64v_crlf_1
    .p2align 5
.Lp64v_crlf_4:
    cmpw $0x0a0d, 64(%rdi)
    jne .Lp64v_done
    cmpw $0x0a0d, 130(%rdi)
    jne .Lp64v_crlf_1
    cmpw $0x0a0d, 196(%rdi)
    jne .Lp64v_crlf_1
    cmpw $0x0a0d, 262(%rdi)
    jne .Lp64v_crlf_1
    PEM64_VBMI_4LINES 66
    add $264, %rdi
    add $192, %rsi
    add $4, %r9
    sub $4, %rdx
    cmp $4, %rdx
    jae .Lp64v_crlf_4
    test %rdx, %rdx
    jz .Lp64v_done
.Lp64v_crlf_1:
    cmpw $0x0a0d, 64(%rdi)
    jne .Lp64v_done
    DEC_VBMI_1_MASKED 0, 0
    add $66, %rdi
    add $48, %rsi
    inc %r9
    dec %rdx
    jnz .Lp64v_crlf_1
    jmp .Lp64v_done

    // --- LF (stride 65) ---
.Lp64v_lf_check:
    cmp $4, %rdx
    jb .Lp64v_lf_1
    .p2align 5
.Lp64v_lf_4:
    cmpb $0x0a, 64(%rdi)
    jne .Lp64v_done
    cmpb $0x0a, 129(%rdi)
    jne .Lp64v_lf_1
    cmpb $0x0a, 194(%rdi)
    jne .Lp64v_lf_1
    cmpb $0x0a, 259(%rdi)
    jne .Lp64v_lf_1
    PEM64_VBMI_4LINES 65
    add $260, %rdi
    add $192, %rsi
    add $4, %r9
    sub $4, %rdx
    cmp $4, %rdx
    jae .Lp64v_lf_4
    test %rdx, %rdx
    jz .Lp64v_done
.Lp64v_lf_1:
    cmpb $0x0a, 64(%rdi)
    jne .Lp64v_done
    DEC_VBMI_1_MASKED 0, 0
    add $65, %rdi
    add $48, %rsi
    inc %r9
    dec %rdx
    jnz .Lp64v_lf_1

.Lp64v_done:
    vpmovb2m %zmm31, %k0
    kortestq %k0, %k0
    jnz .Lp64v_err
.Lp64v_ret:
    mov %r9, %rax
    vzeroupper
    ret
.Lp64v_err:
    mov $-1, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_decode_pem64_vbmi
"#
);
