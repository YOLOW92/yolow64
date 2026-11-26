//! Hand-scheduled x86-64 System V AVX-512 BW/VL (no-VBMI) assembly kernels
//! for Base64 decoding and bulk validation.
//!
//! Targets CPUs with `avx512f + avx512bw + avx512vl` but without `avx512vbmi`
//! (e.g., Intel Skylake-SP / Cascade Lake / Cooper Lake). Widens the De Morgan
//! `vpandn` + `vpminub 63` / `vpcmpgtb 94` decoder to 512-bit ZMM, fusing
//! `err |= (~V) & H` into a single `vpternlogd $0xf2` and compacting 4×48B
//! into 3 contiguous 64-byte stores via `vpermd` + `valignd` (zero spill).

const fn membership(url: bool) -> [u8; 16] {
    let mut table = [0; 16];
    let mut byte = 0u8;
    while byte < 128 {
        if (byte >= b'A' && byte <= b'Z')
            || (byte >= b'a' && byte <= b'z')
            || (byte >= b'0' && byte <= b'9')
            || (!url && (byte == b'+' || byte == b'/'))
            || (url && (byte == b'-' || byte == b'_'))
        {
            table[(byte & 15) as usize] |= 1 << (byte >> 4);
        }
        byte += 1;
    }
    table
}

const fn repeat16_64(bytes: [u8; 16]) -> [u8; 64] {
    let mut out = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        out[i] = bytes[i & 15];
        i += 1;
    }
    out
}

const HIGH_LUT_DM: [u8; 16] = [
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
];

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

#[repr(C, align(64))]
pub(super) struct DecodeBwParams {
    mask0f: [u8; 64],     // offset 0
    low_lut: [u8; 64],    // offset 64
    high_lut: [u8; 64],   // offset 128
    roll_lut: [u8; 64],   // offset 192
    extra: [u8; 64],      // offset 256 (63 for std vpminub, 94 for url vpcmpgtb)
    ones: [u8; 64],       // offset 320
    pair: [u8; 64],       // offset 384
    quad: [u8; 64],       // offset 448
    pack16: [u8; 64],     // offset 512
    perm_lo48: [u32; 16], // offset 576
    perm_g0: [u32; 16],   // offset 640
    perm_g1: [u32; 16],   // offset 704
    perm_g2: [u32; 16],   // offset 768
}

const fn make_bw_decode_params(url: bool) -> DecodeBwParams {
    let mut pair = [0u8; 64];
    let mut i = 0;
    while i < 32 {
        pair[i * 2] = 0x40;
        pair[i * 2 + 1] = 0x01;
        i += 1;
    }
    let mut quad = [0u8; 64];
    let mut i = 0;
    while i < 16 {
        quad[i * 4] = 0x00;
        quad[i * 4 + 1] = 0x10;
        quad[i * 4 + 2] = 0x01;
        quad[i * 4 + 3] = 0x00;
        i += 1;
    }
    DecodeBwParams {
        mask0f: [0x0f; 64],
        low_lut: repeat16_64(membership(url)),
        high_lut: repeat16_64(HIGH_LUT_DM),
        roll_lut: repeat16_64(if url { ROLL_URL_SPLIT } else { ROLL_STD_MINUB }),
        extra: [if url { 94 } else { 63 }; 64],
        ones: [1; 64],
        pair,
        quad,
        pack16: repeat16_64([2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 128, 128, 128, 128]),
        perm_lo48: [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0, 0, 0, 0],
        perm_g0: [0, 0, 0, 0, 0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14],
        perm_g1: [0, 1, 2, 4, 0, 0, 0, 0, 5, 6, 8, 9, 10, 12, 13, 14],
        perm_g2: [0, 1, 2, 4, 5, 6, 8, 9, 0, 0, 0, 0, 10, 12, 13, 14],
    }
}

pub(super) static STD_BW_DEC_PARAMS: DecodeBwParams = make_bw_decode_params(false);
pub(super) static URL_BW_DEC_PARAMS: DecodeBwParams = make_bw_decode_params(true);

unsafe extern "sysv64" {
    /// Decode `groups * 256` Standard Base64 bytes -> `groups * 192` bytes
    /// using AVX-512 BW/VL cached contiguous 64-byte stores (zero trailing spill).
    #[allow(dead_code)]
    pub(super) fn yolow64_decode_bw_std4(
        src: *const u8,
        dst: *mut u8,
        groups: usize,
        params: *const DecodeBwParams,
    ) -> usize;

    /// Non-temporal streaming variant of `yolow64_decode_bw_std4` (`dst` 16B aligned).
    #[allow(dead_code)]
    pub(super) fn yolow64_decode_bw_std4_nt(
        src: *const u8,
        dst: *mut u8,
        groups: usize,
        params: *const DecodeBwParams,
    ) -> usize;

    /// Decode `groups * 256` URL-safe Base64 bytes -> `groups * 192` bytes
    /// using AVX-512 BW/VL cached contiguous 64-byte stores (zero trailing spill).
    #[allow(dead_code)]
    pub(super) fn yolow64_decode_bw_url4(
        src: *const u8,
        dst: *mut u8,
        groups: usize,
        params: *const DecodeBwParams,
    ) -> usize;

    /// Non-temporal streaming variant of `yolow64_decode_bw_url4` (`dst` 16B aligned).
    #[allow(dead_code)]
    pub(super) fn yolow64_decode_bw_url4_nt(
        src: *const u8,
        dst: *mut u8,
        groups: usize,
        params: *const DecodeBwParams,
    ) -> usize;

    /// Validate `groups * 256` Base64 bytes using AVX-512 BW/VL De Morgan `vpternlogd`.
    #[allow(dead_code)]
    pub(super) fn yolow64_validate_bw4(
        src: *const u8,
        groups: usize,
        params: *const DecodeBwParams,
    ) -> usize;
}

x86_global_asm!(
    r#"
    // =========================================================================
    // AVX-512 BW/VL Decode constants
    //   zmm16 = mask0f     zmm17 = low_lut    zmm18 = high_lut
    //   zmm19 = roll_lut   zmm20 = extra      zmm21 = ones
    //   zmm22 = pair       zmm23 = quad       zmm24 = pack16
    //   zmm25 = perm_lo48  zmm26 = perm_g0    zmm27 = perm_g1
    //   zmm28 = perm_g2    zmm31 = error accumulator
    // =========================================================================
    .macro LOAD_BW_DEC_CONSTS
    vmovdqa64  0(%rcx), %zmm16
    vmovdqa64  64(%rcx), %zmm17
    vmovdqa64  128(%rcx), %zmm18
    vmovdqa64  192(%rcx), %zmm19
    vmovdqa64  256(%rcx), %zmm20
    vmovdqa64  320(%rcx), %zmm21
    vmovdqa64  384(%rcx), %zmm22
    vmovdqa64  448(%rcx), %zmm23
    vmovdqa64  512(%rcx), %zmm24
    vmovdqa64  576(%rcx), %zmm25
    vmovdqa64  640(%rcx), %zmm26
    vmovdqa64  704(%rcx), %zmm27
    vmovdqa64  768(%rcx), %zmm28
    vpxord     %zmm31, %zmm31, %zmm31
    .endm

    // Decode two Standard ZMM blocks in (r0, r1) into (r0, r1) using perm regs (p0, p1).
    .macro BW_STD_PAIR r0, r1, p0, p1
    vpshufb    %zmm\r0, %zmm17, %zmm4
    vpsrlw     $4, %zmm\r0, %zmm2
    vpsrlw     $4, %zmm\r1, %zmm3
    vpshufb    %zmm\r1, %zmm17, %zmm6
    vpandd     %zmm16, %zmm2, %zmm2
    vpandd     %zmm16, %zmm3, %zmm3
    vpshufb    %zmm2, %zmm18, %zmm5
    vpshufb    %zmm3, %zmm18, %zmm7
    vpternlogd $0xf2, %zmm5, %zmm4, %zmm31
    vpternlogd $0xf2, %zmm7, %zmm6, %zmm31
    vpshufb    %zmm2, %zmm19, %zmm2
    vpshufb    %zmm3, %zmm19, %zmm3
    vpaddb     %zmm\r0, %zmm2, %zmm\r0
    vpaddb     %zmm\r1, %zmm3, %zmm\r1
    vpminub    %zmm20, %zmm\r0, %zmm\r0
    vpminub    %zmm20, %zmm\r1, %zmm\r1
    vpmaddubsw %zmm22, %zmm\r0, %zmm\r0
    vpmaddubsw %zmm22, %zmm\r1, %zmm\r1
    vpmaddwd   %zmm23, %zmm\r0, %zmm\r0
    vpmaddwd   %zmm23, %zmm\r1, %zmm\r1
    vpshufb    %zmm24, %zmm\r0, %zmm\r0
    vpshufb    %zmm24, %zmm\r1, %zmm\r1
    vpermd     %zmm\r0, %zmm\p0, %zmm\r0
    vpermd     %zmm\r1, %zmm\p1, %zmm\r1
    .endm

    // Decode single Standard 64B block -> 48B masked store (k1 = 48 bits).
    .macro BW_STD_1_MASKED
    vmovdqu64  0(%rdi), %zmm0
    vpshufb    %zmm0, %zmm17, %zmm4
    vpsrlw     $4, %zmm0, %zmm2
    vpandd     %zmm16, %zmm2, %zmm2
    vpshufb    %zmm2, %zmm18, %zmm5
    vpternlogd $0xf2, %zmm5, %zmm4, %zmm31
    vpshufb    %zmm2, %zmm19, %zmm2
    vpaddb     %zmm0, %zmm2, %zmm0
    vpminub    %zmm20, %zmm0, %zmm0
    vpmaddubsw %zmm22, %zmm0, %zmm0
    vpmaddwd   %zmm23, %zmm0, %zmm0
    vpshufb    %zmm24, %zmm0, %zmm0
    vpermd     %zmm0, %zmm25, %zmm0
    vmovdqu8   %zmm0, 0(%rsi){{%k1}}
    .endm

    // Decode two URL-safe ZMM blocks in (r0, r1) into (r0, r1) using perm regs (p0, p1).
    .macro BW_URL_PAIR r0, r1, p0, p1
    vpshufb    %zmm\r0, %zmm17, %zmm4
    vpsrlw     $4, %zmm\r0, %zmm2
    vpsrlw     $4, %zmm\r1, %zmm3
    vpshufb    %zmm\r1, %zmm17, %zmm6
    vpandd     %zmm16, %zmm2, %zmm2
    vpandd     %zmm16, %zmm3, %zmm3
    vpshufb    %zmm2, %zmm18, %zmm5
    vpshufb    %zmm3, %zmm18, %zmm7
    vpternlogd $0xf2, %zmm5, %zmm4, %zmm31
    vpternlogd $0xf2, %zmm7, %zmm6, %zmm31
    vpcmpgtb   %zmm20, %zmm\r0, %k2
    vpcmpgtb   %zmm20, %zmm\r1, %k3
    vpaddb     %zmm21, %zmm2, %zmm2{{%k2}}
    vpaddb     %zmm21, %zmm3, %zmm3{{%k3}}
    vpshufb    %zmm2, %zmm19, %zmm2
    vpshufb    %zmm3, %zmm19, %zmm3
    vpaddb     %zmm\r0, %zmm2, %zmm\r0
    vpaddb     %zmm\r1, %zmm3, %zmm\r1
    vpmaddubsw %zmm22, %zmm\r0, %zmm\r0
    vpmaddubsw %zmm22, %zmm\r1, %zmm\r1
    vpmaddwd   %zmm23, %zmm\r0, %zmm\r0
    vpmaddwd   %zmm23, %zmm\r1, %zmm\r1
    vpshufb    %zmm24, %zmm\r0, %zmm\r0
    vpshufb    %zmm24, %zmm\r1, %zmm\r1
    vpermd     %zmm\r0, %zmm\p0, %zmm\r0
    vpermd     %zmm\r1, %zmm\p1, %zmm\r1
    .endm

    // Decode single URL-safe 64B block -> 48B masked store (k1 = 48 bits).
    .macro BW_URL_1_MASKED
    vmovdqu64  0(%rdi), %zmm0
    vpshufb    %zmm0, %zmm17, %zmm4
    vpsrlw     $4, %zmm0, %zmm2
    vpandd     %zmm16, %zmm2, %zmm2
    vpshufb    %zmm2, %zmm18, %zmm5
    vpternlogd $0xf2, %zmm5, %zmm4, %zmm31
    vpcmpgtb   %zmm20, %zmm0, %k2
    vpaddb     %zmm21, %zmm2, %zmm2{{%k2}}
    vpshufb    %zmm2, %zmm19, %zmm2
    vpaddb     %zmm0, %zmm2, %zmm0
    vpmaddubsw %zmm22, %zmm0, %zmm0
    vpmaddwd   %zmm23, %zmm0, %zmm0
    vpshufb    %zmm24, %zmm0, %zmm0
    vpermd     %zmm0, %zmm25, %zmm0
    vmovdqu8   %zmm0, 0(%rsi){{%k1}}
    .endm

    // Align 4 decoded blocks in zmm8..zmm11 and write 3 contiguous 64B stores.
    .macro BW_STORE_3 store_op
    valignd    $4, %zmm8, %zmm9, %zmm0
    valignd    $8, %zmm9, %zmm10, %zmm1
    valignd    $12, %zmm10, %zmm11, %zmm2
    \store_op  %zmm0, 0(%rsi)
    \store_op  %zmm1, 64(%rsi)
    \store_op  %zmm2, 128(%rsi)
    .endm

    // =========================================================================
    // Standard Base64 — AVX-512 BW/VL cached 4-block loop (zero spill)
    // =========================================================================
    YOLOW_FN yolow64_decode_bw_std4
    test %rdx, %rdx
    jz .Ldbws_done
    LOAD_BW_DEC_CONSTS
    cmp $2048, %rdx
    jbe .Ldbws_loop
    sub $9, %rdx
    .p2align 5
.Ldbws_pf_loop:
    prefetcht0 2048(%rdi)
    prefetcht0 2112(%rdi)
    prefetcht0 2176(%rdi)
    prefetcht0 2240(%rdi)
    vmovdqu64  0(%rdi), %zmm8
    vmovdqu64  64(%rdi), %zmm9
    vmovdqu64  128(%rdi), %zmm10
    vmovdqu64  192(%rdi), %zmm11
    BW_STD_PAIR 8, 9, 26, 27
    BW_STD_PAIR 10, 11, 28, 25
    BW_STORE_3 vmovdqu64
    add $256, %rdi
    add $192, %rsi
    dec %rdx
    jnz .Ldbws_pf_loop
    mov $9, %rdx
    .p2align 5
.Ldbws_loop:
    vmovdqu64  0(%rdi), %zmm8
    vmovdqu64  64(%rdi), %zmm9
    vmovdqu64  128(%rdi), %zmm10
    vmovdqu64  192(%rdi), %zmm11
    BW_STD_PAIR 8, 9, 26, 27
    BW_STD_PAIR 10, 11, 28, 25
    BW_STORE_3 vmovdqu64
    add $256, %rdi
    add $192, %rsi
    dec %rdx
    jnz .Ldbws_loop
    vptestmd %zmm31, %zmm31, %k0
    kortestw %k0, %k0
    jnz .Ldbws_err
.Ldbws_done:
    mov $-1, %rax
    vzeroupper
    ret
.Ldbws_err:
    mov $-2, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_decode_bw_std4

    // =========================================================================
    // Standard Base64 — AVX-512 BW/VL non-temporal streaming 4-block loop
    // =========================================================================
    YOLOW_FN yolow64_decode_bw_std4_nt
    test %rdx, %rdx
    jz .Ldbwsnt_done
    LOAD_BW_DEC_CONSTS
    movabs $0x0000ffffffffffff, %rax
    kmovq  %rax, %k1

    shl $2, %rdx
    mov %rsi, %r8
    and $63, %r8
    shr $4, %r8
    jz .Ldbwsnt_aligned
    sub %r8, %rdx
.Ldbwsnt_peel:
    BW_STD_1_MASKED
    add $64, %rdi
    add $48, %rsi
    dec %r8
    jnz .Ldbwsnt_peel

.Ldbwsnt_aligned:
    mov %rdx, %r9
    shr $2, %r9
    and $3, %rdx
    test %r9, %r9
    jz .Ldbwsnt_fence
    cmp $17, %r9
    jbe .Ldbwsnt_loop_nopf
    sub $17, %r9
    .p2align 5
.Ldbwsnt_loop_pf:
    prefetcht0 4096(%rdi)
    prefetcht0 4160(%rdi)
    prefetcht0 4224(%rdi)
    prefetcht0 4288(%rdi)
    vmovdqu64  0(%rdi), %zmm8
    vmovdqu64  64(%rdi), %zmm9
    vmovdqu64  128(%rdi), %zmm10
    vmovdqu64  192(%rdi), %zmm11
    BW_STD_PAIR 8, 9, 26, 27
    BW_STD_PAIR 10, 11, 28, 25
    BW_STORE_3 vmovntdq
    add $256, %rdi
    add $192, %rsi
    dec %r9
    jnz .Ldbwsnt_loop_pf
    mov $17, %r9
    .p2align 5
.Ldbwsnt_loop_nopf:
    vmovdqu64  0(%rdi), %zmm8
    vmovdqu64  64(%rdi), %zmm9
    vmovdqu64  128(%rdi), %zmm10
    vmovdqu64  192(%rdi), %zmm11
    BW_STD_PAIR 8, 9, 26, 27
    BW_STD_PAIR 10, 11, 28, 25
    BW_STORE_3 vmovntdq
    add $256, %rdi
    add $192, %rsi
    dec %r9
    jnz .Ldbwsnt_loop_nopf

.Ldbwsnt_fence:
    sfence
    test %rdx, %rdx
    jz .Ldbwsnt_check
.Ldbwsnt_tail:
    BW_STD_1_MASKED
    add $64, %rdi
    add $48, %rsi
    dec %rdx
    jnz .Ldbwsnt_tail

.Ldbwsnt_check:
    vptestmd %zmm31, %zmm31, %k0
    kortestw %k0, %k0
    jnz .Ldbwsnt_err
.Ldbwsnt_done:
    mov $-1, %rax
    vzeroupper
    ret
.Ldbwsnt_err:
    mov $-2, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_decode_bw_std4_nt

    // =========================================================================
    // URL-safe Base64 — AVX-512 BW/VL cached 4-block loop (zero spill)
    // =========================================================================
    YOLOW_FN yolow64_decode_bw_url4
    test %rdx, %rdx
    jz .Ldbwu_done
    LOAD_BW_DEC_CONSTS
    cmp $2048, %rdx
    jbe .Ldbwu_loop
    sub $9, %rdx
    .p2align 5
.Ldbwu_pf_loop:
    prefetcht0 2048(%rdi)
    prefetcht0 2112(%rdi)
    prefetcht0 2176(%rdi)
    prefetcht0 2240(%rdi)
    vmovdqu64  0(%rdi), %zmm8
    vmovdqu64  64(%rdi), %zmm9
    vmovdqu64  128(%rdi), %zmm10
    vmovdqu64  192(%rdi), %zmm11
    BW_URL_PAIR 8, 9, 26, 27
    BW_URL_PAIR 10, 11, 28, 25
    BW_STORE_3 vmovdqu64
    add $256, %rdi
    add $192, %rsi
    dec %rdx
    jnz .Ldbwu_pf_loop
    mov $9, %rdx
    .p2align 5
.Ldbwu_loop:
    vmovdqu64  0(%rdi), %zmm8
    vmovdqu64  64(%rdi), %zmm9
    vmovdqu64  128(%rdi), %zmm10
    vmovdqu64  192(%rdi), %zmm11
    BW_URL_PAIR 8, 9, 26, 27
    BW_URL_PAIR 10, 11, 28, 25
    BW_STORE_3 vmovdqu64
    add $256, %rdi
    add $192, %rsi
    dec %rdx
    jnz .Ldbwu_loop
    vptestmd %zmm31, %zmm31, %k0
    kortestw %k0, %k0
    jnz .Ldbwu_err
.Ldbwu_done:
    mov $-1, %rax
    vzeroupper
    ret
.Ldbwu_err:
    mov $-2, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_decode_bw_url4

    // =========================================================================
    // URL-safe Base64 — AVX-512 BW/VL non-temporal streaming 4-block loop
    // =========================================================================
    YOLOW_FN yolow64_decode_bw_url4_nt
    test %rdx, %rdx
    jz .Ldbwunt_done
    LOAD_BW_DEC_CONSTS
    movabs $0x0000ffffffffffff, %rax
    kmovq  %rax, %k1

    shl $2, %rdx
    mov %rsi, %r8
    and $63, %r8
    shr $4, %r8
    jz .Ldbwunt_aligned
    sub %r8, %rdx
.Ldbwunt_peel:
    BW_URL_1_MASKED
    add $64, %rdi
    add $48, %rsi
    dec %r8
    jnz .Ldbwunt_peel

.Ldbwunt_aligned:
    mov %rdx, %r9
    shr $2, %r9
    and $3, %rdx
    test %r9, %r9
    jz .Ldbwunt_fence
    cmp $17, %r9
    jbe .Ldbwunt_loop_nopf
    sub $17, %r9
    .p2align 5
.Ldbwunt_loop_pf:
    prefetcht0 4096(%rdi)
    prefetcht0 4160(%rdi)
    prefetcht0 4224(%rdi)
    prefetcht0 4288(%rdi)
    vmovdqu64  0(%rdi), %zmm8
    vmovdqu64  64(%rdi), %zmm9
    vmovdqu64  128(%rdi), %zmm10
    vmovdqu64  192(%rdi), %zmm11
    BW_URL_PAIR 8, 9, 26, 27
    BW_URL_PAIR 10, 11, 28, 25
    BW_STORE_3 vmovntdq
    add $256, %rdi
    add $192, %rsi
    dec %r9
    jnz .Ldbwunt_loop_pf
    mov $17, %r9
    .p2align 5
.Ldbwunt_loop_nopf:
    vmovdqu64  0(%rdi), %zmm8
    vmovdqu64  64(%rdi), %zmm9
    vmovdqu64  128(%rdi), %zmm10
    vmovdqu64  192(%rdi), %zmm11
    BW_URL_PAIR 8, 9, 26, 27
    BW_URL_PAIR 10, 11, 28, 25
    BW_STORE_3 vmovntdq
    add $256, %rdi
    add $192, %rsi
    dec %r9
    jnz .Ldbwunt_loop_nopf

.Ldbwunt_fence:
    sfence
    test %rdx, %rdx
    jz .Ldbwunt_check
.Ldbwunt_tail:
    BW_URL_1_MASKED
    add $64, %rdi
    add $48, %rsi
    dec %rdx
    jnz .Ldbwunt_tail

.Ldbwunt_check:
    vptestmd %zmm31, %zmm31, %k0
    kortestw %k0, %k0
    jnz .Ldbwunt_err
.Ldbwunt_done:
    mov $-1, %rax
    vzeroupper
    ret
.Ldbwunt_err:
    mov $-2, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_decode_bw_url4_nt

    // =========================================================================
    // Pure AVX-512 BW/VL Validator (256B/iter, De Morgan vpternlogd $0xf2)
    // Args: rdi = src, rsi = groups, rdx = params
    // =========================================================================
    YOLOW_FN yolow64_validate_bw4
    test %rsi, %rsi
    jz .Lvbw_done
    vmovdqa64  0(%rdx), %zmm16
    vmovdqa64  64(%rdx), %zmm17
    vmovdqa64  128(%rdx), %zmm18
    vpxord     %zmm31, %zmm31, %zmm31
    .p2align 5
.Lvbw_loop:
    vmovdqu64  0(%rdi), %zmm0
    vmovdqu64  64(%rdi), %zmm1
    vpshufb    %zmm0, %zmm17, %zmm4
    vpsrlw     $4, %zmm0, %zmm2
    vpsrlw     $4, %zmm1, %zmm3
    vpshufb    %zmm1, %zmm17, %zmm6
    vpandd     %zmm16, %zmm2, %zmm2
    vpandd     %zmm16, %zmm3, %zmm3
    vpshufb    %zmm2, %zmm18, %zmm5
    vpshufb    %zmm3, %zmm18, %zmm7
    vpternlogd $0xf2, %zmm5, %zmm4, %zmm31
    vpternlogd $0xf2, %zmm7, %zmm6, %zmm31

    vmovdqu64  128(%rdi), %zmm0
    vmovdqu64  192(%rdi), %zmm1
    vpshufb    %zmm0, %zmm17, %zmm4
    vpsrlw     $4, %zmm0, %zmm2
    vpsrlw     $4, %zmm1, %zmm3
    vpshufb    %zmm1, %zmm17, %zmm6
    vpandd     %zmm16, %zmm2, %zmm2
    vpandd     %zmm16, %zmm3, %zmm3
    vpshufb    %zmm2, %zmm18, %zmm5
    vpshufb    %zmm3, %zmm18, %zmm7
    vpternlogd $0xf2, %zmm5, %zmm4, %zmm31
    vpternlogd $0xf2, %zmm7, %zmm6, %zmm31

    add $256, %rdi
    dec %rsi
    jnz .Lvbw_loop
    vptestmd %zmm31, %zmm31, %k0
    kortestw %k0, %k0
    jnz .Lvbw_err
.Lvbw_done:
    mov $-1, %rax
    vzeroupper
    ret
.Lvbw_err:
    mov $-2, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_validate_bw4
"#
);
