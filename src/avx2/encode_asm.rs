//! Hand-scheduled x86-64 System V AVX2 assembly kernels for Base64 encoding.
//!
//! Uses a single assembly entry sharing all 8 constants in `ymm8..ymm15` across
//! the initial 24-byte block, counted 8-block (192B -> 256B) prefetch /
//! no-prefetch hot loops (`dec; jnz`), 4-block / 1-block remainders, and the
//! final overlapping 24-byte group.

#![cfg(target_os = "linux")]

use std::arch::global_asm;

const fn repeat4(bytes: [u8; 4]) -> [u8; 32] {
    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 8 {
        out[i * 4] = bytes[0];
        out[i * 4 + 1] = bytes[1];
        out[i * 4 + 2] = bytes[2];
        out[i * 4 + 3] = bytes[3];
        i += 1;
    }
    out
}

#[repr(C, align(32))]
pub(super) struct EncodeAsmParams {
    shifted: [u8; 32],     // offset 0   (for 32B load at at-4)
    mask_high: [u8; 32],   // offset 32  (0x0fc0fc00)
    mul_high: [u8; 32],    // offset 64  (0x04000040)
    mask_low: [u8; 32],    // offset 96  (0x003f03f0)
    mul_low: [u8; 32],     // offset 128 (0x01000010)
    fifty_one: [u8; 32],   // offset 160 (51)
    twenty_five: [u8; 32], // offset 192 (25)
    offsets: [u8; 32],     // offset 224
    unshifted: [u8; 32],   // offset 256 (for 2x16B load at at, at+8)
}

const fn make_encode_params(url: bool) -> EncodeAsmParams {
    let (s62, s63) = if url { (-17i8, 32i8) } else { (-19i8, -16i8) };
    let off16 = [
        65u8,
        71,
        (-4i8) as u8,
        (-4i8) as u8,
        (-4i8) as u8,
        (-4i8) as u8,
        (-4i8) as u8,
        (-4i8) as u8,
        (-4i8) as u8,
        (-4i8) as u8,
        (-4i8) as u8,
        (-4i8) as u8,
        s62 as u8,
        s63 as u8,
        0,
        0,
    ];
    let mut offsets = [0u8; 32];
    let mut i = 0;
    while i < 16 {
        offsets[i] = off16[i];
        offsets[i + 16] = off16[i];
        i += 1;
    }
    EncodeAsmParams {
        shifted: [
            5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11, 14, 13, 15, 14, //
            1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10,
        ],
        mask_high: repeat4([0x00, 0xfc, 0xc0, 0x0f]),
        mul_high: repeat4([0x40, 0x00, 0x00, 0x04]),
        mask_low: repeat4([0xf0, 0x03, 0x3f, 0x00]),
        mul_low: repeat4([0x10, 0x00, 0x00, 0x01]),
        fifty_one: [51; 32],
        twenty_five: [25; 32],
        offsets,
        unshifted: [
            1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10, //
            5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11, 14, 13, 15, 14,
        ],
    }
}

pub(super) static STD_ENC_PARAMS: EncodeAsmParams = make_encode_params(false);
pub(super) static URL_ENC_PARAMS: EncodeAsmParams = make_encode_params(true);

unsafe extern "C" {
    /// Encode all complete 3-byte groups of `input[..len]` (`len >= 24`) using
    /// cached stores. Returns the number of input bytes consumed (`len / 3 * 3`).
    pub(super) fn yolow64_encode_avx2(
        src: *const u8,
        dst: *mut u8,
        len: usize,
        params: *const EncodeAsmParams,
    ) -> usize;

    /// Encode all complete 3-byte groups of `input[..len]` (`len >= 24`) using
    /// 16-byte non-temporal streaming stores (`dst` must be 16-byte aligned).
    /// Issues `sfence` before returning `len / 3 * 3`.
    pub(super) fn yolow64_encode_avx2_nt(
        src: *const u8,
        dst: *mut u8,
        len: usize,
        params: *const EncodeAsmParams,
    ) -> usize;
}

global_asm!(
    r#"
    .macro LOAD_ENC_CONSTS
    vmovdqa   0(%rcx), %ymm8             // shifted
    vmovdqa   32(%rcx), %ymm9            // mask_high
    vmovdqa   64(%rcx), %ymm10           // mul_high
    vmovdqa   96(%rcx), %ymm11           // mask_low
    vmovdqa   128(%rcx), %ymm12          // mul_low
    vmovdqa   160(%rcx), %ymm13          // fifty_one
    vmovdqa   192(%rcx), %ymm14          // twenty_five
    vmovdqa   224(%rcx), %ymm15          // offsets
    .endm

    // Encode a single 24B block already in ymm0 using shuffle vector `shuf_op`.
    .macro ENC_ONE_YMM0 shuf_op
    vpshufb   \shuf_op, %ymm0, %ymm0
    vpand     %ymm9, %ymm0, %ymm1
    vpand     %ymm11, %ymm0, %ymm0
    vpmulhuw  %ymm10, %ymm1, %ymm1
    vpmullw   %ymm12, %ymm0, %ymm0
    vpor      %ymm1, %ymm0, %ymm0
    vpsubusb  %ymm13, %ymm0, %ymm1
    vpcmpgtb  %ymm14, %ymm0, %ymm2
    vpsubb    %ymm2, %ymm1, %ymm1
    vpshufb   %ymm1, %ymm15, %ymm1
    vpaddb    %ymm1, %ymm0, %ymm0
    .endm

    // Convert register `reg` in-place using scratch registers `t1`, `t2`.
    .macro ENC_REG reg, t1, t2
    vpshufb   %ymm8, %ymm\reg, %ymm\reg
    vpand     %ymm9, %ymm\reg, %ymm\t1
    vpand     %ymm11, %ymm\reg, %ymm\reg
    vpmulhuw  %ymm10, %ymm\t1, %ymm\t1
    vpmullw   %ymm12, %ymm\reg, %ymm\reg
    vpor      %ymm\t1, %ymm\reg, %ymm\reg
    vpsubusb  %ymm13, %ymm\reg, %ymm\t1
    vpcmpgtb  %ymm14, %ymm\reg, %ymm\t2
    vpsubb    %ymm\t2, %ymm\t1, %ymm\t1
    vpshufb   %ymm\t1, %ymm15, %ymm\t1
    vpaddb    %ymm\t1, %ymm\reg, %ymm\reg
    .endm

    // 4-block group: ALL 4 loads precede ALL 4 stores to defeat Intel Skylake
    // 4K aliasing (rdi & 0xfff == rsi & 0xfff false store-to-load stalls!),
    // while alternating disjoint scratch pairs (4,5) and (6,7) so Skylake's
    // OoO engine smoothly overlaps p5 shuffles and p01 multiplies across blocks.
    .macro ENC_GROUP4 base_in, base_out
    vmovdqu   (\base_in - 4)(%rdi), %ymm0
    vmovdqu   (\base_in + 20)(%rdi), %ymm1
    vmovdqu   (\base_in + 44)(%rdi), %ymm2
    vmovdqu   (\base_in + 68)(%rdi), %ymm3
    ENC_REG 0, 4, 5
    ENC_REG 1, 6, 7
    ENC_REG 2, 4, 5
    ENC_REG 3, 6, 7
    vmovdqu   %ymm0, (\base_out + 0)(%rsi)
    vmovdqu   %ymm1, (\base_out + 32)(%rsi)
    vmovdqu   %ymm2, (\base_out + 64)(%rsi)
    vmovdqu   %ymm3, (\base_out + 96)(%rsi)
    .endm

    // Same 4-block group using 16-byte non-temporal stores.
    .macro ENC_GROUP4_NT16 base_in, base_out
    vmovdqu   (\base_in - 4)(%rdi), %ymm0
    vmovdqu   (\base_in + 20)(%rdi), %ymm1
    vmovdqu   (\base_in + 44)(%rdi), %ymm2
    vmovdqu   (\base_in + 68)(%rdi), %ymm3
    ENC_REG 0, 4, 5
    ENC_REG 1, 6, 7
    ENC_REG 2, 4, 5
    ENC_REG 3, 6, 7
    vmovntdq     %xmm0, (\base_out + 0)(%rsi)
    vextracti128 $1, %ymm0, %xmm4
    vmovntdq     %xmm4, (\base_out + 16)(%rsi)
    vmovntdq     %xmm1, (\base_out + 32)(%rsi)
    vextracti128 $1, %ymm1, %xmm5
    vmovntdq     %xmm5, (\base_out + 48)(%rsi)
    vmovntdq     %xmm2, (\base_out + 64)(%rsi)
    vextracti128 $1, %ymm2, %xmm6
    vmovntdq     %xmm6, (\base_out + 80)(%rsi)
    vmovntdq     %xmm3, (\base_out + 96)(%rsi)
    vextracti128 $1, %ymm3, %xmm7
    vmovntdq     %xmm7, (\base_out + 112)(%rsi)
    .endm

    // Single 24B block -> 32B cached store (for small remainder).
    .macro ENC_BLK in_off, out_off
    vmovdqu   \in_off(%rdi), %ymm0
    ENC_REG 0, 1, 2
    vmovdqu   %ymm0, \out_off(%rsi)
    .endm

    // Single 24B block -> two 16-byte non-temporal stores.
    .macro ENC_BLK_NT16 in_off, out_lo, out_hi
    vmovdqu   \in_off(%rdi), %ymm0
    ENC_REG 0, 1, 2
    vmovntdq     %xmm0, \out_lo(%rsi)
    vextracti128 $1, %ymm0, %xmm3
    vmovntdq     %xmm3, \out_hi(%rsi)
    .endm

    // =========================================================================
    // Cached AVX2 encoder: prologue + counted 8-block hot loops + tails
    // Args: rdi = src, rsi = dst, rdx = len (>= 24), rcx = params
    // Returns: rax = consumed input bytes (len / 3 * 3)
    // =========================================================================
    .globl yolow64_encode_avx2
    .hidden yolow64_encode_avx2
    .type yolow64_encode_avx2,@function
    .p2align 5
yolow64_encode_avx2:
    mov %rdi, %r8                        // r8 = src_orig
    LOAD_ENC_CONSTS

    // First 24-byte block (cannot read at -4)
    vmovdqu      0(%rdi), %xmm0
    vinserti128  $1, 8(%rdi), %ymm0, %ymm0
    ENC_ONE_YMM0 256(%rcx)
    vmovdqu      %ymm0, 0(%rsi)
    add $24, %rdi
    add $32, %rsi
    sub $24, %rdx

    cmp $196, %rdx
    jb .Le_rem4

    // chunks = (rdx - 4) / 192 via exact magic multiply: ((rdx-4)>>6) / 3
    mov %rdx, %r11                       // preserve remaining len in r11
    lea -4(%r11), %rax
    shr $6, %rax
    movabs $0xaaaaaaaaaaaaaaab, %r10
    mul %r10                             // rdx = high64(rax * magic)
    shr $1, %rdx                         // rdx = chunks (>= 1)
    mov %rdx, %r9                        // r9 = total chunks

    // Update r11 = remaining bytes after all `chunks` iterations: r11 - chunks*192
    lea (%r9, %r9, 2), %rax              // chunks * 3
    shl $6, %rax                         // chunks * 192
    sub %rax, %r11

    // Split prefetch prefix: prefetch while > 43 chunks (8256B) remain
    cmp $43, %r9
    jbe .Le_loop8_nopf
    lea -43(%r9), %r10                   // r10 = prefetch_chunks
    mov $43, %r9                         // r9 = remaining no-prefetch chunks
    .p2align 5
.Le_loop8_pf:
    prefetcht0 8192(%rdi)
    prefetcht0 8256(%rdi)
    prefetcht0 8320(%rdi)
    ENC_GROUP4 0, 0
    ENC_GROUP4 96, 128
    add $192, %rdi
    add $256, %rsi
    dec %r10
    jnz .Le_loop8_pf

    .p2align 5
.Le_loop8_nopf:
    ENC_GROUP4 0, 0
    ENC_GROUP4 96, 128
    add $192, %rdi
    add $256, %rsi
    dec %r9
    jnz .Le_loop8_nopf

    mov %r11, %rdx                       // restore remaining bytes

.Le_rem4:
    cmp $100, %rdx
    jb .Le_rem1
    ENC_GROUP4 0, 0
    add $96, %rdi
    add $128, %rsi
    sub $96, %rdx

.Le_rem1:
    cmp $28, %rdx
    jb .Le_tail
    .p2align 4
.Le_loop1:
    ENC_BLK -4, 0
    add $24, %rdi
    add $32, %rsi
    sub $24, %rdx
    cmp $28, %rdx
    jae .Le_loop1

.Le_tail:
    cmp $24, %rdx
    jb .Le_overlap
    vmovdqu      0(%rdi), %xmm0
    vinserti128  $1, 8(%rdi), %ymm0, %ymm0
    ENC_ONE_YMM0 256(%rcx)
    vmovdqu      %ymm0, 0(%rsi)
    add $24, %rdi
    add $32, %rsi
    sub $24, %rdx

.Le_overlap:
    cmp $3, %rdx
    jb .Le_done
    imul $43691, %rdx, %rax
    shr $17, %rax
    lea (%rax, %rax, 2), %r11
    add %r11, %rdi
    shl $2, %rax
    add %rax, %rsi
    vmovdqu      -24(%rdi), %xmm0
    vinserti128  $1, -16(%rdi), %ymm0, %ymm0
    ENC_ONE_YMM0 256(%rcx)
    vmovdqu      %ymm0, -32(%rsi)

.Le_done:
    mov %rdi, %rax
    sub %r8, %rax
    vzeroupper
    ret
    .size yolow64_encode_avx2, .-yolow64_encode_avx2

    // =========================================================================
    // Streaming (NT16) AVX2 encoder — dst must be 16-byte aligned!
    // =========================================================================
    .globl yolow64_encode_avx2_nt
    .hidden yolow64_encode_avx2_nt
    .type yolow64_encode_avx2_nt,@function
    .p2align 5
yolow64_encode_avx2_nt:
    mov %rdi, %r8
    LOAD_ENC_CONSTS

    vmovdqu      0(%rdi), %xmm0
    vinserti128  $1, 8(%rdi), %ymm0, %ymm0
    ENC_ONE_YMM0 256(%rcx)
    vmovntdq     %xmm0, 0(%rsi)
    vextracti128 $1, %ymm0, %xmm3
    vmovntdq     %xmm3, 16(%rsi)
    add $24, %rdi
    add $32, %rsi
    sub $24, %rdx

    cmp $196, %rdx
    jb .Lent_rem1

    mov %rdx, %r11
    lea -4(%r11), %rax
    shr $6, %rax
    movabs $0xaaaaaaaaaaaaaaab, %r10
    mul %r10
    shr $1, %rdx
    mov %rdx, %r9

    lea (%r9, %r9, 2), %rax
    shl $6, %rax
    sub %rax, %r11

    cmp $43, %r9
    jbe .Lent_loop8_nopf
    lea -43(%r9), %r10
    mov $43, %r9
    .p2align 5
.Lent_loop8_pf:
    prefetcht0 8192(%rdi)
    prefetcht0 8256(%rdi)
    prefetcht0 8320(%rdi)
    ENC_GROUP4_NT16 0, 0
    ENC_GROUP4_NT16 96, 128
    add $192, %rdi
    add $256, %rsi
    dec %r10
    jnz .Lent_loop8_pf

    .p2align 5
.Lent_loop8_nopf:
    ENC_GROUP4_NT16 0, 0
    ENC_GROUP4_NT16 96, 128
    add $192, %rdi
    add $256, %rsi
    dec %r9
    jnz .Lent_loop8_nopf

    mov %r11, %rdx

.Lent_rem1:
    cmp $28, %rdx
    jb .Lent_tail
    .p2align 4
.Lent_loop1:
    ENC_BLK_NT16 -4, 0, 16
    add $24, %rdi
    add $32, %rsi
    sub $24, %rdx
    cmp $28, %rdx
    jae .Lent_loop1

.Lent_tail:
    cmp $24, %rdx
    jb .Lent_overlap
    vmovdqu      0(%rdi), %xmm0
    vinserti128  $1, 8(%rdi), %ymm0, %ymm0
    ENC_ONE_YMM0 256(%rcx)
    vmovntdq     %xmm0, 0(%rsi)
    vextracti128 $1, %ymm0, %xmm3
    vmovntdq     %xmm3, 16(%rsi)
    add $24, %rdi
    add $32, %rsi
    sub $24, %rdx

.Lent_overlap:
    // Drain non-temporal WC buffers before the overlapping temporal store
    // (or before returning when fewer than 3 tail bytes remain).
    sfence
    cmp $3, %rdx
    jb .Lent_done
    imul $43691, %rdx, %rax
    shr $17, %rax
    lea (%rax, %rax, 2), %r11
    add %r11, %rdi
    shl $2, %rax
    add %rax, %rsi
    vmovdqu      -24(%rdi), %xmm0
    vinserti128  $1, -16(%rdi), %ymm0, %ymm0
    ENC_ONE_YMM0 256(%rcx)
    vmovdqu      %ymm0, -32(%rsi)

.Lent_done:
    mov %rdi, %rax
    sub %r8, %rax
    vzeroupper
    ret
    .size yolow64_encode_avx2_nt, .-yolow64_encode_avx2_nt
"#,
    options(att_syntax)
);
