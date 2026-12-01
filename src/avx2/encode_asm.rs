//! Hand-scheduled x86-64 System V AVX2 assembly kernels for Base64 encoding.
//!
//! Uses a single assembly entry sharing all 8 constants in `ymm8..ymm15` across
//! the initial 24-byte block, **modulo-scheduled 4×2 ping-pong software-pipelined**
//! 8-block (192B -> 256B) hot loops (Lam PLDI 1988; Rau MICRO 1994), 4-block /
//! 1-block remainders, and the final overlapping 24-byte group.
//!
//! Preloading the next 4 blocks into the opposite YMM bank (`ymm4..7` / `ymm0..3`)
//! *before* storing the current 4 blocks eliminates Intel 4K-aliasing store-to-load
//! hazards across consecutive groups, while the streaming kernel uses full 32-byte
//! `vmovntdq %ymm` stores (aligned for any `dst % 4 == 0` via modular peeling).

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

unsafe extern "sysv64" {
    /// Encode all complete 3-byte groups of `input[..len]` (`len >= 24`) using
    /// cached stores. Returns the number of input bytes consumed (`len / 3 * 3`).
    pub(super) fn yolow64_encode_avx2(
        src: *const u8,
        dst: *mut u8,
        len: usize,
        params: *const EncodeAsmParams,
    ) -> usize;

    /// Encode all complete 3-byte groups of `input[..len]` (`len >= 24`) using
    /// 32-byte non-temporal streaming stores (`dst` must be 32-byte aligned).
    /// Issues `sfence` before returning `len / 3 * 3`.
    pub(super) fn yolow64_encode_avx2_nt(
        src: *const u8,
        dst: *mut u8,
        len: usize,
        params: *const EncodeAsmParams,
    ) -> usize;
}

x86_global_asm!(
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

    // Modulo-scheduled 4x2 ping-pong body (cached stores).
    // Invariant: ymm0..3 hold raw input [0..96) (loaded from -4..+100).
    // Preloads [92..196) into ymm4..7 before storing ymm0..3, then preloads
    // next iteration's [188..292) into ymm0..3 before storing ymm4..7.
    .macro ENC_SWPIPE_8
    ENC_REG 0, 4, 5
    ENC_REG 1, 6, 7
    ENC_REG 2, 4, 5
    ENC_REG 3, 6, 7
    vmovdqu   92(%rdi), %ymm4
    vmovdqu   116(%rdi), %ymm5
    vmovdqu   140(%rdi), %ymm6
    vmovdqu   164(%rdi), %ymm7
    vmovdqu   %ymm0, 0(%rsi)
    vmovdqu   %ymm1, 32(%rsi)
    vmovdqu   %ymm2, 64(%rsi)
    vmovdqu   %ymm3, 96(%rsi)
    ENC_REG 4, 0, 1
    ENC_REG 5, 2, 3
    ENC_REG 6, 0, 1
    ENC_REG 7, 2, 3
    vmovdqu   188(%rdi), %ymm0
    vmovdqu   212(%rdi), %ymm1
    vmovdqu   236(%rdi), %ymm2
    vmovdqu   260(%rdi), %ymm3
    vmovdqu   %ymm4, 128(%rsi)
    vmovdqu   %ymm5, 160(%rsi)
    vmovdqu   %ymm6, 192(%rsi)
    vmovdqu   %ymm7, 224(%rsi)
    .endm

    // Modulo-scheduled 4x2 ping-pong body (32-byte aligned non-temporal stores).
    .macro ENC_SWPIPE_8_NT32
    ENC_REG 0, 4, 5
    ENC_REG 1, 6, 7
    ENC_REG 2, 4, 5
    ENC_REG 3, 6, 7
    vmovdqu   92(%rdi), %ymm4
    vmovdqu   116(%rdi), %ymm5
    vmovdqu   140(%rdi), %ymm6
    vmovdqu   164(%rdi), %ymm7
    vmovntdq  %ymm0, 0(%rsi)
    vmovntdq  %ymm1, 32(%rsi)
    vmovntdq  %ymm2, 64(%rsi)
    vmovntdq  %ymm3, 96(%rsi)
    ENC_REG 4, 0, 1
    ENC_REG 5, 2, 3
    ENC_REG 6, 0, 1
    ENC_REG 7, 2, 3
    vmovdqu   188(%rdi), %ymm0
    vmovdqu   212(%rdi), %ymm1
    vmovdqu   236(%rdi), %ymm2
    vmovdqu   260(%rdi), %ymm3
    vmovntdq  %ymm4, 128(%rsi)
    vmovntdq  %ymm5, 160(%rsi)
    vmovntdq  %ymm6, 192(%rsi)
    vmovntdq  %ymm7, 224(%rsi)
    .endm

    // 4-block group for remainders (all 4 loads precede all 4 stores).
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

    // 4-block group using 32-byte aligned non-temporal stores.
    .macro ENC_GROUP4_NT32 base_in, base_out
    vmovdqu   (\base_in - 4)(%rdi), %ymm0
    vmovdqu   (\base_in + 20)(%rdi), %ymm1
    vmovdqu   (\base_in + 44)(%rdi), %ymm2
    vmovdqu   (\base_in + 68)(%rdi), %ymm3
    ENC_REG 0, 4, 5
    ENC_REG 1, 6, 7
    ENC_REG 2, 4, 5
    ENC_REG 3, 6, 7
    vmovntdq  %ymm0, (\base_out + 0)(%rsi)
    vmovntdq  %ymm1, (\base_out + 32)(%rsi)
    vmovntdq  %ymm2, (\base_out + 64)(%rsi)
    vmovntdq  %ymm3, (\base_out + 96)(%rsi)
    .endm

    // Single 24B block -> 32B cached store (for small remainder).
    .macro ENC_BLK in_off, out_off
    vmovdqu   \in_off(%rdi), %ymm0
    ENC_REG 0, 1, 2
    vmovdqu   %ymm0, \out_off(%rsi)
    .endm

    // Single 24B block -> 32B aligned non-temporal store.
    .macro ENC_BLK_NT32 in_off, out_off
    vmovdqu   \in_off(%rdi), %ymm0
    ENC_REG 0, 1, 2
    vmovntdq  %ymm0, \out_off(%rsi)
    .endm

    // =========================================================================
    // Cached AVX2 encoder: prologue + modulo-scheduled 4x2 ping-pong hot loops
    // Args: rdi = src, rsi = dst, rdx = len (>= 24), rcx = params
    // Returns: rax = consumed input bytes (len / 3 * 3)
    // =========================================================================
    YOLOW_FN yolow64_encode_avx2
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

    // Need >= 292 bytes (192B loop body + 96B drain + 4B shifted-load slack)
    // to enter the software-pipelined 4x2 loop without reading past src+len.
    cmp $292, %rdx
    jb .Le_rem4

    // Pipeline prologue: preload first 4-block group into ymm0..3.
    vmovdqu   -4(%rdi), %ymm0
    vmovdqu   20(%rdi), %ymm1
    vmovdqu   44(%rdi), %ymm2
    vmovdqu   68(%rdi), %ymm3

    // Prefetch 8 KiB ahead whenever > 8448 bytes remain (keeps 8 KiB L1-hot
    // without prefetch overhead while hiding L2/L3/DRAM latency at 16 KiB+).
    cmp $8448, %rdx
    jbe .Le_loop8_nopf_entry
    sub $8448, %rdx
    .p2align 5
.Le_loop8_pf:
    prefetcht0 8192(%rdi)
    prefetcht0 8256(%rdi)
    prefetcht0 8320(%rdi)
    ENC_SWPIPE_8
    add $192, %rdi
    add $256, %rsi
    .p2align 4
    sub $192, %rdx
    ja .Le_loop8_pf
    add $8448, %rdx

.Le_loop8_nopf_entry:
    cmp $292, %rdx
    jb .Le_drain
    sub $292, %rdx
    .p2align 5
.Le_loop8_nopf:
    ENC_SWPIPE_8
    add $192, %rdi
    add $256, %rsi
    .p2align 4
    sub $192, %rdx
    jae .Le_loop8_nopf
    add $292, %rdx

.Le_drain:
    // Drain the preloaded 4-block group currently live in ymm0..3.
    ENC_REG 0, 4, 5
    ENC_REG 1, 6, 7
    ENC_REG 2, 4, 5
    ENC_REG 3, 6, 7
    vmovdqu   %ymm0, 0(%rsi)
    vmovdqu   %ymm1, 32(%rsi)
    vmovdqu   %ymm2, 64(%rsi)
    vmovdqu   %ymm3, 96(%rsi)
    add $96, %rdi
    add $128, %rsi
    sub $96, %rdx

.Le_rem4:
    cmp $100, %rdx
    jb .Le_rem1
    ENC_GROUP4 0, 0
    add $96, %rdi
    add $128, %rsi
    sub $96, %rdx
    jmp .Le_rem4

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
    YOLOW_END yolow64_encode_avx2

    // =========================================================================
    // Streaming (NT32) AVX2 encoder — dst MUST be 32-byte aligned!
    // Uses 32-byte vmovntdq %ymm + 4x2 ping-pong software pipelining.
    // =========================================================================
    YOLOW_FN yolow64_encode_avx2_nt
    mov %rdi, %r8
    LOAD_ENC_CONSTS

    vmovdqu      0(%rdi), %xmm0
    vinserti128  $1, 8(%rdi), %ymm0, %ymm0
    ENC_ONE_YMM0 256(%rcx)
    vmovntdq     %ymm0, 0(%rsi)
    add $24, %rdi
    add $32, %rsi
    sub $24, %rdx

    cmp $292, %rdx
    jb .Lent_rem4

    vmovdqu   -4(%rdi), %ymm0
    vmovdqu   20(%rdi), %ymm1
    vmovdqu   44(%rdi), %ymm2
    vmovdqu   68(%rdi), %ymm3

    cmp $8448, %rdx
    jbe .Lent_loop8_nopf_entry
    sub $8448, %rdx
    .p2align 5
.Lent_loop8_pf:
    prefetcht0 8192(%rdi)
    prefetcht0 8256(%rdi)
    prefetcht0 8320(%rdi)
    ENC_SWPIPE_8_NT32
    add $192, %rdi
    add $256, %rsi
    .p2align 4
    sub $192, %rdx
    ja .Lent_loop8_pf
    add $8448, %rdx

.Lent_loop8_nopf_entry:
    cmp $292, %rdx
    jb .Lent_drain
    sub $292, %rdx
    .p2align 5
.Lent_loop8_nopf:
    ENC_SWPIPE_8_NT32
    add $192, %rdi
    add $256, %rsi
    .p2align 4
    sub $192, %rdx
    jae .Lent_loop8_nopf
    add $292, %rdx

.Lent_drain:
    ENC_REG 0, 4, 5
    ENC_REG 1, 6, 7
    ENC_REG 2, 4, 5
    ENC_REG 3, 6, 7
    vmovntdq  %ymm0, 0(%rsi)
    vmovntdq  %ymm1, 32(%rsi)
    vmovntdq  %ymm2, 64(%rsi)
    vmovntdq  %ymm3, 96(%rsi)
    add $96, %rdi
    add $128, %rsi
    sub $96, %rdx

.Lent_rem4:
    cmp $100, %rdx
    jb .Lent_rem1
    ENC_GROUP4_NT32 0, 0
    add $96, %rdi
    add $128, %rsi
    sub $96, %rdx
    jmp .Lent_rem4

.Lent_rem1:
    cmp $28, %rdx
    jb .Lent_tail
    .p2align 4
.Lent_loop1:
    ENC_BLK_NT32 -4, 0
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
    vmovntdq     %ymm0, 0(%rsi)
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
    YOLOW_END yolow64_encode_avx2_nt
"#
);
