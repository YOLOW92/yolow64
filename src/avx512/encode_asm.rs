//! Hand-scheduled x86-64 System V AVX-512 assembly kernels for Base64 encoding.
//!
//! Provides two ISA tiers:
//! - **AVX-512 VBMI (`avx512f + avx512bw + avx512vl + avx512vbmi`)**:
//!   Encodes 48 raw bytes to 64 Base64 characters in 3 vector ALU instructions
//!   (`vpermb` + `vpmultishiftqb` + `vpermb`), with both Standard and URL-safe
//!   alphabets sharing the exact same kernel (only the 64-byte alphabet table
//!   changes). Includes cached (`yolow64_encode_vbmi`) and 64-byte-aligned
//!   non-temporal streaming (`yolow64_encode_vbmi_nt`) variants.
//! - **AVX-512 BW/VL (`avx512f + avx512bw + avx512vl`, no VBMI)**:
//!   Widened 512-bit `vpermd` + `vpshufb` + `vpmulhuw`/`vpmullw` + opmask
//!   `vpcmpgtb` encoder (`yolow64_encode_bw`, `yolow64_encode_bw_nt`) for
//!   Skylake-SP / Cascade Lake empirical verification and dispatch.

use crate::tables::{STANDARD_ALPHABET, URL_ALPHABET};

#[repr(C, align(64))]
pub(super) struct EncodeVbmiParams {
    shuf0: [u8; 64],    // offset 0:   gather 8×6 bytes from L0[0..48]
    ctrl: [u8; 64],     // offset 64:  vpmultishiftqb bit offsets [42,36,30,24,18,12,6,0]
    alphabet: [u8; 64], // offset 128: 64-byte Base64 lookup table
    shuf1: [u8; 64],    // offset 192: gather 8×6 bytes from (L0[48..64] || L1[0..32]) via vpermi2b
    shuf2: [u8; 64],    // offset 256: gather 8×6 bytes from (L1[32..64] || L2[0..16]) via vpermi2b
    shuf3: [u8; 64],    // offset 320: gather 8×6 bytes from L2[16..64] via vpermb
}

const fn make_vbmi_params(alphabet: &[u8; 64]) -> EncodeVbmiParams {
    let mut shuf0 = [0u8; 64];
    let mut shuf1 = [0u8; 64];
    let mut shuf2 = [0u8; 64];
    let mut shuf3 = [0u8; 64];
    let mut ctrl = [0u8; 64];
    let shifts = [42u8, 36, 30, 24, 18, 12, 6, 0];
    let mut q = 0;
    while q < 8 {
        let base_in = (q * 6) as u8;
        let base_out = q * 8;
        let mut b = 0;
        while b < 6 {
            let idx = base_in + (5 - b) as u8;
            shuf0[base_out + b] = idx;
            shuf1[base_out + b] = idx + 48;
            shuf2[base_out + b] = idx + 32;
            shuf3[base_out + b] = idx + 16;
            b += 1;
        }
        let mut j = 0;
        while j < 8 {
            ctrl[base_out + j] = shifts[j];
            j += 1;
        }
        q += 1;
    }
    EncodeVbmiParams {
        shuf0,
        ctrl,
        alphabet: *alphabet,
        shuf1,
        shuf2,
        shuf3,
    }
}

pub(super) static STD_VBMI_ENC_PARAMS: EncodeVbmiParams = make_vbmi_params(STANDARD_ALPHABET);
pub(super) static URL_VBMI_ENC_PARAMS: EncodeVbmiParams = make_vbmi_params(URL_ALPHABET);

const fn repeat4_64(bytes: [u8; 4]) -> [u8; 64] {
    let mut out = [0u8; 64];
    let mut i = 0;
    while i < 16 {
        out[i * 4] = bytes[0];
        out[i * 4 + 1] = bytes[1];
        out[i * 4 + 2] = bytes[2];
        out[i * 4 + 3] = bytes[3];
        i += 1;
    }
    out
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

#[repr(C, align(64))]
pub(super) struct EncodeBwParams {
    perm_d: [u32; 16],     // offset 0
    shuf16: [u8; 64],      // offset 64
    mask_high: [u8; 64],   // offset 128
    mul_high: [u8; 64],    // offset 192
    mask_low: [u8; 64],    // offset 256
    mul_low: [u8; 64],     // offset 320
    fifty_one: [u8; 64],   // offset 384
    twenty_five: [u8; 64], // offset 448
    ones: [u8; 64],        // offset 512
    offsets: [u8; 64],     // offset 576
}

const fn make_bw_params(url: bool) -> EncodeBwParams {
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
    EncodeBwParams {
        perm_d: [0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 9, 10, 11, 0],
        shuf16: repeat16_64([1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10]),
        mask_high: repeat4_64([0x00, 0xfc, 0xc0, 0x0f]),
        mul_high: repeat4_64([0x40, 0x00, 0x00, 0x04]),
        mask_low: repeat4_64([0xf0, 0x03, 0x3f, 0x00]),
        mul_low: repeat4_64([0x10, 0x00, 0x00, 0x01]),
        fifty_one: [51; 64],
        twenty_five: [25; 64],
        ones: [1; 64],
        offsets: repeat16_64(off16),
    }
}

pub(super) static STD_BW_ENC_PARAMS: EncodeBwParams = make_bw_params(false);
pub(super) static URL_BW_ENC_PARAMS: EncodeBwParams = make_bw_params(true);

unsafe extern "sysv64" {
    /// Encode all `len` bytes of `src[..len]` (`len >= 1`) using AVX-512 VBMI
    /// cached stores, including the final 1..2 byte tail and optional `=` padding.
    /// Returns exact output bytes written (`encoded_len(len)`).
    pub(super) fn yolow64_encode_vbmi(
        src: *const u8,
        dst: *mut u8,
        len: usize,
        params: *const EncodeVbmiParams,
        padding: usize,
    ) -> usize;

    /// Encode all `len` bytes of `src[..len]` (`len >= 48`, `dst` 16-byte aligned)
    /// using AVX-512 VBMI 64-byte non-temporal stores after automatic 16B->64B
    /// alignment peeling, followed by `sfence` and masked tail with optional padding.
    /// Returns exact output bytes written (`encoded_len(len)`).
    pub(super) fn yolow64_encode_vbmi_nt(
        src: *const u8,
        dst: *mut u8,
        len: usize,
        params: *const EncodeVbmiParams,
        padding: usize,
    ) -> usize;

    /// Encode all complete 3-byte groups of `src[..len]` (`len >= 48`) using
    /// AVX-512 BW/VL (no VBMI) cached stores. Returns `len / 3 * 3`.
    pub(super) fn yolow64_encode_bw(
        src: *const u8,
        dst: *mut u8,
        len: usize,
        params: *const EncodeBwParams,
    ) -> usize;

    /// Encode all complete 3-byte groups of `src[..len]` (`len >= 48`, `dst`
    /// 16-byte aligned) using AVX-512 BW/VL 64-byte non-temporal stores.
    pub(super) fn yolow64_encode_bw_nt(
        src: *const u8,
        dst: *mut u8,
        len: usize,
        params: *const EncodeBwParams,
    ) -> usize;
}

x86_global_asm!(
    r#"
    // =========================================================================
    // AVX-512 VBMI Encode macros (3-Load Zero-Split via <48> = (0,16,32,48) in Z/64Z)
    // Constants:
    //   zmm16 = shuf0     zmm17 = ctrl      zmm18 = alphabet
    //   zmm19 = shuf1     zmm20 = shuf2     zmm21 = shuf3
    // =========================================================================
    .macro LOAD_VBMI_ENC_CONSTS
    vmovdqa64  0(%rcx), %zmm16
    vmovdqa64  64(%rcx), %zmm17
    vmovdqa64  128(%rcx), %zmm18
    vmovdqa64  192(%rcx), %zmm19
    vmovdqa64  256(%rcx), %zmm20
    vmovdqa64  320(%rcx), %zmm21
    .endm

    // Encode 4 blocks (192B = 3 contiguous 64B loads -> 256B = 4 contiguous 64B stores).
    // ZERO cache-line-splitting loads, ZERO read overhang past 192B!
    .macro ENC_VBMI_4 base_in, base_out, store_op
    vmovdqu64      (\base_in + 0)(%rdi), %zmm8
    vmovdqu64      (\base_in + 64)(%rdi), %zmm9
    vmovdqu64      (\base_in + 128)(%rdi), %zmm10
    vpermb         %zmm8, %zmm16, %zmm0
    vmovdqa64      %zmm19, %zmm1
    vpermi2b       %zmm9, %zmm8, %zmm1
    vmovdqa64      %zmm20, %zmm2
    vpermi2b       %zmm10, %zmm9, %zmm2
    vpermb         %zmm10, %zmm21, %zmm3
    vpmultishiftqb %zmm0, %zmm17, %zmm0
    vpmultishiftqb %zmm1, %zmm17, %zmm1
    vpmultishiftqb %zmm2, %zmm17, %zmm2
    vpmultishiftqb %zmm3, %zmm17, %zmm3
    vpermb         %zmm18, %zmm0, %zmm0
    vpermb         %zmm18, %zmm1, %zmm1
    vpermb         %zmm18, %zmm2, %zmm2
    vpermb         %zmm18, %zmm3, %zmm3
    \store_op      %zmm0, (\base_out + 0)(%rsi)
    \store_op      %zmm1, (\base_out + 64)(%rsi)
    \store_op      %zmm2, (\base_out + 128)(%rsi)
    \store_op      %zmm3, (\base_out + 192)(%rsi)
    .endm

    // Modulo-scheduled 4x2 ping-pong 3-load VBMI body (384B -> 512B).
    // Invariant: zmm8..10 hold raw input [0..192) on entry and next [384..576) on exit.
    // Preloads the next 3 cache lines into the opposite ZMM bank before storing
    // the current 4 ZMMs, eliminating L1/L2 set-aliasing and 4K-aliasing stalls.
    .macro ENC_VBMI_SWPIPE_8 store_op
    vpermb         %zmm8, %zmm16, %zmm0
    vmovdqa64      %zmm19, %zmm1
    vpermi2b       %zmm9, %zmm8, %zmm1
    vmovdqa64      %zmm20, %zmm2
    vpermi2b       %zmm10, %zmm9, %zmm2
    vpermb         %zmm10, %zmm21, %zmm3
    vmovdqu64      192(%rdi), %zmm11
    vmovdqu64      256(%rdi), %zmm12
    vmovdqu64      320(%rdi), %zmm13
    vpmultishiftqb %zmm0, %zmm17, %zmm0
    vpmultishiftqb %zmm1, %zmm17, %zmm1
    vpmultishiftqb %zmm2, %zmm17, %zmm2
    vpmultishiftqb %zmm3, %zmm17, %zmm3
    vpermb         %zmm18, %zmm0, %zmm0
    vpermb         %zmm18, %zmm1, %zmm1
    vpermb         %zmm18, %zmm2, %zmm2
    vpermb         %zmm18, %zmm3, %zmm3
    \store_op      %zmm0, 0(%rsi)
    \store_op      %zmm1, 64(%rsi)
    \store_op      %zmm2, 128(%rsi)
    \store_op      %zmm3, 192(%rsi)
    vpermb         %zmm11, %zmm16, %zmm4
    vmovdqa64      %zmm19, %zmm5
    vpermi2b       %zmm12, %zmm11, %zmm5
    vmovdqa64      %zmm20, %zmm6
    vpermi2b       %zmm13, %zmm12, %zmm6
    vpermb         %zmm13, %zmm21, %zmm7
    vmovdqu64      384(%rdi), %zmm8
    vmovdqu64      448(%rdi), %zmm9
    vmovdqu64      512(%rdi), %zmm10
    vpmultishiftqb %zmm4, %zmm17, %zmm4
    vpmultishiftqb %zmm5, %zmm17, %zmm5
    vpmultishiftqb %zmm6, %zmm17, %zmm6
    vpmultishiftqb %zmm7, %zmm17, %zmm7
    vpermb         %zmm18, %zmm4, %zmm4
    vpermb         %zmm18, %zmm5, %zmm5
    vpermb         %zmm18, %zmm6, %zmm6
    vpermb         %zmm18, %zmm7, %zmm7
    \store_op      %zmm4, 256(%rsi)
    \store_op      %zmm5, 320(%rsi)
    \store_op      %zmm6, 384(%rsi)
    \store_op      %zmm7, 448(%rsi)
    .endm

    // Drain preloaded 3-load group currently live in zmm8..10 -> 4x64B stores.
    .macro ENC_VBMI_DRAIN_4 store_op
    vpermb         %zmm8, %zmm16, %zmm0
    vmovdqa64      %zmm19, %zmm1
    vpermi2b       %zmm9, %zmm8, %zmm1
    vmovdqa64      %zmm20, %zmm2
    vpermi2b       %zmm10, %zmm9, %zmm2
    vpermb         %zmm10, %zmm21, %zmm3
    vpmultishiftqb %zmm0, %zmm17, %zmm0
    vpmultishiftqb %zmm1, %zmm17, %zmm1
    vpmultishiftqb %zmm2, %zmm17, %zmm2
    vpmultishiftqb %zmm3, %zmm17, %zmm3
    vpermb         %zmm18, %zmm0, %zmm0
    vpermb         %zmm18, %zmm1, %zmm1
    vpermb         %zmm18, %zmm2, %zmm2
    vpermb         %zmm18, %zmm3, %zmm3
    \store_op      %zmm0, 0(%rsi)
    \store_op      %zmm1, 64(%rsi)
    \store_op      %zmm2, 128(%rsi)
    \store_op      %zmm3, 192(%rsi)
    .endm

    // Encode trailing 1..47 input bytes at (%rdi) into (%rsi) with optional
    // padding (%r9 != 0) using zero masked memory ops when total len >= 64:
    // loads 64B flush against src_end unmasked, zeroes low `64 - rdx` bytes
    // in-register (1 cycle), and fuses `+(64 - rdx)` directly into `shuf0`
    // (`zmm16`) in parallel with the load (zero extra vpermb, zero 750c assist!),
    // then stores exact 2..=64 bytes via unmasked power-of-2 chunks.
    .macro ENC_VBMI_TAIL_MASKED
    mov    %rsi, %rax
    sub    %r8, %rax                     // rax = dst bytes written so far (4 * groups)
    cmp    $128, %rax                    // >= 128B out => >= 96B in => total len >= 97 >= 64
    jae    12f
    cmp    $64, %rax                     // >= 64B out => >= 48B in; total len >= 64 iff rdx >= 16
    jb     10f
    cmp    $16, %rdx
    jb     10f
12:
    // Fast path (total len >= 64): single unmasked 64B load flush against src_end,
    // fused shift into shuf0 (zero extra vpermb!).
    lea    -64(%rdi, %rdx, 1), %r10
    vmovdqu64      0(%r10), %zmm0
    mov    $64, %ecx
    sub    %edx, %ecx                    // cl = shift = 64 - rdx (17..=63)
    mov    $-1, %rax
    shl    %cl, %rax                     // k1 = top `rdx` bits [shift..64)
    kmovq  %rax, %k1
    vpbroadcastb   %ecx, %zmm1
    vpaddb %zmm16, %zmm1, %zmm1          // shifted shuf0: maps [0..rdx) -> [shift..64), rest -> [0..shift)
    vmovdqu8       %zmm0, %zmm0{{%k1}}{{z}} // zero [0..shift) in 1 cycle
    vpermb         %zmm0, %zmm1, %zmm0
    jmp    11f
10:
    // Small fallback (total len < 64, e.g. 49..63 raw where rdx in 1..=15).
    mov    $1, %rax
    mov    %rdx, %rcx
    shl    %cl, %rax
    dec    %rax
    kmovq  %rax, %k1
    vmovdqu8       0(%rdi), %zmm0{{%k1}}{{z}}
    vpermb         %zmm0, %zmm16, %zmm0
11:
    vpmultishiftqb %zmm0, %zmm17, %zmm0
    vpermb         %zmm18, %zmm0, %zmm0
    imul   $43691, %rdx, %rax
    shr    $17, %rax                     // rax = groups = rdx / 3 (0..15)
    lea    (%rax, %rax, 2), %r10         // r10 = groups * 3
    sub    %r10, %rdx                    // rdx = rem in (0, 1, 2)
    shl    $2, %rax                      // rax = groups * 4
    mov    %rax, %r10                    // r10 = data_chars
    mov    %rax, %r11                    // r11 = total_chars
    test   %rdx, %rdx
    jz     1f
    lea    1(%rax, %rdx), %r10           // data_chars = groups * 4 + rem + 1
    mov    %r10, %r11
    test   %r9, %r9
    jz     1f
    lea    4(%rax), %r11                 // total_chars = groups * 4 + 4
1:
    cmp    %r10, %r11
    je     2f
    mov    $64, %rcx
    sub    %r11, %rcx
    mov    $-1, %rax
    shr    %cl, %rax                     // rax = out_mask (exact for 1..=64)
    mov    $64, %rcx
    sub    %r10, %rcx
    mov    $-1, %rdx
    shr    %cl, %rdx                     // rdx = data_mask
    xor    %rdx, %rax                    // rax = pad_mask (1 or 2 bits)
    kmovq  %rax, %k3
    mov    $0x3d, %eax                   // '='
    vpbroadcastb %eax, %zmm1
    vmovdqu8 %zmm1, %zmm0{{%k3}}
2:
    cmp    $64, %r11
    je     7f
    test   $32, %r11b
    jz     3f
    vmovdqu %ymm0, 0(%rsi)
    add    $32, %rsi
    vextracti64x4 $1, %zmm0, %ymm0
3:
    test   $16, %r11b
    jz     4f
    vmovdqu %xmm0, 0(%rsi)
    add    $16, %rsi
    vextracti128 $1, %ymm0, %xmm0
4:
    test   $8, %r11b
    jz     5f
    vmovq  %xmm0, 0(%rsi)
    add    $8, %rsi
    vpsrldq $8, %xmm0, %xmm0
5:
    test   $4, %r11b
    jz     6f
    vmovd  %xmm0, 0(%rsi)
    add    $4, %rsi
    vpsrldq $4, %xmm0, %xmm0
6:
    test   $3, %r11b
    jz     8f
    vmovd  %xmm0, %eax
    test   $2, %r11b
    jz     9f
    movw   %ax, 0(%rsi)
    add    $2, %rsi
    shr    $16, %eax
9:
    test   $1, %r11b
    jz     8f
    movb   %al, 0(%rsi)
    inc    %rsi
    jmp    8f
7:
    vmovdqu64 %zmm0, 0(%rsi)
    add    $64, %rsi
8:
    .endm

    // =========================================================================
    // Cached AVX-512 VBMI encoder
    // Args: rdi = src, rsi = dst, rdx = len, rcx = params, r8 = padding (0/1)
    // Returns: rax = exact encoded bytes written
    // =========================================================================
    YOLOW_FN yolow64_encode_vbmi
    mov %rsi, %r10                       // temp save dst_orig
    mov %r8, %r9                         // r9 = padding
    mov %r10, %r8                        // r8 = dst_orig
    // Load only the 3 core VBMI constants first; medium inputs (< 576B) and the
    // 20..160 KiB L1d-writeback Store-Queue pacing band stay on 3 constants.
    vmovdqa64  0(%rcx), %zmm16
    vmovdqa64  64(%rcx), %zmm17
    vmovdqa64  128(%rcx), %zmm18
    cmp $576, %rdx
    jb .Lev_small_rem4

    // 20 KiB < len <= 160 KiB (working set ~48..373 KiB): Zen 5 L1d dirty
    // writeback Store-Queue pacing band — single-block loop avoids bursting
    // 4-8 simultaneous dirty stores into the SQ (+4-13% across 24-160 KiB).
    cmp $20480, %rdx
    jbe .Lev_bulk_load
    cmp $163840, %rdx
    jbe .Lev_loop1_entry

.Lev_bulk_load:
    // Bulk path: load 3-load zero-split permutation tables shuf1..3.
    vmovdqa64  192(%rcx), %zmm19
    vmovdqa64  256(%rcx), %zmm20
    vmovdqa64  320(%rcx), %zmm21

    // L2/L3 memory-hierarchy regime selection:
    // - <= 640 KiB (excl. 20..160 KiB above): 4x2 ping-pong swpipe (prefetch-free)
    // - 640 KiB..6 MiB: 3-load 4-block + 4x prefetchw +2048B (L3 RFO window)
    // - > 6 MiB:        3-load 4-block without software prefetch (DRAM-bound if cached)
    cmp $655360, %rdx
    jbe .Lev_swpipe_entry
    cmp $6291456, %rdx
    ja .Lev_loop4_nopf_entry

    sub $1728, %rdx
    .p2align 5
.Lev_loop4_pfw2k:
    prefetchw 2048(%rsi)
    prefetchw 2112(%rsi)
    prefetchw 2176(%rsi)
    prefetchw 2240(%rsi)
    ENC_VBMI_4 0, 0, vmovdqu64
    add $192, %rdi
    add $256, %rsi
    sub $192, %rdx
    ja .Lev_loop4_pfw2k
    add $1728, %rdx
    jmp .Lev_swpipe_entry

.Lev_loop4_nopf_entry:
    sub $192, %rdx
    .p2align 5
.Lev_loop4_nopf:
    ENC_VBMI_4 0, 0, vmovdqu64
    add $192, %rdi
    add $256, %rsi
    sub $192, %rdx
    jae .Lev_loop4_nopf
    add $192, %rdx
    jmp .Lev_rem2

.Lev_loop1_entry:
    // len in 20481..=163840; iterate while remaining >= 64 so 64B vmovdqu64
    // never overreads past src + len. Separate load + vpermb cuts Zen 5 SQ
    // stalls 10× over fused memory-operand vpermb. Leaves 16..63B for .Lev_tail48.
    sub $64, %rdx
    .p2align 5
.Lev_loop1_l1exit:
    vmovdqu64      0(%rdi), %zmm0
    vpermb         %zmm0, %zmm16, %zmm0
    vpmultishiftqb %zmm0, %zmm17, %zmm0
    vpermb         %zmm18, %zmm0, %zmm0
    vmovdqu64      %zmm0, 0(%rsi)
    add $48, %rdi
    add $64, %rsi
    sub $48, %rdx
    jae .Lev_loop1_l1exit
    add $64, %rdx
    jmp .Lev_tail48

.Lev_swpipe_entry:
    // Need >= 576 bytes (384B loop body + 192B drain) to enter the modulo-scheduled
    // 4x2 ping-pong loop without reading past src+len.
    cmp $576, %rdx
    jb .Lev_rem4

    // Pipeline prologue: preload first 3 cache lines [0..192) into zmm8..10.
    vmovdqu64      0(%rdi), %zmm8
    vmovdqu64      64(%rdi), %zmm9
    vmovdqu64      128(%rdi), %zmm10

    sub $576, %rdx
    .p2align 5
.Lev_loop8_nopf:
    ENC_VBMI_SWPIPE_8 vmovdqu64
    add $384, %rdi
    add $512, %rsi
    sub $384, %rdx
    jae .Lev_loop8_nopf
    add $576, %rdx

.Lev_drain:
    ENC_VBMI_DRAIN_4 vmovdqu64
    add $192, %rdi
    add $256, %rsi
    sub $192, %rdx

.Lev_rem4:
    cmp $192, %rdx
    jb .Lev_rem2
    ENC_VBMI_4 0, 0, vmovdqu64
    add $192, %rdi
    add $256, %rsi
    sub $192, %rdx
    jmp .Lev_rem4

.Lev_small_rem4:
    cmp $208, %rdx
    jb .Lev_small_192
.Lev_small_rem4_loop:
    vpermb         0(%rdi), %zmm16, %zmm0
    vpermb         48(%rdi), %zmm16, %zmm1
    vpermb         96(%rdi), %zmm16, %zmm2
    vpermb         144(%rdi), %zmm16, %zmm3
    vpmultishiftqb %zmm0, %zmm17, %zmm0
    vpmultishiftqb %zmm1, %zmm17, %zmm1
    vpmultishiftqb %zmm2, %zmm17, %zmm2
    vpmultishiftqb %zmm3, %zmm17, %zmm3
    vpermb         %zmm18, %zmm0, %zmm0
    vpermb         %zmm18, %zmm1, %zmm1
    vpermb         %zmm18, %zmm2, %zmm2
    vpermb         %zmm18, %zmm3, %zmm3
    vmovdqu64      %zmm0, 0(%rsi)
    vmovdqu64      %zmm1, 64(%rsi)
    vmovdqu64      %zmm2, 128(%rsi)
    vmovdqu64      %zmm3, 192(%rsi)
    add $192, %rdi
    add $256, %rsi
    sub $192, %rdx
    cmp $208, %rdx
    jae .Lev_small_rem4_loop

.Lev_small_192:
    cmp $192, %rdx
    jb .Lev_rem2
    vpermb         0(%rdi), %zmm16, %zmm0
    vpermb         48(%rdi), %zmm16, %zmm1
    vpermb         96(%rdi), %zmm16, %zmm2
    vmovdqu        144(%rdi), %ymm3
    vinserti32x4   $2, 176(%rdi), %zmm3, %zmm3
    vpermb         %zmm3, %zmm16, %zmm3
    vpmultishiftqb %zmm0, %zmm17, %zmm0
    vpmultishiftqb %zmm1, %zmm17, %zmm1
    vpmultishiftqb %zmm2, %zmm17, %zmm2
    vpmultishiftqb %zmm3, %zmm17, %zmm3
    vpermb         %zmm18, %zmm0, %zmm0
    vpermb         %zmm18, %zmm1, %zmm1
    vpermb         %zmm18, %zmm2, %zmm2
    vpermb         %zmm18, %zmm3, %zmm3
    vmovdqu64      %zmm0, 0(%rsi)
    vmovdqu64      %zmm1, 64(%rsi)
    vmovdqu64      %zmm2, 128(%rsi)
    vmovdqu64      %zmm3, 192(%rsi)
    add $192, %rdi
    add $256, %rsi
    sub $192, %rdx

.Lev_rem2:
    cmp $112, %rdx
    jb .Lev_rem1
    vpermb         0(%rdi), %zmm16, %zmm0
    vpermb         48(%rdi), %zmm16, %zmm1
    vpmultishiftqb %zmm0, %zmm17, %zmm0
    vpmultishiftqb %zmm1, %zmm17, %zmm1
    vpermb         %zmm18, %zmm0, %zmm0
    vpermb         %zmm18, %zmm1, %zmm1
    vmovdqu64      %zmm0, 0(%rsi)
    vmovdqu64      %zmm1, 64(%rsi)
    add $96, %rdi
    add $128, %rsi
    sub $96, %rdx

.Lev_rem1:
    cmp $64, %rdx
    jb .Lev_tail48
    vpermb         0(%rdi), %zmm16, %zmm0
    vpmultishiftqb %zmm0, %zmm17, %zmm0
    vpermb         %zmm18, %zmm0, %zmm0
    vmovdqu64      %zmm0, 0(%rsi)
    add $48, %rdi
    add $64, %rsi
    sub $48, %rdx

.Lev_tail48:
    cmp $48, %rdx
    jb .Lev_tail_masked
    vmovdqu        0(%rdi), %ymm0
    vinserti32x4   $2, 32(%rdi), %zmm0, %zmm0
    vpermb         %zmm0, %zmm16, %zmm0
    vpmultishiftqb %zmm0, %zmm17, %zmm0
    vpermb         %zmm18, %zmm0, %zmm0
    vmovdqu64      %zmm0, 0(%rsi)
    add $48, %rdi
    add $64, %rsi
    sub $48, %rdx

.Lev_tail_masked:
    test %rdx, %rdx
    jz .Lev_done
    ENC_VBMI_TAIL_MASKED

.Lev_done:
    mov %rsi, %rax
    sub %r8, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_encode_vbmi

    // =========================================================================
    // Streaming (64B aligned vmovntdq %zmm) AVX-512 VBMI encoder
    // Precondition: len >= 48, dst % 4 == 0 (gcd(4, 64) = 4 peels 4..60B out).
    // Args: rdi = src, rsi = dst, rdx = len, rcx = params, r8 = padding (0/1)
    // Returns: rax = exact encoded bytes written
    // =========================================================================
    YOLOW_FN yolow64_encode_vbmi_nt
    mov %r8, %r9                         // r9 = padding (preserved across loop!)
    mov %rsi, %r8                        // r8 = dst_orig
    LOAD_VBMI_ENC_CONSTS

    // Align dst to 64 bytes via exact unmasked stores of 4, 8, ..., 60 bytes
    // (<= 45B in; precondition len >= 48 guarantees 48B unmasked load is safe,
    // zero masked-load/store page-cross penalties).
    mov %rsi, %r11
    neg %r11
    and $63, %r11                        // r11 = peel_out in (0, 4, 8, ..., 60)
    jz .Levnt_aligned
    vmovdqu        0(%rdi), %ymm0
    vinserti32x4   $2, 32(%rdi), %zmm0, %zmm0
    vpermb         %zmm0, %zmm16, %zmm0
    vpmultishiftqb %zmm0, %zmm17, %zmm0
    vpermb         %zmm18, %zmm0, %zmm0
    mov %r11, %r10
    shr $2, %r10                         // peel_groups = peel_out / 4
    lea (%r10, %r10, 2), %r10            // peel_in = peel_groups * 3 (<= 45 <= 48)
    add %r10, %rdi
    sub %r10, %rdx
    test $32, %r11b
    jz .Levnt_peel_16
    vmovdqu %ymm0, 0(%rsi)
    add $32, %rsi
    vextracti64x4 $1, %zmm0, %ymm0
.Levnt_peel_16:
    test $16, %r11b
    jz .Levnt_peel_8
    vmovdqu %xmm0, 0(%rsi)
    add $16, %rsi
    vextracti128 $1, %ymm0, %xmm0
.Levnt_peel_8:
    test $8, %r11b
    jz .Levnt_peel_4
    vmovq %xmm0, 0(%rsi)
    add $8, %rsi
    vpsrldq $8, %xmm0, %xmm0
.Levnt_peel_4:
    test $4, %r11b
    jz .Levnt_aligned
    vmovd %xmm0, 0(%rsi)
    add $4, %rsi

.Levnt_aligned:
    cmp $576, %rdx
    jb .Levnt_rem4

    vmovdqu64      0(%rdi), %zmm8
    vmovdqu64      64(%rdi), %zmm9
    vmovdqu64      128(%rdi), %zmm10

    cmp $8576, %rdx
    jbe .Levnt_loop8_nopf_entry
    sub $8576, %rdx
    .p2align 5
.Levnt_loop8_pf:
    prefetcht0 8192(%rdi)
    prefetcht0 8256(%rdi)
    prefetcht0 8320(%rdi)
    prefetcht0 8384(%rdi)
    prefetcht0 8448(%rdi)
    prefetcht0 8512(%rdi)
    ENC_VBMI_SWPIPE_8 vmovntdq
    add $384, %rdi
    add $512, %rsi
    sub $384, %rdx
    ja .Levnt_loop8_pf
    add $8576, %rdx

.Levnt_loop8_nopf_entry:
    cmp $576, %rdx
    jb .Levnt_drain
    sub $576, %rdx
    .p2align 5
.Levnt_loop8_nopf:
    ENC_VBMI_SWPIPE_8 vmovntdq
    add $384, %rdi
    add $512, %rsi
    sub $384, %rdx
    jae .Levnt_loop8_nopf
    add $576, %rdx

.Levnt_drain:
    ENC_VBMI_DRAIN_4 vmovntdq
    add $192, %rdi
    add $256, %rsi
    sub $192, %rdx

.Levnt_rem4:
    cmp $192, %rdx
    jb .Levnt_rem1
    ENC_VBMI_4 0, 0, vmovntdq
    add $192, %rdi
    add $256, %rsi
    sub $192, %rdx
    jmp .Levnt_rem4

.Levnt_rem1:
    cmp $64, %rdx
    jb .Levnt_tail48
    .p2align 4
.Levnt_loop1:
    vpermb         0(%rdi), %zmm16, %zmm0
    vpmultishiftqb %zmm0, %zmm17, %zmm0
    vpermb         %zmm18, %zmm0, %zmm0
    vmovntdq       %zmm0, 0(%rsi)
    add $48, %rdi
    add $64, %rsi
    sub $48, %rdx
    cmp $64, %rdx
    jae .Levnt_loop1

.Levnt_tail48:
    cmp $48, %rdx
    jb .Levnt_tail_masked
    vmovdqu        0(%rdi), %ymm0
    vinserti32x4   $2, 32(%rdi), %zmm0, %zmm0
    vpermb         %zmm0, %zmm16, %zmm0
    vpmultishiftqb %zmm0, %zmm17, %zmm0
    vpermb         %zmm18, %zmm0, %zmm0
    vmovntdq       %zmm0, 0(%rsi)
    add $48, %rdi
    add $64, %rsi
    sub $48, %rdx

.Levnt_tail_masked:
    sfence
    test %rdx, %rdx
    jz .Levnt_done
    ENC_VBMI_TAIL_MASKED

.Levnt_done:
    mov %rsi, %rax
    sub %r8, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_encode_vbmi_nt

    // =========================================================================
    // AVX-512 BW/VL (No-VBMI) Encode macros
    // Constants:
    //   zmm16 = perm_d      zmm17 = shuf16     zmm18 = mask_high
    //   zmm19 = mul_high    zmm20 = mask_low   zmm21 = mul_low
    //   zmm22 = fifty_one   zmm23 = twenty_five
    //   zmm24 = ones        zmm25 = offsets
    // =========================================================================
    .macro LOAD_BW_ENC_CONSTS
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
    .endm

    // Encode ZMM register `reg` (after vpermd) in-place using scratch `tmp` and mask `km`.
    .macro ENC_BW_REG reg, tmp, km
    vpshufb   %zmm17, %zmm\reg, %zmm\reg
    vpandd    %zmm18, %zmm\reg, %zmm\tmp
    vpandd    %zmm20, %zmm\reg, %zmm\reg
    vpmulhuw  %zmm19, %zmm\tmp, %zmm\tmp
    vpmullw   %zmm21, %zmm\reg, %zmm\reg
    vpord     %zmm\tmp, %zmm\reg, %zmm\reg
    vpsubusb  %zmm22, %zmm\reg, %zmm\tmp
    vpcmpgtb  %zmm23, %zmm\reg, %k\km
    vpaddb    %zmm24, %zmm\tmp, %zmm\tmp{{%k\km}}
    vpshufb   %zmm\tmp, %zmm25, %zmm\tmp
    vpaddb    %zmm\tmp, %zmm\reg, %zmm\reg
    .endm

    // Encode 4 blocks (192B -> 256B), all 4 loads precede all 4 stores.
    .macro ENC_BW_4 base_in, base_out, store_op
    vpermd    (\base_in + 0)(%rdi), %zmm16, %zmm0
    vpermd    (\base_in + 48)(%rdi), %zmm16, %zmm1
    vpermd    (\base_in + 96)(%rdi), %zmm16, %zmm2
    vpermd    (\base_in + 144)(%rdi), %zmm16, %zmm3
    ENC_BW_REG 0, 4, 2
    ENC_BW_REG 1, 5, 3
    ENC_BW_REG 2, 6, 4
    ENC_BW_REG 3, 7, 5
    \store_op %zmm0, (\base_out + 0)(%rsi)
    \store_op %zmm1, (\base_out + 64)(%rsi)
    \store_op %zmm2, (\base_out + 128)(%rsi)
    \store_op %zmm3, (\base_out + 192)(%rsi)
    .endm

    // =========================================================================
    // Cached AVX-512 BW/VL (no-VBMI) encoder
    // =========================================================================
    YOLOW_FN yolow64_encode_bw
    mov %rdi, %r8
    LOAD_BW_ENC_CONSTS

    cmp $400, %rdx
    jb .Lebw_rem4

    cmp $524288, %rdx
    jbe .Lebw_loop8_nopf_entry
    sub $8576, %rdx
    .p2align 5
.Lebw_loop8_pf:
    prefetcht0 8192(%rdi)
    prefetcht0 8256(%rdi)
    prefetcht0 8320(%rdi)
    prefetcht0 8384(%rdi)
    prefetcht0 8448(%rdi)
    prefetcht0 8512(%rdi)
    ENC_BW_4 0, 0, vmovdqu64
    ENC_BW_4 192, 256, vmovdqu64
    add $384, %rdi
    add $512, %rsi
    sub $384, %rdx
    ja .Lebw_loop8_pf
    add $8576, %rdx

.Lebw_loop8_nopf_entry:
    cmp $400, %rdx
    jb .Lebw_rem4
    sub $400, %rdx
    .p2align 5
.Lebw_loop8_nopf:
    ENC_BW_4 0, 0, vmovdqu64
    ENC_BW_4 192, 256, vmovdqu64
    add $384, %rdi
    add $512, %rsi
    sub $384, %rdx
    jae .Lebw_loop8_nopf
    add $400, %rdx

.Lebw_rem4:
    cmp $208, %rdx
    jb .Lebw_rem1
    ENC_BW_4 0, 0, vmovdqu64
    add $192, %rdi
    add $256, %rsi
    sub $192, %rdx

.Lebw_rem1:
    cmp $64, %rdx
    jb .Lebw_tail48
    .p2align 4
.Lebw_loop1:
    vpermd    0(%rdi), %zmm16, %zmm0
    ENC_BW_REG 0, 1, 2
    vmovdqu64 %zmm0, 0(%rsi)
    add $48, %rdi
    add $64, %rsi
    sub $48, %rdx
    cmp $64, %rdx
    jae .Lebw_loop1

.Lebw_tail48:
    cmp $48, %rdx
    jb .Lebw_overlap
    movabs $0x0000ffffffffffff, %rax
    kmovq     %rax, %k1
    vmovdqu8  0(%rdi), %zmm0{{%k1}}{{z}}
    vpermd    %zmm0, %zmm16, %zmm0
    ENC_BW_REG 0, 1, 2
    vmovdqu64 %zmm0, 0(%rsi)
    add $48, %rdi
    add $64, %rsi
    sub $48, %rdx

.Lebw_overlap:
    cmp $3, %rdx
    jb .Lebw_done
    movabs $0x0000ffffffffffff, %rax
    kmovq     %rax, %k1
    imul $43691, %rdx, %rax
    shr $17, %rax
    lea (%rax, %rax, 2), %r11
    add %r11, %rdi
    shl $2, %rax
    add %rax, %rsi
    vmovdqu8  -48(%rdi), %zmm0{{%k1}}{{z}}
    vpermd    %zmm0, %zmm16, %zmm0
    ENC_BW_REG 0, 1, 2
    vmovdqu64 %zmm0, -64(%rsi)

.Lebw_done:
    mov %rdi, %rax
    sub %r8, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_encode_bw

    // =========================================================================
    // Streaming (64B aligned vmovntdq %zmm) AVX-512 BW/VL encoder
    // =========================================================================
    YOLOW_FN yolow64_encode_bw_nt
    mov %rdi, %r8
    LOAD_BW_ENC_CONSTS
    movabs $0x0000ffffffffffff, %rax
    kmovq     %rax, %k1

    mov %rsi, %r9
    neg %r9
    and $63, %r9
    jz .Lebwnt_aligned
    vmovdqu8  0(%rdi), %zmm0{{%k1}}{{z}}
    vpermd    %zmm0, %zmm16, %zmm0
    ENC_BW_REG 0, 1, 2
    mov $1, %rax
    mov %r9, %rcx
    shl %cl, %rax
    dec %rax
    kmovq     %rax, %k6
    vmovdqu8  %zmm0, 0(%rsi){{%k6}}
    mov %r9, %r10
    shr $2, %r10
    lea (%r10, %r10, 2), %r10
    add %r10, %rdi
    add %r9, %rsi
    sub %r10, %rdx

.Lebwnt_aligned:
    cmp $400, %rdx
    jb .Lebwnt_rem4

    cmp $8576, %rdx
    jbe .Lebwnt_loop8_nopf_entry
    sub $8576, %rdx
    .p2align 5
.Lebwnt_loop8_pf:
    prefetcht0 8192(%rdi)
    prefetcht0 8256(%rdi)
    prefetcht0 8320(%rdi)
    prefetcht0 8384(%rdi)
    prefetcht0 8448(%rdi)
    prefetcht0 8512(%rdi)
    ENC_BW_4 0, 0, vmovntdq
    ENC_BW_4 192, 256, vmovntdq
    add $384, %rdi
    add $512, %rsi
    sub $384, %rdx
    ja .Lebwnt_loop8_pf
    add $8576, %rdx

.Lebwnt_loop8_nopf_entry:
    cmp $400, %rdx
    jb .Lebwnt_rem4
    sub $400, %rdx
    .p2align 5
.Lebwnt_loop8_nopf:
    ENC_BW_4 0, 0, vmovntdq
    ENC_BW_4 192, 256, vmovntdq
    add $384, %rdi
    add $512, %rsi
    sub $384, %rdx
    jae .Lebwnt_loop8_nopf
    add $400, %rdx

.Lebwnt_rem4:
    cmp $208, %rdx
    jb .Lebwnt_rem1
    ENC_BW_4 0, 0, vmovntdq
    add $192, %rdi
    add $256, %rsi
    sub $192, %rdx

.Lebwnt_rem1:
    cmp $64, %rdx
    jb .Lebwnt_tail48
    .p2align 4
.Lebwnt_loop1:
    vpermd    0(%rdi), %zmm16, %zmm0
    ENC_BW_REG 0, 1, 2
    vmovntdq  %zmm0, 0(%rsi)
    add $48, %rdi
    add $64, %rsi
    sub $48, %rdx
    cmp $64, %rdx
    jae .Lebwnt_loop1

.Lebwnt_tail48:
    cmp $48, %rdx
    jb .Lebwnt_overlap
    vmovdqu8  0(%rdi), %zmm0{{%k1}}{{z}}
    vpermd    %zmm0, %zmm16, %zmm0
    ENC_BW_REG 0, 1, 2
    vmovntdq  %zmm0, 0(%rsi)
    add $48, %rdi
    add $64, %rsi
    sub $48, %rdx

.Lebwnt_overlap:
    sfence
    cmp $3, %rdx
    jb .Lebwnt_done
    imul $43691, %rdx, %rax
    shr $17, %rax
    lea (%rax, %rax, 2), %r11
    add %r11, %rdi
    shl $2, %rax
    add %rax, %rsi
    vmovdqu8  -48(%rdi), %zmm0{{%k1}}{{z}}
    vpermd    %zmm0, %zmm16, %zmm0
    ENC_BW_REG 0, 1, 2
    vmovdqu64 %zmm0, -64(%rsi)

.Lebwnt_done:
    mov %rdi, %rax
    sub %r8, %rax
    vzeroupper
    ret
    YOLOW_END yolow64_encode_bw_nt
"#
);
