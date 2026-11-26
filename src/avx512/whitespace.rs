//! AVX-512 whitespace detection and VBMI2 (`vpcompressb`) compaction kernels.
//!
//! Combines Langdale & Lemire's single-`vpshufb` nibble classification
//! (`simdjson`, VLDB 2019) widened to 512-bit AVX-512BW opmasks with fully
//! branchless AVX-512 VBMI2 register-to-register `vpcompressb` stream
//! compaction (Polychroniou, Raghavan & Ross, SIGMOD 2015), eliminating
//! data-dependent branch mispredictions across all whitespace densities
//! (including maximum-entropy `p ≈ 1 - 2^(-1/64) ≈ 1.08%`).

use std::arch::x86_64::*;
use std::mem::MaybeUninit;

#[repr(C, align(64))]
struct Align64([u8; 64]);

/// 512-bit nibble classification table for `{' ', '\t', '\n', '\r'}`.
/// `vpshufb(WS_LUT, b) == b` iff `b` is one of those four ASCII bytes.
const WS_LUT: Align64 = Align64([
    0x20, 0, 0, 0, 0, 0, 0, 0, 0, 0x09, 0x0a, 0, 0, 0x0d, 0, 0, //
    0x20, 0, 0, 0, 0, 0, 0, 0, 0, 0x09, 0x0a, 0, 0, 0x0d, 0, 0, //
    0x20, 0, 0, 0, 0, 0, 0, 0, 0, 0x09, 0x0a, 0, 0, 0x0d, 0, 0, //
    0x20, 0, 0, 0, 0, 0, 0, 0, 0, 0x09, 0x0a, 0, 0, 0x0d, 0, 0,
]);

/// Returns the first `=` byte, and (when `whitespace` is true) the first
/// ASCII space, tab, CR or LF, scanning 128 bytes per iteration using AVX-512BW.
///
/// # Safety
/// AVX-512F, AVX-512BW, and AVX-512VL must be available.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(crate) unsafe fn first_special(input: &[u8], whitespace: bool) -> Option<usize> {
    let eq = _mm512_set1_epi8(b'=' as i8);
    let mut at = 0usize;
    if !whitespace {
        while input.len() - at >= 128 {
            let b0 = unsafe { _mm512_loadu_si512(input.as_ptr().add(at).cast()) };
            let b1 = unsafe { _mm512_loadu_si512(input.as_ptr().add(at + 64).cast()) };
            let m0 = _mm512_cmpeq_epi8_mask(b0, eq);
            let m1 = _mm512_cmpeq_epi8_mask(b1, eq);
            if (m0 | m1) != 0 {
                return if m0 != 0 {
                    Some(at + m0.trailing_zeros() as usize)
                } else {
                    Some(at + 64 + m1.trailing_zeros() as usize)
                };
            }
            at += 128;
        }
        while input.len() - at >= 64 {
            let b = unsafe { _mm512_loadu_si512(input.as_ptr().add(at).cast()) };
            let m = _mm512_cmpeq_epi8_mask(b, eq);
            if m != 0 {
                return Some(at + m.trailing_zeros() as usize);
            }
            at += 64;
        }
        if at < input.len() {
            let rem = input.len() - at;
            let k = (1u64 << rem) - 1;
            let b = unsafe { _mm512_maskz_loadu_epi8(k, input.as_ptr().add(at).cast()) };
            let m = _mm512_mask_cmpeq_epi8_mask(k, b, eq);
            if m != 0 {
                return Some(at + m.trailing_zeros() as usize);
            }
        }
    } else {
        let lut = unsafe { _mm512_load_si512(WS_LUT.0.as_ptr().cast()) };
        while input.len() - at >= 128 {
            let b0 = unsafe { _mm512_loadu_si512(input.as_ptr().add(at).cast()) };
            let b1 = unsafe { _mm512_loadu_si512(input.as_ptr().add(at + 64).cast()) };
            let m0 = _mm512_cmpeq_epi8_mask(b0, eq)
                | _mm512_cmpeq_epi8_mask(b0, _mm512_shuffle_epi8(lut, b0));
            let m1 = _mm512_cmpeq_epi8_mask(b1, eq)
                | _mm512_cmpeq_epi8_mask(b1, _mm512_shuffle_epi8(lut, b1));
            if (m0 | m1) != 0 {
                return if m0 != 0 {
                    Some(at + m0.trailing_zeros() as usize)
                } else {
                    Some(at + 64 + m1.trailing_zeros() as usize)
                };
            }
            at += 128;
        }
        while input.len() - at >= 64 {
            let b = unsafe { _mm512_loadu_si512(input.as_ptr().add(at).cast()) };
            let m = _mm512_cmpeq_epi8_mask(b, eq)
                | _mm512_cmpeq_epi8_mask(b, _mm512_shuffle_epi8(lut, b));
            if m != 0 {
                return Some(at + m.trailing_zeros() as usize);
            }
            at += 64;
        }
        if at < input.len() {
            let rem = input.len() - at;
            let k = (1u64 << rem) - 1;
            let b = unsafe { _mm512_maskz_loadu_epi8(k, input.as_ptr().add(at).cast()) };
            let m = _mm512_mask_cmpeq_epi8_mask(k, b, eq)
                | _mm512_mask_cmpeq_epi8_mask(k, b, _mm512_shuffle_epi8(lut, b));
            if m != 0 {
                return Some(at + m.trailing_zeros() as usize);
            }
        }
    }
    None
}

/// Copies a prefix of `input` into `output`, omitting ASCII space, tab, CR and LF,
/// using AVX-512 VBMI2 register-to-register `vpcompressb` (64 bytes/iter).
///
/// Uses full 64-byte unaligned stores when `output.len() - written >= 64` to
/// stay off the microcoded memory-operand `vpcompressb` path, and exact masked
/// stores (`vmovdqu8 {k}`) near the buffer end for zero trailing spill.
///
/// # Safety
/// AVX-512F, AVX-512BW, AVX-512VL, AVX-512VBMI2, and POPCNT must be available.
/// The returned prefix `output[..written]` is initialized.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt")]
pub(crate) unsafe fn filter_whitespace_vbmi2(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> (usize, usize) {
    let count = input.len().min(output.len());
    let (mut read, mut written) = (0usize, 0usize);
    let lut = unsafe { _mm512_load_si512(WS_LUT.0.as_ptr().cast()) };
    let src = input.as_ptr();
    let dst = output.as_mut_ptr();

    while count - read >= 64 {
        let bytes = unsafe { _mm512_loadu_si512(src.add(read).cast()) };
        let ws_mask = _mm512_cmpeq_epi8_mask(bytes, _mm512_shuffle_epi8(lut, bytes));
        let keep = !ws_mask;
        let packed = _mm512_maskz_compress_epi8(keep, bytes);
        // SAFETY: `written <= read` and `count <= output.len()`, so
        // `output.len() - written >= count - read >= 64` holds unconditionally.
        unsafe { _mm512_storeu_si512(dst.add(written).cast(), packed) };
        written += keep.count_ones() as usize;
        read += 64;
    }

    let rem = count - read;
    if rem != 0 {
        let in_mask = (1u64 << rem) - 1;
        let bytes = unsafe { _mm512_maskz_loadu_epi8(in_mask, src.add(read).cast()) };
        let ws_mask = _mm512_cmpeq_epi8_mask(bytes, _mm512_shuffle_epi8(lut, bytes));
        let keep = in_mask & !ws_mask;
        let kept = keep.count_ones() as usize;
        if kept != 0 {
            let packed = _mm512_maskz_compress_epi8(keep, bytes);
            let out_mask = (1u64 << kept) - 1;
            unsafe { _mm512_mask_storeu_epi8(dst.add(written).cast(), out_mask, packed) };
            written += kept;
        }
    }
    (count, written)
}
