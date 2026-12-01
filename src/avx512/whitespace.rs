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

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn load_sub16(mut src: *const u8, rem: usize) -> __m128i {
    let mut lo = 0u64;
    let mut hi = 0u64;
    let mut has_lo = false;
    if rem & 8 != 0 {
        lo = unsafe { (src as *const u64).read_unaligned().to_le() };
        src = unsafe { src.add(8) };
        has_lo = true;
    }
    let mut tail = 0u64;
    let mut tshift = 0u32;
    if rem & 4 != 0 {
        tail = unsafe { (src as *const u32).read_unaligned().to_le() } as u64;
        src = unsafe { src.add(4) };
        tshift = 32;
    }
    if rem & 2 != 0 {
        tail |= (unsafe { (src as *const u16).read_unaligned().to_le() } as u64) << tshift;
        src = unsafe { src.add(2) };
        tshift += 16;
    }
    if rem & 1 != 0 {
        tail |= (unsafe { *src } as u64) << tshift;
    }
    if has_lo {
        hi = tail;
    } else {
        lo = tail;
    }
    _mm_set_epi64x(hi as i64, lo as i64)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn load_up_to_63(src: *const u8, n: usize) -> __m512i {
    debug_assert!((1..=63).contains(&n));
    if n >= 48 {
        let lo = unsafe { _mm256_loadu_si256(src.cast()) };
        let mid = unsafe { _mm_loadu_si128(src.add(32).cast()) };
        let hi = unsafe { load_sub16(src.add(48), n - 48) };
        let z = _mm512_inserti32x4::<2>(_mm512_zextsi256_si512(lo), mid);
        _mm512_inserti32x4::<3>(z, hi)
    } else if n >= 32 {
        let lo = unsafe { _mm256_loadu_si256(src.cast()) };
        let hi = unsafe { load_sub16(src.add(32), n - 32) };
        _mm512_inserti32x4::<2>(_mm512_zextsi256_si512(lo), hi)
    } else if n >= 16 {
        let lo = unsafe { _mm_loadu_si128(src.cast()) };
        let hi = unsafe { load_sub16(src.add(16), n - 16) };
        _mm512_zextsi256_si512(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi))
    } else {
        _mm512_zextsi128_si512(unsafe { load_sub16(src, n) })
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn store_up_to_63(mut dst: *mut u8, v: __m512i, n: usize) {
    debug_assert!((1..=63).contains(&n));
    let mut y = _mm512_castsi512_si256(v);
    if n & 32 != 0 {
        unsafe { _mm256_storeu_si256(dst.cast(), y) };
        dst = unsafe { dst.add(32) };
        y = _mm512_extracti64x4_epi64::<1>(v);
    }
    let mut x = _mm256_castsi256_si128(y);
    if n & 16 != 0 {
        unsafe { _mm_storeu_si128(dst.cast(), x) };
        dst = unsafe { dst.add(16) };
        x = _mm256_extracti128_si256::<1>(y);
    }
    if n & 8 != 0 {
        unsafe { _mm_storel_epi64(dst.cast(), x) };
        dst = unsafe { dst.add(8) };
        x = _mm_srli_si128::<8>(x);
    }
    if n & 4 != 0 {
        unsafe { (dst as *mut i32).write_unaligned(_mm_cvtsi128_si32(x)) };
        dst = unsafe { dst.add(4) };
        x = _mm_srli_si128::<4>(x);
    }
    if n & 3 != 0 {
        let mut w = _mm_cvtsi128_si32(x) as u32;
        if n & 2 != 0 {
            unsafe { (dst as *mut u16).write_unaligned(w as u16) };
            dst = unsafe { dst.add(2) };
            w >>= 16;
        }
        if n & 1 != 0 {
            unsafe { *dst = w as u8 };
        }
    }
}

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
            let m = if input.len() >= 64 {
                let b = unsafe { _mm512_loadu_si512(input.as_ptr().add(input.len() - 64).cast()) };
                _mm512_cmpeq_epi8_mask(b, eq) >> (64 - rem)
            } else {
                let k = (1u64 << rem) - 1;
                let b = unsafe { load_up_to_63(input.as_ptr().add(at), rem) };
                _mm512_mask_cmpeq_epi8_mask(k, b, eq)
            };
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
            let m = if input.len() >= 64 {
                let b = unsafe { _mm512_loadu_si512(input.as_ptr().add(input.len() - 64).cast()) };
                (_mm512_cmpeq_epi8_mask(b, eq)
                    | _mm512_cmpeq_epi8_mask(b, _mm512_shuffle_epi8(lut, b)))
                    >> (64 - rem)
            } else {
                let k = (1u64 << rem) - 1;
                let b = unsafe { load_up_to_63(input.as_ptr().add(at), rem) };
                _mm512_mask_cmpeq_epi8_mask(k, b, eq)
                    | _mm512_mask_cmpeq_epi8_mask(k, b, _mm512_shuffle_epi8(lut, b))
            };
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
/// stay off the microcoded memory-operand `vpcompressb` path, and exact unmasked
/// sub-vector loads/stores near the buffer end (zero spill, zero masked-memory
/// 4 KiB page-cross stalls on Zen 5).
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
        let bytes = unsafe { load_up_to_63(src.add(read), rem) };
        let ws_mask = _mm512_cmpeq_epi8_mask(bytes, _mm512_shuffle_epi8(lut, bytes));
        let keep = in_mask & !ws_mask;
        let kept = keep.count_ones() as usize;
        if kept != 0 {
            let packed = _mm512_maskz_compress_epi8(keep, bytes);
            unsafe { store_up_to_63(dst.add(written).cast(), packed, kept) };
            written += kept;
        }
    }
    (count, written)
}
