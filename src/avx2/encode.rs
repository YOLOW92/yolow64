//! AVX2 encoding kernels.

use super::encode_asm::{
    STD_ENC_PARAMS, URL_ENC_PARAMS, yolow64_encode_avx2, yolow64_encode_avx2_nt,
};
use crate::Alphabet;
use crate::tables::{STANDARD_PAIRS, URL_PAIRS};
use std::arch::asm;
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

/// Fast hand-scheduled AVX2 assembly encoder (`input.len() >= 24`, cached stores).
///
/// # Safety
/// AVX2 must be available, `input.len() >= 24`, and `output` must hold all
/// complete 3-byte groups (`input.len() / 3 * 4`).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn encode_fast_asm(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert!(input.len() >= 24);
    let params = match alphabet {
        Alphabet::Standard => &STD_ENC_PARAMS,
        Alphabet::UrlSafe => &URL_ENC_PARAMS,
    };
    unsafe {
        yolow64_encode_avx2(
            input.as_ptr(),
            output.as_mut_ptr().cast(),
            input.len(),
            params,
        )
    }
}

/// Fast hand-scheduled AVX2 assembly streaming encoder using 32-byte
/// `vmovntdq %ymm` stores.
///
/// Because `gcd(4, 32) = 4`, any 4-byte-aligned output pointer (`dst % 4 == 0`)
/// is aligned to a 32-byte boundary by peeling `0..=7` three-byte groups
/// (`<= 21` input bytes) before entering the 32-byte software-pipelined NT loop.
///
/// # Safety
/// AVX2 must be available, `input.len() >= 48`, `output` must be 4-byte
/// aligned and hold `input.len() / 3 * 4` bytes.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn encode_fast_asm_nt(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert!(input.len() >= 48);
    let dst_ptr = output.as_mut_ptr().cast::<u8>();
    let dst_addr = dst_ptr as usize;
    debug_assert_eq!(dst_addr % 4, 0);

    let align_bytes = (32 - (dst_addr & 31)) & 31;
    let peel_groups = align_bytes >> 2;
    let peel_in = peel_groups * 3;
    if peel_groups != 0 {
        let pairs = match alphabet {
            Alphabet::Standard => &STANDARD_PAIRS,
            Alphabet::UrlSafe => &URL_PAIRS,
        };
        let src = input.as_ptr();
        for i in 0..peel_groups {
            // SAFETY: `peel_groups <= 7`, `input.len() >= 48 > 21`, and
            // `output` holds `input.len() / 3 * 4 >= 64 > 28` bytes.
            unsafe {
                let p = src.add(i * 3);
                let a = *p as usize;
                let b = *p.add(1) as usize;
                let c = *p.add(2) as usize;
                let first = *pairs.get_unchecked((a << 4) | (b >> 4));
                let second = *pairs.get_unchecked(((b & 15) << 8) | c);
                let word = (first as u32) | ((second as u32) << 16);
                (dst_ptr.add(i * 4) as *mut u32).write_unaligned(word);
            }
        }
    }

    let params = match alphabet {
        Alphabet::Standard => &STD_ENC_PARAMS,
        Alphabet::UrlSafe => &URL_ENC_PARAMS,
    };
    // SAFETY: `dst_ptr.add(align_bytes)` is 32-byte aligned, `input.len() - peel_in >= 27 >= 24`,
    // and the remaining output holds all complete 3-byte groups.
    let consumed = unsafe {
        yolow64_encode_avx2_nt(
            input.as_ptr().add(peel_in),
            dst_ptr.add(align_bytes),
            input.len() - peel_in,
            params,
        )
    };
    peel_in + consumed
}

/// Pin `vpmulhuw` directly so LLVM cannot lower `_mm256_mulhi_epu16` with
/// constant operands into widening/shift sequences.
///
/// # Safety
/// AVX2 must be available.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn mulhi_epu16(a: __m256i, b: __m256i) -> __m256i {
    let out: __m256i;
    // SAFETY: the caller guarantees AVX2; pure register-to-register instruction.
    unsafe {
        asm!(
            "vpmulhuw {a}, {b}, {a}",
            a = inout(ymm_reg) a => out,
            b = in(ymm_reg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    out
}

/// Pin `vpmullw` directly so LLVM cannot replace `_mm256_mullo_epi16` with
/// shifts without requiring `std::hint::black_box` barriers.
///
/// # Safety
/// AVX2 must be available.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mullo_epi16(a: __m256i, b: __m256i) -> __m256i {
    let out: __m256i;
    // SAFETY: the caller guarantees AVX2; pure register-to-register instruction.
    unsafe {
        asm!(
            "vpmullw {a}, {b}, {a}",
            a = inout(ymm_reg) a => out,
            b = in(ymm_reg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    out
}

/// Pin 128-bit `vpmulhuw` for XMM short kernels.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mulhi_epu16_128(a: __m128i, b: __m128i) -> __m128i {
    let out: __m128i;
    unsafe {
        asm!(
            "vpmulhuw {a}, {b}, {a}",
            a = inout(xmm_reg) a => out,
            b = in(xmm_reg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    out
}

/// Pin 128-bit `vpmullw` for XMM short kernels.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mullo_epi16_128(a: __m128i, b: __m128i) -> __m128i {
    let out: __m128i;
    unsafe {
        asm!(
            "vpmullw {a}, {b}, {a}",
            a = inout(xmm_reg) a => out,
            b = in(xmm_reg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    out
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn encode_12_xmm(bytes: __m128i, alphabet: Alphabet) -> __m128i {
    let (s62, s63) = match alphabet {
        Alphabet::Standard => (-19i8, -16i8),
        Alphabet::UrlSafe => (-17i8, 32i8),
    };
    let vh = _mm_setr_epi8(1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10);
    let mask_high = _mm_set1_epi32(0x0fc0fc00);
    let mask_low = _mm_set1_epi32(0x003f_03f0);
    let offsets = _mm_setr_epi8(
        65, 71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, s62, s63, 0, 0,
    );
    let x = _mm_shuffle_epi8(bytes, vh);
    let high = unsafe { mulhi_epu16_128(_mm_and_si128(x, mask_high), _mm_set1_epi32(0x04000040)) };
    let low = unsafe { mullo_epi16_128(_mm_and_si128(x, mask_low), _mm_set1_epi32(0x01000010)) };
    let values = _mm_or_si128(high, low);
    let class = _mm_sub_epi8(
        _mm_subs_epu8(values, _mm_set1_epi8(51)),
        _mm_cmpgt_epi8(values, _mm_set1_epi8(25)),
    );
    _mm_add_epi8(values, _mm_shuffle_epi8(offsets, class))
}

/// Encode the first 12 bytes into 16 characters using pure 128-bit XMM (no `vzeroupper`).
///
/// # Safety
/// AVX2 must be available, `input.len() >= 12`, and `output` must hold 16 bytes.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn encode_12(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert!(input.len() >= 12);
    debug_assert!(output.len() >= 16);
    let src = input.as_ptr();
    // SAFETY: caller guarantees `input.len() >= 12`.
    let bytes = unsafe {
        let lo = _mm_loadl_epi64(src.cast());
        let hi32 = (src.add(8) as *const i32).read_unaligned();
        _mm_insert_epi32::<2>(lo, hi32)
    };
    let result = unsafe { encode_12_xmm(bytes, alphabet) };
    // SAFETY: the caller guarantees 16 output bytes.
    unsafe { _mm_storeu_si128(output.as_mut_ptr().cast(), result) };
    16
}

/// Convert the 24-byte layout to 32 Base64 characters.
///
/// # Safety
/// AVX2 must be available.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn convert_24(bytes: __m256i, alphabet: Alphabet) -> __m256i {
    let mul_high = _mm256_set1_epi32(0x04000040);
    let mul_low = _mm256_set1_epi32(0x01000010);
    let (s62, s63) = match alphabet {
        Alphabet::Standard => (-19, -16),
        Alphabet::UrlSafe => (-17, 32),
    };
    let offsets = _mm256_setr_epi8(
        65, 71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, s62, s63, 0, 0, 65, 71, -4, -4, -4, -4, -4,
        -4, -4, -4, -4, -4, s62, s63, 0, 0,
    );
    let shuffle = _mm256_setr_epi8(
        1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10, 5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11,
        14, 13, 15, 14,
    );
    let mask_high = _mm256_set1_epi32(0x0fc0fc00);
    let mask_low = _mm256_set1_epi32(0x003f_03f0);
    let fifty_one = _mm256_set1_epi8(51);
    let twenty_five = _mm256_set1_epi8(25);

    let x = _mm256_shuffle_epi8(bytes, shuffle);
    // SAFETY: AVX2 is available.
    let high = unsafe { mulhi_epu16(_mm256_and_si256(x, mask_high), mul_high) };
    let low = unsafe { mullo_epi16(_mm256_and_si256(x, mask_low), mul_low) };
    let values = _mm256_or_si256(high, low);
    let class = _mm256_sub_epi8(
        _mm256_subs_epu8(values, fifty_one),
        _mm256_cmpgt_epi8(values, twenty_five),
    );
    _mm256_add_epi8(values, _mm256_shuffle_epi8(offsets, class))
}

/// Encode exactly 8 bytes into 12 padded characters using pure 128-bit XMM
/// (no YMM registers, no `vzeroupper`, no overlapping byte store).
///
/// # Safety
/// AVX2 must be available and `output` must hold 12 bytes. The caller must
/// request padding: the result ends in one `=`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn encode_8(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert_eq!(input.len(), 8);
    debug_assert!(output.len() >= 12);
    // `_mm_loadl_epi64` loads bytes 0..8 and hardware-zeroes bytes 8..15.
    let bytes = unsafe { _mm_loadl_epi64(input.as_ptr().cast()) };
    let res = unsafe { encode_12_xmm(bytes, alphabet) };
    let hi32 = ((_mm_extract_epi32::<2>(res) as u32) & 0x00ff_ffff) | ((b'=' as u32) << 24);
    let dst = output.as_mut_ptr();
    // SAFETY: the caller guarantees 12 output bytes.
    unsafe {
        _mm_storel_epi64(dst.cast(), res);
        (dst.add(8) as *mut u32).write_unaligned(hi32);
    }
    12
}

/// Encode exactly 16 bytes into 24 padded characters.
///
/// # Safety
/// AVX2 must be available and `output` must hold 24 bytes. The caller must
/// request padding: the result ends in `==`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn encode_16(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert_eq!(input.len(), 16);
    debug_assert!(output.len() >= 24);
    let lo = unsafe { _mm_loadu_si128(input.as_ptr().cast()) };
    // Bytes 8..16 followed by eight zeros complete the 24-byte conversion
    // layout without reading past the 16-byte input.
    let hi = unsafe { _mm_loadl_epi64(input.as_ptr().add(8).cast()) };
    let bytes = _mm256_set_m128i(hi, lo);
    let result = unsafe { convert_24(bytes, alphabet) };
    let first = _mm256_castsi256_si128(result);
    let second = _mm256_extracti128_si256::<1>(result);
    let tail64 =
        ((_mm_cvtsi128_si64(second) as u64) & 0x0000_ffff_ffff_ffff) | 0x3d3d_0000_0000_0000;
    let dst = output.as_mut_ptr();
    // SAFETY: the caller guarantees 24 output bytes.
    unsafe {
        _mm_storeu_si128(dst.cast(), first);
        (dst.add(16) as *mut u64).write_unaligned(tail64);
    }
    24
}

/// Encode exactly 24 bytes into 32 characters (no padding).
///
/// # Safety
/// AVX2 must be available, `input.len() == 24`, and `output.len() >= 32`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn encode_24(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert_eq!(input.len(), 24);
    debug_assert!(output.len() >= 32);
    let lo = unsafe { _mm_loadu_si128(input.as_ptr().cast()) };
    let hi = unsafe { _mm_loadu_si128(input.as_ptr().add(8).cast()) };
    let result = unsafe { convert_24(_mm256_set_m128i(hi, lo), alphabet) };
    unsafe { _mm256_storeu_si256(output.as_mut_ptr().cast(), result) };
    32
}

/// Encode exactly 48 bytes into 64 characters (no padding).
///
/// # Safety
/// AVX2 must be available, `input.len() == 48`, and `output.len() >= 64`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn encode_48(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert_eq!(input.len(), 48);
    debug_assert!(output.len() >= 64);
    let mul_high = _mm256_set1_epi32(0x04000040);
    let mul_low = _mm256_set1_epi32(0x01000010);
    let (s62, s63) = match alphabet {
        Alphabet::Standard => (-19, -16),
        Alphabet::UrlSafe => (-17, 32),
    };
    let offsets = _mm256_setr_epi8(
        65, 71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, s62, s63, 0, 0, 65, 71, -4, -4, -4, -4, -4,
        -4, -4, -4, -4, -4, s62, s63, 0, 0,
    );
    let unshifted = _mm256_setr_epi8(
        1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10, 5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11,
        14, 13, 15, 14,
    );
    let mask_high = _mm256_set1_epi32(0x0fc0fc00);
    let mask_low = _mm256_set1_epi32(0x003f_03f0);
    let fifty_one = _mm256_set1_epi8(51);
    let twenty_five = _mm256_set1_epi8(25);
    macro_rules! cvt {
        ($bytes:expr) => {{
            let x = _mm256_shuffle_epi8($bytes, unshifted);
            let high = unsafe { mulhi_epu16(_mm256_and_si256(x, mask_high), mul_high) };
            let low = unsafe { mullo_epi16(_mm256_and_si256(x, mask_low), mul_low) };
            let values = _mm256_or_si256(high, low);
            let class = _mm256_sub_epi8(
                _mm256_subs_epu8(values, fifty_one),
                _mm256_cmpgt_epi8(values, twenty_five),
            );
            _mm256_add_epi8(values, _mm256_shuffle_epi8(offsets, class))
        }};
    }
    let src = input.as_ptr();
    let dst = output.as_mut_ptr();
    let b0 = unsafe {
        _mm256_set_m128i(
            _mm_loadu_si128(src.add(8).cast()),
            _mm_loadu_si128(src.cast()),
        )
    };
    let b1 = unsafe {
        _mm256_set_m128i(
            _mm_loadu_si128(src.add(32).cast()),
            _mm_loadu_si128(src.add(24).cast()),
        )
    };
    let r0 = cvt!(b0);
    let r1 = cvt!(b1);
    unsafe {
        _mm256_storeu_si256(dst.cast(), r0);
        _mm256_storeu_si256(dst.add(32).cast(), r1);
    }
    64
}

/// Encode exactly 96 bytes into 128 characters (no padding).
///
/// # Safety
/// AVX2 must be available, `input.len() == 96`, and `output.len() >= 128`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn encode_96(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert_eq!(input.len(), 96);
    debug_assert!(output.len() >= 128);
    let mul_high = _mm256_set1_epi32(0x04000040);
    let mul_low = _mm256_set1_epi32(0x01000010);
    let (s62, s63) = match alphabet {
        Alphabet::Standard => (-19, -16),
        Alphabet::UrlSafe => (-17, 32),
    };
    let offsets = _mm256_setr_epi8(
        65, 71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, s62, s63, 0, 0, 65, 71, -4, -4, -4, -4, -4,
        -4, -4, -4, -4, -4, s62, s63, 0, 0,
    );
    let unshifted = _mm256_setr_epi8(
        1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10, 5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11,
        14, 13, 15, 14,
    );
    let shifted = _mm256_setr_epi8(
        5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11, 14, 13, 15, 14, 1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7,
        10, 9, 11, 10,
    );
    let mask_high = _mm256_set1_epi32(0x0fc0fc00);
    let mask_low = _mm256_set1_epi32(0x003f_03f0);
    let fifty_one = _mm256_set1_epi8(51);
    let twenty_five = _mm256_set1_epi8(25);
    macro_rules! cvt {
        ($bytes:expr, $shuf:expr) => {{
            let x = _mm256_shuffle_epi8($bytes, $shuf);
            let high = unsafe { mulhi_epu16(_mm256_and_si256(x, mask_high), mul_high) };
            let low = unsafe { mullo_epi16(_mm256_and_si256(x, mask_low), mul_low) };
            let values = _mm256_or_si256(high, low);
            let class = _mm256_sub_epi8(
                _mm256_subs_epu8(values, fifty_one),
                _mm256_cmpgt_epi8(values, twenty_five),
            );
            _mm256_add_epi8(values, _mm256_shuffle_epi8(offsets, class))
        }};
    }
    let src = input.as_ptr();
    let dst = output.as_mut_ptr();
    let b0 = unsafe {
        _mm256_set_m128i(
            _mm_loadu_si128(src.add(8).cast()),
            _mm_loadu_si128(src.cast()),
        )
    };
    let b1 = unsafe { _mm256_loadu_si256(src.add(20).cast()) };
    let b2 = unsafe { _mm256_loadu_si256(src.add(44).cast()) };
    let b3 = unsafe {
        _mm256_set_m128i(
            _mm_loadu_si128(src.add(80).cast()),
            _mm_loadu_si128(src.add(72).cast()),
        )
    };
    let r0 = cvt!(b0, unshifted);
    let r1 = cvt!(b1, shifted);
    let r2 = cvt!(b2, shifted);
    let r3 = cvt!(b3, unshifted);
    unsafe {
        _mm256_storeu_si256(dst.cast(), r0);
        _mm256_storeu_si256(dst.add(32).cast(), r1);
        _mm256_storeu_si256(dst.add(64).cast(), r2);
        _mm256_storeu_si256(dst.add(96).cast(), r3);
    }
    128
}

/// Encode exactly 32 bytes into 44 padded characters in one pass, sharing one
/// set of constants between the 24-byte YMM head and 8-byte XMM tail.
///
/// # Safety
/// AVX2 must be available and `output` must hold 44 bytes. The caller must
/// request padding: the result ends in one `=`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn encode_32(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert_eq!(input.len(), 32);
    debug_assert!(output.len() >= 44);
    let mul_high = _mm256_set1_epi32(0x04000040);
    let mul_low = _mm256_set1_epi32(0x01000010);
    let (s62, s63) = match alphabet {
        Alphabet::Standard => (-19, -16),
        Alphabet::UrlSafe => (-17, 32),
    };
    let offsets = _mm256_setr_epi8(
        65, 71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, s62, s63, 0, 0, 65, 71, -4, -4, -4, -4, -4,
        -4, -4, -4, -4, -4, s62, s63, 0, 0,
    );
    let unshifted = _mm256_setr_epi8(
        1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10, 5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11,
        14, 13, 15, 14,
    );
    let mask_high = _mm256_set1_epi32(0x0fc0fc00);
    let mask_low = _mm256_set1_epi32(0x003f_03f0);
    let fifty_one = _mm256_set1_epi8(51);
    let twenty_five = _mm256_set1_epi8(25);

    let src = input.as_ptr();
    let dst = output.as_mut_ptr();
    let b0 = unsafe {
        _mm256_set_m128i(
            _mm_loadu_si128(src.add(8).cast()),
            _mm_loadu_si128(src.cast()),
        )
    };
    let tail_in = unsafe { _mm_loadl_epi64(src.add(24).cast()) };

    let x0 = _mm256_shuffle_epi8(b0, unshifted);
    let h0 = unsafe { mulhi_epu16(_mm256_and_si256(x0, mask_high), mul_high) };
    let l0 = unsafe { mullo_epi16(_mm256_and_si256(x0, mask_low), mul_low) };
    let v0 = _mm256_or_si256(h0, l0);
    let c0 = _mm256_sub_epi8(
        _mm256_subs_epu8(v0, fifty_one),
        _mm256_cmpgt_epi8(v0, twenty_five),
    );
    let r0 = _mm256_add_epi8(v0, _mm256_shuffle_epi8(offsets, c0));

    // Reuse the low 128-bit lane of every constant for the 8-byte tail (zero extra loads).
    let xt = _mm_shuffle_epi8(tail_in, _mm256_castsi256_si128(unshifted));
    let ht = unsafe {
        mulhi_epu16_128(
            _mm_and_si128(xt, _mm256_castsi256_si128(mask_high)),
            _mm256_castsi256_si128(mul_high),
        )
    };
    let lt = unsafe {
        mullo_epi16_128(
            _mm_and_si128(xt, _mm256_castsi256_si128(mask_low)),
            _mm256_castsi256_si128(mul_low),
        )
    };
    let vt = _mm_or_si128(ht, lt);
    let ct = _mm_sub_epi8(
        _mm_subs_epu8(vt, _mm256_castsi256_si128(fifty_one)),
        _mm_cmpgt_epi8(vt, _mm256_castsi256_si128(twenty_five)),
    );
    let rt = _mm_add_epi8(vt, _mm_shuffle_epi8(_mm256_castsi256_si128(offsets), ct));
    let hi32 = ((_mm_extract_epi32::<2>(rt) as u32) & 0x00ff_ffff) | ((b'=' as u32) << 24);

    // SAFETY: the caller guarantees 44 output bytes.
    unsafe {
        _mm256_storeu_si256(dst.cast(), r0);
        _mm_storel_epi64(dst.add(32).cast(), rt);
        (dst.add(40) as *mut u32).write_unaligned(hi32);
    }
    44
}

/// Encode exactly 64 bytes into 88 padded characters in one pass, sharing one
/// set of constants across all three SIMD blocks (no scalar tail, no division).
///
/// # Safety
/// AVX2 must be available, `input.len() == 64`, and `output.len() >= 88`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn encode_64(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert_eq!(input.len(), 64);
    debug_assert!(output.len() >= 88);
    let mul_high = _mm256_set1_epi32(0x04000040);
    let mul_low = _mm256_set1_epi32(0x01000010);
    let (s62, s63) = match alphabet {
        Alphabet::Standard => (-19, -16),
        Alphabet::UrlSafe => (-17, 32),
    };
    let offsets = _mm256_setr_epi8(
        65, 71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, s62, s63, 0, 0, 65, 71, -4, -4, -4, -4, -4,
        -4, -4, -4, -4, -4, s62, s63, 0, 0,
    );
    let unshifted = _mm256_setr_epi8(
        1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10, 5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11,
        14, 13, 15, 14,
    );
    let shifted = _mm256_setr_epi8(
        5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11, 14, 13, 15, 14, 1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7,
        10, 9, 11, 10,
    );
    let mask_high = _mm256_set1_epi32(0x0fc0fc00);
    let mask_low = _mm256_set1_epi32(0x003f_03f0);
    let fifty_one = _mm256_set1_epi8(51);
    let twenty_five = _mm256_set1_epi8(25);
    macro_rules! cvt {
        ($bytes:expr, $shuf:expr) => {{
            let x = _mm256_shuffle_epi8($bytes, $shuf);
            let high = unsafe { mulhi_epu16(_mm256_and_si256(x, mask_high), mul_high) };
            let low = unsafe { mullo_epi16(_mm256_and_si256(x, mask_low), mul_low) };
            let values = _mm256_or_si256(high, low);
            let class = _mm256_sub_epi8(
                _mm256_subs_epu8(values, fifty_one),
                _mm256_cmpgt_epi8(values, twenty_five),
            );
            _mm256_add_epi8(values, _mm256_shuffle_epi8(offsets, class))
        }};
    }
    let src = input.as_ptr();
    let dst = output.as_mut_ptr();
    let b0 = unsafe {
        _mm256_set_m128i(
            _mm_loadu_si128(src.add(8).cast()),
            _mm_loadu_si128(src.cast()),
        )
    };
    let b1 = unsafe { _mm256_loadu_si256(src.add(20).cast()) };
    let b2 = unsafe {
        _mm256_set_m128i(
            _mm_loadl_epi64(src.add(56).cast()),
            _mm_loadu_si128(src.add(48).cast()),
        )
    };
    let r0 = cvt!(b0, unshifted);
    let r1 = cvt!(b1, shifted);
    let r2 = cvt!(b2, unshifted);
    let r2_hi = _mm256_extracti128_si256::<1>(r2);
    let tail64 =
        ((_mm_cvtsi128_si64(r2_hi) as u64) & 0x0000_ffff_ffff_ffff) | 0x3d3d_0000_0000_0000;
    unsafe {
        _mm256_storeu_si256(dst.cast(), r0);
        _mm256_storeu_si256(dst.add(32).cast(), r1);
        _mm_storeu_si128(dst.add(64).cast(), _mm256_castsi256_si128(r2));
        (dst.add(80) as *mut u64).write_unaligned(tail64);
    }
    88
}

/// Encode exactly 128 bytes into 172 padded characters in one pass, sharing
/// one set of constants across all five YMM blocks and the 8-byte XMM tail.
///
/// # Safety
/// AVX2 must be available, `input.len() == 128`, and `output.len() >= 172`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn encode_128(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert_eq!(input.len(), 128);
    debug_assert!(output.len() >= 172);
    let mul_high = _mm256_set1_epi32(0x04000040);
    let mul_low = _mm256_set1_epi32(0x01000010);
    let (s62, s63) = match alphabet {
        Alphabet::Standard => (-19, -16),
        Alphabet::UrlSafe => (-17, 32),
    };
    let offsets = _mm256_setr_epi8(
        65, 71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, s62, s63, 0, 0, 65, 71, -4, -4, -4, -4, -4,
        -4, -4, -4, -4, -4, s62, s63, 0, 0,
    );
    let unshifted = _mm256_setr_epi8(
        1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10, 5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11,
        14, 13, 15, 14,
    );
    let shifted = _mm256_setr_epi8(
        5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11, 14, 13, 15, 14, 1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7,
        10, 9, 11, 10,
    );
    let mask_high = _mm256_set1_epi32(0x0fc0fc00);
    let mask_low = _mm256_set1_epi32(0x003f_03f0);
    let fifty_one = _mm256_set1_epi8(51);
    let twenty_five = _mm256_set1_epi8(25);
    macro_rules! cvt {
        ($bytes:expr, $shuf:expr) => {{
            let x = _mm256_shuffle_epi8($bytes, $shuf);
            let high = unsafe { mulhi_epu16(_mm256_and_si256(x, mask_high), mul_high) };
            let low = unsafe { mullo_epi16(_mm256_and_si256(x, mask_low), mul_low) };
            let values = _mm256_or_si256(high, low);
            let class = _mm256_sub_epi8(
                _mm256_subs_epu8(values, fifty_one),
                _mm256_cmpgt_epi8(values, twenty_five),
            );
            _mm256_add_epi8(values, _mm256_shuffle_epi8(offsets, class))
        }};
    }
    let src = input.as_ptr();
    let dst = output.as_mut_ptr();
    let b0 = unsafe {
        _mm256_set_m128i(
            _mm_loadu_si128(src.add(8).cast()),
            _mm_loadu_si128(src.cast()),
        )
    };
    let b1 = unsafe { _mm256_loadu_si256(src.add(20).cast()) };
    let b2 = unsafe { _mm256_loadu_si256(src.add(44).cast()) };
    let b3 = unsafe { _mm256_loadu_si256(src.add(68).cast()) };
    let r0 = cvt!(b0, unshifted);
    let r1 = cvt!(b1, shifted);
    let r2 = cvt!(b2, shifted);
    let r3 = cvt!(b3, shifted);
    let b4 = unsafe { _mm256_loadu_si256(src.add(92).cast()) };
    let tail_in = unsafe { _mm_loadl_epi64(src.add(120).cast()) };
    unsafe {
        _mm256_storeu_si256(dst.cast(), r0);
        _mm256_storeu_si256(dst.add(32).cast(), r1);
        _mm256_storeu_si256(dst.add(64).cast(), r2);
        _mm256_storeu_si256(dst.add(96).cast(), r3);
    }
    let r4 = cvt!(b4, shifted);
    let xt = _mm_shuffle_epi8(tail_in, _mm256_castsi256_si128(unshifted));
    let ht = unsafe {
        mulhi_epu16_128(
            _mm_and_si128(xt, _mm256_castsi256_si128(mask_high)),
            _mm256_castsi256_si128(mul_high),
        )
    };
    let lt = unsafe {
        mullo_epi16_128(
            _mm_and_si128(xt, _mm256_castsi256_si128(mask_low)),
            _mm256_castsi256_si128(mul_low),
        )
    };
    let vt = _mm_or_si128(ht, lt);
    let ct = _mm_sub_epi8(
        _mm_subs_epu8(vt, _mm256_castsi256_si128(fifty_one)),
        _mm_cmpgt_epi8(vt, _mm256_castsi256_si128(twenty_five)),
    );
    let rt = _mm_add_epi8(vt, _mm_shuffle_epi8(_mm256_castsi256_si128(offsets), ct));
    let hi32 = ((_mm_extract_epi32::<2>(rt) as u32) & 0x00ff_ffff) | ((b'=' as u32) << 24);
    unsafe {
        _mm256_storeu_si256(dst.add(128).cast(), r4);
        _mm_storel_epi64(dst.add(160).cast(), rt);
        (dst.add(168) as *mut u32).write_unaligned(hi32);
    }
    172
}

/// Encode with two 16-byte loads per 24-byte group instead of one unaligned
/// 32-byte load starting four bytes before the group. This trades four extra
/// load uops per four groups for fewer cache-line-crossing loads.
///
/// # Safety
/// AVX2 must be available and `output` must accommodate 32 bytes per complete
/// 24-byte group.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn encode_load16(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    let mut at = 0usize;
    let mut out = 0usize;
    let mul_high = _mm256_set1_epi32(0x04000040);
    let mul_low = _mm256_set1_epi32(0x01000010);
    let (s62, s63) = match alphabet {
        Alphabet::Standard => (-19, -16),
        Alphabet::UrlSafe => (-17, 32),
    };
    let offsets = _mm256_setr_epi8(
        65, 71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, s62, s63, 0, 0, 65, 71, -4, -4, -4, -4, -4,
        -4, -4, -4, -4, -4, s62, s63, 0, 0,
    );
    let shuffle = _mm256_setr_epi8(
        1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10, 5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11,
        14, 13, 15, 14,
    );
    let mask_high = _mm256_set1_epi32(0x0fc0fc00);
    let mask_low = _mm256_set1_epi32(0x003f_03f0);
    let fifty_one = _mm256_set1_epi8(51);
    let twenty_five = _mm256_set1_epi8(25);

    macro_rules! load_pair {
        ($at:expr) => {{
            // SAFETY: the caller guarantees a complete 24-byte group.
            let lo = unsafe { _mm_loadu_si128(input.as_ptr().add($at).cast()) };
            let hi = unsafe { _mm_loadu_si128(input.as_ptr().add($at + 8).cast()) };
            _mm256_set_m128i(hi, lo)
        }};
    }
    macro_rules! convert {
        ($bytes:expr) => {{
            let x = _mm256_shuffle_epi8($bytes, shuffle);
            // SAFETY: this kernel only runs after AVX2 detection.
            let high = unsafe { mulhi_epu16(_mm256_and_si256(x, mask_high), mul_high) };
            let low = unsafe { mullo_epi16(_mm256_and_si256(x, mask_low), mul_low) };
            let values = _mm256_or_si256(high, low);
            let class = _mm256_sub_epi8(
                _mm256_subs_epu8(values, fifty_one),
                _mm256_cmpgt_epi8(values, twenty_five),
            );
            _mm256_add_epi8(values, _mm256_shuffle_epi8(offsets, class))
        }};
    }

    while input.len() - at >= 96 {
        let b0 = load_pair!(at);
        let b1 = load_pair!(at + 24);
        let b2 = load_pair!(at + 48);
        let b3 = load_pair!(at + 72);
        let r0 = convert!(b0);
        let r1 = convert!(b1);
        let r2 = convert!(b2);
        let r3 = convert!(b3);
        // SAFETY: four complete groups imply room for four 32-byte stores.
        unsafe {
            _mm256_storeu_si256(output.as_mut_ptr().add(out).cast(), r0);
            _mm256_storeu_si256(output.as_mut_ptr().add(out + 32).cast(), r1);
            _mm256_storeu_si256(output.as_mut_ptr().add(out + 64).cast(), r2);
            _mm256_storeu_si256(output.as_mut_ptr().add(out + 96).cast(), r3);
        }
        at += 96;
        out += 128;
    }
    while input.len() - at >= 24 {
        let bytes = load_pair!(at);
        let result = convert!(bytes);
        // SAFETY: one complete group implies room for one 32-byte store.
        unsafe {
            _mm256_storeu_si256(output.as_mut_ptr().add(out).cast(), result);
        }
        at += 24;
        out += 32;
    }
    let groups = (input.len() - at) / 3;
    if groups > 0 && at + groups * 3 >= 24 {
        let end = at + groups * 3;
        let start = end - 24;
        let bytes = load_pair!(start);
        let result = convert!(bytes);
        let out_end = end / 3 * 4;
        // SAFETY: the overlapping final store ends within the encoded length.
        unsafe {
            _mm256_storeu_si256(output.as_mut_ptr().add(out_end - 32).cast(), result);
        }
        at = end;
    }
    at
}
