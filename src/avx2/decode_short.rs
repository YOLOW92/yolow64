//! Fixed-size short AVX2 Base64 decoders (`12..=172` encoded bytes).
//!
//! Each kernel validates and decodes in a single straight-line SIMD pass using
//! De Morgan `vpandn` validation and `vpminub 63` (Standard) / `vpcmpgtb 94`
//! (URL-safe) translation with zero loop overhead and zero output spill.

use crate::Alphabet;
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

use super::decode::{
    HIGH_LUT_DM, ROLL_STD_MINUB, ROLL_URL_SPLIT, STANDARD_MEMBERSHIP, URL_MEMBERSHIP,
    first_bad_lane128, first_bad_lane256, first_invalid,
};

#[cold]
#[inline(never)]
fn short_error(input: &[u8], offset: usize) -> crate::Error {
    let byte = input[offset];
    if byte == b'=' {
        crate::Error::InvalidPadding
    } else {
        crate::Error::InvalidByte { byte, offset }
    }
}

#[cold]
#[inline(never)]
fn short_first_invalid(input: &[u8], alphabet: Alphabet) -> crate::Error {
    let offset = first_invalid(input, alphabet);
    short_error(input, offset)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode16_impl<const URL: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> Result<usize, crate::Error> {
    if output.len() < 12 {
        return Err(crate::Error::OutputTooSmall);
    }
    let low_table = if URL {
        &URL_MEMBERSHIP
    } else {
        &STANDARD_MEMBERSHIP
    };
    let roll = if URL {
        &ROLL_URL_SPLIT
    } else {
        &ROLL_STD_MINUB
    };
    // SAFETY: each table is exactly 16 bytes.
    let low_lut = unsafe { _mm_loadu_si128(low_table.as_ptr().cast()) };
    let roll_lut = unsafe { _mm_loadu_si128(roll.as_ptr().cast()) };
    let high_lut = unsafe { _mm_loadu_si128(HIGH_LUT_DM.as_ptr().cast()) };

    // SAFETY: the caller provides a 16-byte input.
    let bytes = unsafe { _mm_loadu_si128(input.as_ptr().cast()) };
    let high = _mm_and_si128(_mm_srli_epi16::<4>(bytes), _mm_set1_epi8(15));
    let v_lo = _mm_shuffle_epi8(low_lut, bytes);
    let v_hi = _mm_shuffle_epi8(high_lut, high);
    let bad = _mm_andnot_si128(v_lo, v_hi);
    let values = if URL {
        let index = _mm_sub_epi8(high, _mm_cmpgt_epi8(bytes, _mm_set1_epi8(94)));
        _mm_add_epi8(bytes, _mm_shuffle_epi8(roll_lut, index))
    } else {
        let raw = _mm_add_epi8(bytes, _mm_shuffle_epi8(roll_lut, high));
        _mm_min_epu8(raw, _mm_set1_epi8(63))
    };
    let pairs = _mm_maddubs_epi16(values, _mm_set1_epi32(0x0140_0140));
    let groups = _mm_madd_epi16(pairs, _mm_set1_epi32(0x0001_1000));
    let shuffle = _mm_setr_epi8(2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1);
    let packed = _mm_shuffle_epi8(groups, shuffle);
    if _mm_testz_si128(bad, bad) == 0 {
        return Err(short_error(input, unsafe { first_bad_lane128(bad) }));
    }
    // SAFETY: output.len() >= 12 checked above.
    unsafe {
        _mm_storel_epi64(output.as_mut_ptr().cast(), packed);
        (output.as_mut_ptr().add(8) as *mut i32).write_unaligned(_mm_extract_epi32::<2>(packed));
    }
    Ok(12)
}

/// Decode exactly `N * 32` alphabet bytes to `N * 24` bytes with zero loop
/// overhead and zero output spill.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode_fixed_impl<const URL: bool, const N: usize>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> Result<usize, crate::Error> {
    if output.len() < N * 24 {
        return Err(crate::Error::OutputTooSmall);
    }
    let low_table = if URL {
        &URL_MEMBERSHIP
    } else {
        &STANDARD_MEMBERSHIP
    };
    let roll = if URL {
        &ROLL_URL_SPLIT
    } else {
        &ROLL_STD_MINUB
    };
    // SAFETY: each table is exactly 16 bytes.
    let low_lut =
        unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(low_table.as_ptr().cast())) };
    let roll_lut = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(roll.as_ptr().cast())) };
    let high_lut =
        unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(HIGH_LUT_DM.as_ptr().cast())) };
    let mask15 = _mm256_set1_epi8(15);
    let extra = _mm256_set1_epi8(if URL { 94 } else { 63 });
    let pair_mul = _mm256_set1_epi16(0x0140);
    let quad_mul = _mm256_set1_epi32(0x0001_1000);
    let shuffle = _mm256_setr_epi8(
        2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1, 2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13,
        12, -1, -1, -1, -1,
    );
    let mut err = _mm256_setzero_si256();
    let src = input.as_ptr();
    let dst = output.as_mut_ptr();
    for i in 0..N {
        // SAFETY: caller guarantees `input.len() >= N * 32` and `output.len() >= N * 24`.
        let bytes = unsafe { _mm256_loadu_si256(src.add(i * 32).cast()) };
        let high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask15);
        let bad = _mm256_andnot_si256(
            _mm256_shuffle_epi8(low_lut, bytes),
            _mm256_shuffle_epi8(high_lut, high),
        );
        err = _mm256_or_si256(err, bad);
        let values = if URL {
            let index = _mm256_sub_epi8(high, _mm256_cmpgt_epi8(bytes, extra));
            _mm256_add_epi8(bytes, _mm256_shuffle_epi8(roll_lut, index))
        } else {
            let raw = _mm256_add_epi8(bytes, _mm256_shuffle_epi8(roll_lut, high));
            _mm256_min_epu8(raw, extra)
        };
        let pairs = _mm256_maddubs_epi16(values, pair_mul);
        let groups = _mm256_madd_epi16(pairs, quad_mul);
        let packed = _mm256_shuffle_epi8(groups, shuffle);
        let out = i * 24;
        if i + 1 < N {
            // SAFETY: next block overwrites the 4-byte spill.
            unsafe {
                _mm_storeu_si128(dst.add(out).cast(), _mm256_castsi256_si128(packed));
                _mm_storeu_si128(
                    dst.add(out + 12).cast(),
                    _mm256_extracti128_si256::<1>(packed),
                );
            }
        } else {
            let hi = _mm256_extracti128_si256::<1>(packed);
            // SAFETY: writes strictly 24 bytes at `out..out+24`.
            unsafe {
                _mm_storeu_si128(dst.add(out).cast(), _mm256_castsi256_si128(packed));
                _mm_storel_epi64(dst.add(out + 12).cast(), hi);
                (dst.add(out + 20) as *mut i32).write_unaligned(_mm_extract_epi32::<2>(hi));
            }
        }
    }
    if _mm256_testz_si256(err, err) == 0 {
        let alphabet = if URL {
            Alphabet::UrlSafe
        } else {
            Alphabet::Standard
        };
        return Err(short_first_invalid(&input[..N * 32], alphabet));
    }
    Ok(N * 24)
}

/// Decode exactly 32 alphabet bytes to 24 bytes (straight-line 1-YMM).
///
/// # Safety
/// AVX2 must be available and `input.len() >= 32`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode32(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, crate::Error> {
    match alphabet {
        Alphabet::Standard => unsafe { decode_fixed_impl::<false, 1>(input, output) },
        Alphabet::UrlSafe => unsafe { decode_fixed_impl::<true, 1>(input, output) },
    }
}

/// Decode exactly 64 alphabet bytes to 48 bytes (straight-line 2-YMM).
///
/// # Safety
/// AVX2 must be available and `input.len() >= 64`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode64(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, crate::Error> {
    match alphabet {
        Alphabet::Standard => unsafe { decode_fixed_impl::<false, 2>(input, output) },
        Alphabet::UrlSafe => unsafe { decode_fixed_impl::<true, 2>(input, output) },
    }
}

/// Decode exactly 128 alphabet bytes to 96 bytes (straight-line 4-YMM).
///
/// # Safety
/// AVX2 must be available and `input.len() >= 128`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode128(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, crate::Error> {
    match alphabet {
        Alphabet::Standard => unsafe { decode_fixed_impl::<false, 4>(input, output) },
        Alphabet::UrlSafe => unsafe { decode_fixed_impl::<true, 4>(input, output) },
    }
}

/// Decode exactly 16 alphabet bytes into 12 bytes, validating them.
///
/// # Safety
/// AVX2 must be available and `input.len() >= 16`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode16(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, crate::Error> {
    match alphabet {
        Alphabet::Standard => unsafe { decode16_impl::<false>(input, output) },
        Alphabet::UrlSafe => unsafe { decode16_impl::<true>(input, output) },
    }
}

#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode12_impl<const URL: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> Result<usize, crate::Error> {
    if output.len() < 8 {
        return Err(crate::Error::OutputTooSmall);
    }
    let low_table = if URL {
        &URL_MEMBERSHIP
    } else {
        &STANDARD_MEMBERSHIP
    };
    let roll = if URL {
        &ROLL_URL_SPLIT
    } else {
        &ROLL_STD_MINUB
    };
    let low_lut = _mm_loadu_si128(low_table.as_ptr().cast());
    let roll_lut = _mm_loadu_si128(roll.as_ptr().cast());
    let high_lut = _mm_loadu_si128(HIGH_LUT_DM.as_ptr().cast());

    let low64 = (input.as_ptr() as *const u64).read_unaligned();
    let tail24 = ((input.as_ptr().add(8) as *const u32).read_unaligned() & 0x00ff_ffff)
        | ((b'A' as u32) << 24);
    let high64 = 0x4141_4141_0000_0000u64 | (tail24 as u64);
    let bytes = _mm_set_epi64x(high64 as i64, low64 as i64);

    let high = _mm_and_si128(_mm_srli_epi16::<4>(bytes), _mm_set1_epi8(15));
    let bad = _mm_andnot_si128(
        _mm_shuffle_epi8(low_lut, bytes),
        _mm_shuffle_epi8(high_lut, high),
    );
    if _mm_testz_si128(bad, bad) == 0 {
        let offset = first_bad_lane128(bad);
        return Err(if input[offset] == b'=' {
            crate::Error::InvalidPadding
        } else {
            crate::Error::InvalidByte {
                byte: input[offset],
                offset,
            }
        });
    }
    let values = if URL {
        let index = _mm_sub_epi8(high, _mm_cmpgt_epi8(bytes, _mm_set1_epi8(94)));
        _mm_add_epi8(bytes, _mm_shuffle_epi8(roll_lut, index))
    } else {
        let raw = _mm_add_epi8(bytes, _mm_shuffle_epi8(roll_lut, high));
        _mm_min_epu8(raw, _mm_set1_epi8(63))
    };
    let pairs = _mm_maddubs_epi16(values, _mm_set1_epi32(0x0140_0140));
    let groups = _mm_madd_epi16(pairs, _mm_set1_epi32(0x0001_1000));
    let shuffle = _mm_setr_epi8(2, 1, 0, 6, 5, 4, 10, 9, 8, -1, -1, -1, -1, -1, -1, -1);
    let packed = _mm_shuffle_epi8(groups, shuffle);
    if _mm_extract_epi8::<8>(packed) != 0 {
        return Err(crate::Error::InvalidPadding);
    }
    _mm_storel_epi64(output.as_mut_ptr().cast(), packed);
    Ok(8)
}

/// Decode exactly 12 padded base64 characters to 8 bytes in one call.
///
/// The caller checks that `input[11] == b'=' && input[10] != b'='`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode12(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, crate::Error> {
    match alphabet {
        Alphabet::Standard => unsafe { decode12_impl::<false>(input, output) },
        Alphabet::UrlSafe => unsafe { decode12_impl::<true>(input, output) },
    }
}

#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode24_impl<const URL: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> Result<usize, crate::Error> {
    if output.len() < 16 {
        return Err(crate::Error::OutputTooSmall);
    }
    let low_table = if URL {
        &URL_MEMBERSHIP
    } else {
        &STANDARD_MEMBERSHIP
    };
    let roll = if URL {
        &ROLL_URL_SPLIT
    } else {
        &ROLL_STD_MINUB
    };
    let low_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(low_table.as_ptr().cast()));
    let roll_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(roll.as_ptr().cast()));
    let high_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(HIGH_LUT_DM.as_ptr().cast()));
    let b_lo = _mm_loadu_si128(input.as_ptr().cast());
    let b_hi = _mm_insert_epi16::<7>(_mm_loadu_si128(input.as_ptr().add(8).cast()), 0x4141);
    let bytes = _mm256_set_m128i(b_hi, b_lo);

    let high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), _mm256_set1_epi8(15));
    let bad = _mm256_andnot_si256(
        _mm256_shuffle_epi8(low_lut, bytes),
        _mm256_shuffle_epi8(high_lut, high),
    );
    if _mm256_testz_si256(bad, bad) == 0 {
        let mask = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(bad, _mm256_setzero_si256())) as u32);
        let lo_mask = mask & 0xffff;
        let offset = if lo_mask != 0 {
            lo_mask.trailing_zeros() as usize
        } else {
            8 + (mask >> 16).trailing_zeros() as usize
        };
        return Err(if input[offset] == b'=' {
            crate::Error::InvalidPadding
        } else {
            crate::Error::InvalidByte {
                byte: input[offset],
                offset,
            }
        });
    }
    let values = if URL {
        let index = _mm256_sub_epi8(high, _mm256_cmpgt_epi8(bytes, _mm256_set1_epi8(94)));
        _mm256_add_epi8(bytes, _mm256_shuffle_epi8(roll_lut, index))
    } else {
        let raw = _mm256_add_epi8(bytes, _mm256_shuffle_epi8(roll_lut, high));
        _mm256_min_epu8(raw, _mm256_set1_epi8(63))
    };
    let pairs = _mm256_maddubs_epi16(values, _mm256_set1_epi32(0x0140_0140));
    let groups = _mm256_madd_epi16(pairs, _mm256_set1_epi32(0x0001_1000));
    let shuffle = _mm256_setr_epi8(
        2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1, 10, 9, 8, 14, 13, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1,
    );
    let packed = _mm256_shuffle_epi8(groups, shuffle);
    let packed_hi = _mm256_extracti128_si256::<1>(packed);
    if _mm_extract_epi8::<4>(packed_hi) != 0 {
        return Err(crate::Error::InvalidPadding);
    }
    let dst = output.as_mut_ptr();
    _mm_storeu_si128(dst.cast(), _mm256_castsi256_si128(packed));
    (dst.add(12) as *mut i32).write_unaligned(_mm_cvtsi128_si32(packed_hi));
    Ok(16)
}

/// Decode exactly 24 padded base64 characters to 16 bytes in one call.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode24(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, crate::Error> {
    match alphabet {
        Alphabet::Standard => unsafe { decode24_impl::<false>(input, output) },
        Alphabet::UrlSafe => unsafe { decode24_impl::<true>(input, output) },
    }
}

#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode44_impl<const URL: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> Result<usize, crate::Error> {
    if output.len() < 32 {
        return Err(crate::Error::OutputTooSmall);
    }
    let low_table = if URL {
        &URL_MEMBERSHIP
    } else {
        &STANDARD_MEMBERSHIP
    };
    let roll = if URL {
        &ROLL_URL_SPLIT
    } else {
        &ROLL_STD_MINUB
    };
    let low_lut128 = _mm_loadu_si128(low_table.as_ptr().cast());
    let roll_lut128 = _mm_loadu_si128(roll.as_ptr().cast());
    let high_lut128 = _mm_loadu_si128(HIGH_LUT_DM.as_ptr().cast());
    let low_lut = _mm256_broadcastsi128_si256(low_lut128);
    let roll_lut = _mm256_broadcastsi128_si256(roll_lut128);
    let high_lut = _mm256_broadcastsi128_si256(high_lut128);

    let b0 = _mm256_loadu_si256(input.as_ptr().cast());
    let b1 = _mm_insert_epi8::<15>(_mm_loadu_si128(input.as_ptr().add(28).cast()), b'A' as i32);

    let h0 = _mm256_and_si256(_mm256_srli_epi16(b0, 4), _mm256_set1_epi8(15));
    let h1 = _mm_and_si128(_mm_srli_epi16::<4>(b1), _mm_set1_epi8(15));
    let bad0 = _mm256_andnot_si256(
        _mm256_shuffle_epi8(low_lut, b0),
        _mm256_shuffle_epi8(high_lut, h0),
    );
    let bad1 = _mm_andnot_si128(
        _mm_shuffle_epi8(low_lut128, b1),
        _mm_shuffle_epi8(high_lut128, h1),
    );
    let bad_all = _mm256_or_si256(bad0, _mm256_zextsi128_si256(bad1));
    if _mm256_testz_si256(bad_all, bad_all) == 0 {
        let offset = if _mm256_testz_si256(bad0, bad0) == 0 {
            first_bad_lane256(bad0)
        } else {
            28 + first_bad_lane128(bad1)
        };
        return Err(if input[offset] == b'=' {
            crate::Error::InvalidPadding
        } else {
            crate::Error::InvalidByte {
                byte: input[offset],
                offset,
            }
        });
    }

    let val0 = if URL {
        let idx0 = _mm256_sub_epi8(h0, _mm256_cmpgt_epi8(b0, _mm256_set1_epi8(94)));
        _mm256_add_epi8(b0, _mm256_shuffle_epi8(roll_lut, idx0))
    } else {
        let raw0 = _mm256_add_epi8(b0, _mm256_shuffle_epi8(roll_lut, h0));
        _mm256_min_epu8(raw0, _mm256_set1_epi8(63))
    };
    let g0 = _mm256_madd_epi16(
        _mm256_maddubs_epi16(val0, _mm256_set1_epi32(0x0140_0140)),
        _mm256_set1_epi32(0x0001_1000),
    );
    let shuf0 = _mm256_setr_epi8(
        2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1, 2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13,
        12, -1, -1, -1, -1,
    );
    let p0 = _mm256_shuffle_epi8(g0, shuf0);

    let val1 = if URL {
        let idx1 = _mm_sub_epi8(h1, _mm_cmpgt_epi8(b1, _mm_set1_epi8(94)));
        _mm_add_epi8(b1, _mm_shuffle_epi8(roll_lut128, idx1))
    } else {
        let raw1 = _mm_add_epi8(b1, _mm_shuffle_epi8(roll_lut128, h1));
        _mm_min_epu8(raw1, _mm_set1_epi8(63))
    };
    let g1 = _mm_madd_epi16(
        _mm_maddubs_epi16(val1, _mm_set1_epi32(0x0140_0140)),
        _mm_set1_epi32(0x0001_1000),
    );
    let shuf1 = _mm_setr_epi8(6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1, -1, -1, -1);
    let p1 = _mm_shuffle_epi8(g1, shuf1);
    if _mm_extract_epi8::<8>(p1) != 0 {
        return Err(crate::Error::InvalidPadding);
    }

    let dst = output.as_mut_ptr();
    _mm_storeu_si128(dst.cast(), _mm256_castsi256_si128(p0));
    _mm_storeu_si128(dst.add(12).cast(), _mm256_extracti128_si256::<1>(p0));
    _mm_storel_epi64(dst.add(24).cast(), p1);
    Ok(32)
}

/// Decode exactly 44 padded base64 characters to 32 bytes in one call.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode44(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, crate::Error> {
    match alphabet {
        Alphabet::Standard => unsafe { decode44_impl::<false>(input, output) },
        Alphabet::UrlSafe => unsafe { decode44_impl::<true>(input, output) },
    }
}

#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode88_impl<const URL: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> Result<usize, crate::Error> {
    if output.len() < 64 {
        return Err(crate::Error::OutputTooSmall);
    }
    let low_table = if URL {
        &URL_MEMBERSHIP
    } else {
        &STANDARD_MEMBERSHIP
    };
    let roll = if URL {
        &ROLL_URL_SPLIT
    } else {
        &ROLL_STD_MINUB
    };
    let low_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(low_table.as_ptr().cast()));
    let roll_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(roll.as_ptr().cast()));
    let high_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(HIGH_LUT_DM.as_ptr().cast()));
    let mask15 = _mm256_set1_epi8(15);

    // Pure 3-YMM overlap decode: 0..32, 32..64, and 56..88 (with trailing
    // "==" replaced by "AA"). Zero BMI2 / scalar lookups, zero output spill.
    let b0 = _mm256_loadu_si256(input.as_ptr().cast());
    let b1 = _mm256_loadu_si256(input.as_ptr().add(32).cast());
    let b2_lo = _mm_loadu_si128(input.as_ptr().add(56).cast());
    let b2_hi = _mm_insert_epi16::<7>(_mm_loadu_si128(input.as_ptr().add(72).cast()), 0x4141);
    let b2 = _mm256_set_m128i(b2_hi, b2_lo);

    let h0 = _mm256_and_si256(_mm256_srli_epi16(b0, 4), mask15);
    let h1 = _mm256_and_si256(_mm256_srli_epi16(b1, 4), mask15);
    let h2 = _mm256_and_si256(_mm256_srli_epi16(b2, 4), mask15);

    let bad0 = _mm256_andnot_si256(
        _mm256_shuffle_epi8(low_lut, b0),
        _mm256_shuffle_epi8(high_lut, h0),
    );
    let bad1 = _mm256_andnot_si256(
        _mm256_shuffle_epi8(low_lut, b1),
        _mm256_shuffle_epi8(high_lut, h1),
    );
    let bad2 = _mm256_andnot_si256(
        _mm256_shuffle_epi8(low_lut, b2),
        _mm256_shuffle_epi8(high_lut, h2),
    );
    let bad_all = _mm256_or_si256(_mm256_or_si256(bad0, bad1), bad2);
    if _mm256_testz_si256(bad_all, bad_all) == 0 {
        let offset = if _mm256_testz_si256(bad0, bad0) == 0 {
            first_bad_lane256(bad0)
        } else if _mm256_testz_si256(bad1, bad1) == 0 {
            32 + first_bad_lane256(bad1)
        } else {
            56 + first_bad_lane256(bad2)
        };
        return Err(if input[offset] == b'=' {
            crate::Error::InvalidPadding
        } else {
            crate::Error::InvalidByte {
                byte: input[offset],
                offset,
            }
        });
    }

    let pair_mul = _mm256_set1_epi32(0x0140_0140);
    let quad_mul = _mm256_set1_epi32(0x0001_1000);
    let shuffle = _mm256_setr_epi8(
        2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1, 2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13,
        12, -1, -1, -1, -1,
    );
    let extra = _mm256_set1_epi8(if URL { 94 } else { 63 });

    macro_rules! pack_block {
        ($b:expr, $h:expr) => {{
            let val = if URL {
                let idx = _mm256_sub_epi8($h, _mm256_cmpgt_epi8($b, extra));
                _mm256_add_epi8($b, _mm256_shuffle_epi8(roll_lut, idx))
            } else {
                let raw = _mm256_add_epi8($b, _mm256_shuffle_epi8(roll_lut, $h));
                _mm256_min_epu8(raw, extra)
            };
            _mm256_shuffle_epi8(
                _mm256_madd_epi16(_mm256_maddubs_epi16(val, pair_mul), quad_mul),
                shuffle,
            )
        }};
    }

    let p0 = pack_block!(b0, h0);
    let p1 = pack_block!(b1, h1);
    let p2 = pack_block!(b2, h2);
    let p2_hi = _mm256_extracti128_si256::<1>(p2);
    if _mm_extract_epi8::<10>(p2_hi) != 0 {
        return Err(crate::Error::InvalidPadding);
    }

    let dst = output.as_mut_ptr();
    _mm_storeu_si128(dst.cast(), _mm256_castsi256_si128(p0));
    _mm_storeu_si128(dst.add(12).cast(), _mm256_extracti128_si256::<1>(p0));
    _mm_storeu_si128(dst.add(24).cast(), _mm256_castsi256_si128(p1));
    _mm_storeu_si128(dst.add(36).cast(), _mm256_extracti128_si256::<1>(p1));
    _mm_storeu_si128(dst.add(42).cast(), _mm256_castsi256_si128(p2));
    _mm_storel_epi64(dst.add(54).cast(), p2_hi);
    (dst.add(62) as *mut u16).write_unaligned(_mm_extract_epi16::<4>(p2_hi) as u16);
    Ok(64)
}

/// Decode exactly 88 padded base64 characters to 64 bytes in one call.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode88(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, crate::Error> {
    match alphabet {
        Alphabet::Standard => unsafe { decode88_impl::<false>(input, output) },
        Alphabet::UrlSafe => unsafe { decode88_impl::<true>(input, output) },
    }
}

#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode172_impl<const URL: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> Result<usize, crate::Error> {
    if output.len() < 128 {
        return Err(crate::Error::OutputTooSmall);
    }
    let low_table = if URL {
        &URL_MEMBERSHIP
    } else {
        &STANDARD_MEMBERSHIP
    };
    let roll = if URL {
        &ROLL_URL_SPLIT
    } else {
        &ROLL_STD_MINUB
    };
    let low_lut128 = _mm_loadu_si128(low_table.as_ptr().cast());
    let roll_lut128 = _mm_loadu_si128(roll.as_ptr().cast());
    let high_lut128 = _mm_loadu_si128(HIGH_LUT_DM.as_ptr().cast());
    let low_lut = _mm256_broadcastsi128_si256(low_lut128);
    let roll_lut = _mm256_broadcastsi128_si256(roll_lut128);
    let high_lut = _mm256_broadcastsi128_si256(high_lut128);
    let mask15 = _mm256_set1_epi8(15);
    let extra = _mm256_set1_epi8(if URL { 94 } else { 63 });
    let pair_mul = _mm256_set1_epi32(0x0140_0140);
    let quad_mul = _mm256_set1_epi32(0x0001_1000);
    let shuffle = _mm256_setr_epi8(
        2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1, 2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13,
        12, -1, -1, -1, -1,
    );

    // Straight-line 5-YMM + 1-XMM overlap decode (172 chars -> 128 bytes)
    // sharing one set of constants with zero external call / vzeroupper split.
    let src = input.as_ptr();
    let dst = output.as_mut_ptr();
    let mut err = _mm256_setzero_si256();
    for i in 0..5 {
        let bytes = _mm256_loadu_si256(src.add(i * 32).cast());
        let high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask15);
        let bad = _mm256_andnot_si256(
            _mm256_shuffle_epi8(low_lut, bytes),
            _mm256_shuffle_epi8(high_lut, high),
        );
        err = _mm256_or_si256(err, bad);
        let values = if URL {
            let idx = _mm256_sub_epi8(high, _mm256_cmpgt_epi8(bytes, extra));
            _mm256_add_epi8(bytes, _mm256_shuffle_epi8(roll_lut, idx))
        } else {
            let raw = _mm256_add_epi8(bytes, _mm256_shuffle_epi8(roll_lut, high));
            _mm256_min_epu8(raw, extra)
        };
        let packed = _mm256_shuffle_epi8(
            _mm256_madd_epi16(_mm256_maddubs_epi16(values, pair_mul), quad_mul),
            shuffle,
        );
        let out = i * 24;
        // Max offset written is 96 + 12 + 16 = 124 <= 128; overwritten by tail.
        _mm_storeu_si128(dst.add(out).cast(), _mm256_castsi256_si128(packed));
        _mm_storeu_si128(
            dst.add(out + 12).cast(),
            _mm256_extracti128_si256::<1>(packed),
        );
    }

    let b5 = _mm_insert_epi8::<15>(_mm_loadu_si128(src.add(156).cast()), b'A' as i32);
    let h5 = _mm_and_si128(_mm_srli_epi16::<4>(b5), _mm_set1_epi8(15));
    let bad5 = _mm_andnot_si128(
        _mm_shuffle_epi8(low_lut128, b5),
        _mm_shuffle_epi8(high_lut128, h5),
    );
    err = _mm256_or_si256(err, _mm256_zextsi128_si256(bad5));
    if _mm256_testz_si256(err, err) == 0 {
        let alphabet = if URL {
            Alphabet::UrlSafe
        } else {
            Alphabet::Standard
        };
        let offset = first_invalid(&input[..171], alphabet);
        return Err(if input[offset] == b'=' {
            crate::Error::InvalidPadding
        } else {
            crate::Error::InvalidByte {
                byte: input[offset],
                offset,
            }
        });
    }

    let val5 = if URL {
        let idx5 = _mm_sub_epi8(h5, _mm_cmpgt_epi8(b5, _mm_set1_epi8(94)));
        _mm_add_epi8(b5, _mm_shuffle_epi8(roll_lut128, idx5))
    } else {
        let raw5 = _mm_add_epi8(b5, _mm_shuffle_epi8(roll_lut128, h5));
        _mm_min_epu8(raw5, _mm_set1_epi8(63))
    };
    let g5 = _mm_madd_epi16(
        _mm_maddubs_epi16(val5, _mm_set1_epi32(0x0140_0140)),
        _mm_set1_epi32(0x0001_1000),
    );
    let shuf5 = _mm_setr_epi8(6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1, -1, -1, -1);
    let p5 = _mm_shuffle_epi8(g5, shuf5);
    if _mm_extract_epi8::<8>(p5) != 0 {
        return Err(crate::Error::InvalidPadding);
    }
    _mm_storel_epi64(dst.add(120).cast(), p5);
    Ok(128)
}

/// Decode exactly 172 padded base64 characters to 128 bytes in one call.
///
/// The caller checks that `input[171] == b'=' && input[170] != b'='`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode172(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, crate::Error> {
    match alphabet {
        Alphabet::Standard => unsafe { decode172_impl::<false>(input, output) },
        Alphabet::UrlSafe => unsafe { decode172_impl::<true>(input, output) },
    }
}
