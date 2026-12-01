use super::decode_asm::{
    STD_PARAMS, URL_PARAMS, yolow64_decode_mime76_std, yolow64_decode_mime76_url,
    yolow64_decode_pem64_std, yolow64_decode_pem64_url, yolow64_decode_std_any,
    yolow64_decode_std4_nt, yolow64_decode_url_any, yolow64_decode_url4_nt, yolow64_validate4,
};
use crate::Alphabet;
use crate::tables::{STANDARD_DECODE_TABLE, URL_DECODE_TABLE};
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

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
pub(super) const STANDARD_MEMBERSHIP: [u8; 16] = membership(false);
pub(super) const URL_MEMBERSHIP: [u8; 16] = membership(true);

pub(super) const HIGH_LUT_DM: [i8; 16] =
    [1, 2, 4, 8, 16, 32, 64, -128, -1, -1, -1, -1, -1, -1, -1, -1];
pub(super) const ROLL_STD_MINUB: [i8; 16] =
    [0, 0, 19, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, 0, 0, 0];
pub(super) const ROLL_URL_SPLIT: [i8; 16] =
    [0, 0, 17, 4, -65, -65, -32, -71, -71, 0, 0, 0, 0, 0, 0, 0];

#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn first_bad_lane128(bad: __m128i) -> usize {
    let eq = _mm_cmpeq_epi8(bad, _mm_setzero_si128());
    let mask = (!(_mm_movemask_epi8(eq) as u32)) & 0xffff;
    mask.trailing_zeros() as usize
}

#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn first_bad_lane256(bad: __m256i) -> usize {
    let eq = _mm256_cmpeq_epi8(bad, _mm256_setzero_si256());
    let mask = !(_mm256_movemask_epi8(eq) as u32);
    mask.trailing_zeros() as usize
}

/// First non-alphabet byte, used only when a speculative vector loop detects
/// an error. '=' is not in the bulk alphabet.
pub(super) fn first_invalid(input: &[u8], alphabet: Alphabet) -> usize {
    input
        .iter()
        .position(|&byte| match alphabet {
            Alphabet::Standard => !(byte.is_ascii_alphanumeric() || byte == b'+' || byte == b'/'),
            Alphabet::UrlSafe => !(byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_'),
        })
        .unwrap_or(0)
}

#[cold]
#[inline(never)]
fn make_decode_error(input: &[u8], offset: usize) -> crate::Error {
    let byte = input[offset];
    if byte == b'=' {
        crate::Error::InvalidPadding
    } else {
        crate::Error::InvalidByte { byte, offset }
    }
}

/// Single-pass zero-copy AVX2 line decoder for MIME-76 (76 chars + CRLF/LF)
/// and PEM-64 (64 chars + CRLF/LF).
///
/// # Safety
/// AVX2 must be available.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode_mime_lines(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Option<(usize, usize)> {
    let (is_76, crlf, stride, out_per_line) =
        if input.len() >= 78 && input[76] == b'\r' && input[77] == b'\n' {
            (true, 1usize, 78usize, 57usize)
        } else if input.len() >= 77 && input[76] == b'\n' {
            (true, 0usize, 77usize, 57usize)
        } else if input.len() >= 66 && input[64] == b'\r' && input[65] == b'\n' {
            (false, 1usize, 66usize, 48usize)
        } else if input.len() >= 65 && input[64] == b'\n' {
            (false, 0usize, 65usize, 48usize)
        } else {
            return None;
        };
    let max_lines = (input.len() / stride).min(output.len() / out_per_line);
    if max_lines == 0 {
        return None;
    }
    let lines = unsafe {
        match (is_76, alphabet) {
            (true, Alphabet::Standard) => yolow64_decode_mime76_std(
                input.as_ptr(),
                output.as_mut_ptr().cast(),
                max_lines,
                &STD_PARAMS,
                crlf,
            ),
            (true, Alphabet::UrlSafe) => yolow64_decode_mime76_url(
                input.as_ptr(),
                output.as_mut_ptr().cast(),
                max_lines,
                &URL_PARAMS,
                crlf,
            ),
            (false, Alphabet::Standard) => yolow64_decode_pem64_std(
                input.as_ptr(),
                output.as_mut_ptr().cast(),
                max_lines,
                &STD_PARAMS,
                crlf,
            ),
            (false, Alphabet::UrlSafe) => yolow64_decode_pem64_url(
                input.as_ptr(),
                output.as_mut_ptr().cast(),
                max_lines,
                &URL_PARAMS,
                crlf,
            ),
        }
    };
    if lines == usize::MAX || lines == 0 {
        return None;
    }
    Some((lines * stride, lines * out_per_line))
}

/// Validate a complete-32-byte-block prefix using De Morgan `vpandn` AVX2.
///
/// # Safety
/// AVX2 must be available.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn validate_bulk(input: &[u8], alphabet: Alphabet) -> bool {
    let mut at = 0usize;
    let groups = input.len() / 128;
    if groups > 0 {
        let params = match alphabet {
            Alphabet::Standard => &STD_PARAMS,
            Alphabet::UrlSafe => &URL_PARAMS,
        };
        // SAFETY: AVX2 is available and `groups * 128 <= input.len()`.
        let status = unsafe { yolow64_validate4(input.as_ptr(), groups, params) };
        if status != usize::MAX {
            return false;
        }
        at = groups * 128;
    }
    let low_table = match alphabet {
        Alphabet::Standard => &STANDARD_MEMBERSHIP,
        Alphabet::UrlSafe => &URL_MEMBERSHIP,
    };
    // SAFETY: `low_table` is 16 bytes.
    let low_lut =
        unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(low_table.as_ptr().cast())) };
    let high_lut = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, -1, -1, -1, -1, -1, -1, -1, -1, 1, 2, 4, 8, 16, 32, 64, -128,
        -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let mask0f = _mm256_set1_epi8(0x0f);
    let mut err = _mm256_setzero_si256();
    while input.len() - at >= 32 {
        // SAFETY: at least 32 bytes remain.
        let bytes = unsafe { _mm256_loadu_si256(input.as_ptr().add(at).cast()) };
        let hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask0f);
        let v_lo = _mm256_shuffle_epi8(low_lut, bytes);
        let v_hi = _mm256_shuffle_epi8(high_lut, hi);
        let bad = _mm256_andnot_si256(v_lo, v_hi);
        err = _mm256_or_si256(err, bad);
        at += 32;
    }
    _mm256_testz_si256(err, err) != 0
}

#[inline]
unsafe fn decode_any_asm(
    src: *const u8,
    dst: *mut u8,
    len: usize,
    alphabet: Alphabet,
    pad_mode: usize,
) -> usize {
    unsafe {
        match alphabet {
            Alphabet::Standard => yolow64_decode_std_any(src, dst, len, &STD_PARAMS, pad_mode),
            Alphabet::UrlSafe => yolow64_decode_url_any(src, dst, len, &URL_PARAMS, pad_mode),
        }
    }
}

/// Unified AVX2 decoder handling unpadded (`pad_mode == 0`, `len >= 32`),
/// single-`=` (`pad_mode == 1`, `len >= 48`), and double-`==` (`pad_mode == 2`,
/// `len >= 48`) inputs in a single assembly pass with zero trailing output spill.
///
/// For streaming / LLC-exceeding buffers (`>= 4 KiB`), uses Bézout's identity
/// (`gcd(3, 32) = 1`, `3^-1 ≡ 11 (mod 32)`) to peel `0..=31` quartets so *any*
/// output pointer alignment enters the 32-byte `vmovntdq %ymm` streaming loop.
///
/// # Safety
/// AVX2 must be available, `input.len()` must be a multiple of 4 (`>= 32` for
/// `pad_mode == 0`, `>= 48` for `pad_mode in 1..=2`), and trailing padding
/// characters must match `pad_mode`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode_any_full(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
    streaming: bool,
    pad_mode: usize,
) -> Result<usize, crate::Error> {
    debug_assert!(input.len().is_multiple_of(4));
    debug_assert!(if pad_mode == 0 {
        input.len() >= 32
    } else {
        input.len() >= 48 && pad_mode <= 2
    });
    let out_len = input.len() / 4 * 3 - pad_mode;
    if output.len() < out_len {
        return Err(crate::Error::OutputTooSmall);
    }

    let full_prefix = if pad_mode == 0 {
        input.len()
    } else {
        input.len() - 4
    };
    let use_nt = full_prefix >= 4096 && (streaming || out_len >= crate::cpu::stream_floor());
    if use_nt {
        return unsafe { decode_nt32_bezout(input, output, out_len, alphabet, pad_mode) };
    }

    let status = unsafe {
        decode_any_asm(
            input.as_ptr(),
            output.as_mut_ptr().cast(),
            input.len(),
            alphabet,
            pad_mode,
        )
    };
    if status == usize::MAX {
        return Ok(out_len);
    }
    if status == usize::MAX - 2 {
        return Err(crate::Error::InvalidPadding);
    }
    let valid_end = input.len() - pad_mode;
    let offset = first_invalid(&input[..valid_end], alphabet);
    Err(make_decode_error(input, offset))
}

#[target_feature(enable = "avx2")]
unsafe fn decode_nt32_bezout(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    out_len: usize,
    alphabet: Alphabet,
    pad_mode: usize,
) -> Result<usize, crate::Error> {
    let src = input.as_ptr();
    let dst = output.as_mut_ptr().cast::<u8>();
    // Bézout peel: gcd(3, 32) = 1 with 3 * 11 = 33 ≡ 1 (mod 32).
    // Peeling `q = ((-dst) mod 32) * 11 mod 32` quartets advances `dst` to a
    // strict 32-byte boundary for EVERY possible output pointer alignment.
    let r = (32 - (dst as usize & 31)) & 31;
    let peel_q = (r * 11) & 31;
    let peel_in = peel_q * 4;
    let peel_out = peel_q * 3;
    if peel_q != 0 {
        let table = match alphabet {
            Alphabet::Standard => &STANDARD_DECODE_TABLE,
            Alphabet::UrlSafe => &URL_DECODE_TABLE,
        };
        for q in 0..peel_q {
            let p = q * 4;
            let o = q * 3;
            // SAFETY: `peel_in <= 124 < 4096 <= full_prefix` and `peel_out <= 93 < out_len`.
            unsafe {
                let a = *table.get_unchecked(*src.add(p) as usize);
                let b = *table.get_unchecked(*src.add(p + 1) as usize);
                let c = *table.get_unchecked(*src.add(p + 2) as usize);
                let d = *table.get_unchecked(*src.add(p + 3) as usize);
                if (a | b | c | d) == 0xff {
                    let offset = first_invalid(&input[..peel_in], alphabet);
                    return Err(make_decode_error(input, offset));
                }
                let bits = (u32::from(a) << 18)
                    | (u32::from(b) << 12)
                    | (u32::from(c) << 6)
                    | u32::from(d);
                *dst.add(o) = (bits >> 16) as u8;
                *dst.add(o + 1) = (bits >> 8) as u8;
                *dst.add(o + 2) = bits as u8;
            }
        }
    }

    let full_prefix = if pad_mode == 0 {
        input.len()
    } else {
        input.len() - 4
    };
    let groups = (full_prefix - peel_in) / 128;
    let nt_in = groups * 128;
    debug_assert_eq!((dst as usize + peel_out) & 31, 0);
    // SAFETY: AVX2 available, `dst + peel_out` is 32-byte aligned, `groups * 128` fits.
    let status = unsafe {
        match alphabet {
            Alphabet::Standard => {
                yolow64_decode_std4_nt(src.add(peel_in), dst.add(peel_out), groups, &STD_PARAMS)
            }
            Alphabet::UrlSafe => {
                yolow64_decode_url4_nt(src.add(peel_in), dst.add(peel_out), groups, &URL_PARAMS)
            }
        }
    };
    if status != usize::MAX {
        let offset = peel_in + first_invalid(&input[peel_in..peel_in + nt_in], alphabet);
        return Err(make_decode_error(input, offset));
    }

    let tail_start = peel_in + nt_in;
    if tail_start == input.len() {
        return Ok(out_len);
    }
    let min_tail = if pad_mode == 0 { 32 } else { 48 };
    let start = if input.len() - tail_start >= min_tail {
        tail_start
    } else {
        input.len() - min_tail
    };
    // SAFETY: `yolow64_decode_*4_nt` issued `sfence`, so temporal overlap is coherent.
    let status = unsafe {
        decode_any_asm(
            src.add(start),
            dst.add(start / 4 * 3),
            input.len() - start,
            alphabet,
            pad_mode,
        )
    };
    if status == usize::MAX {
        return Ok(out_len);
    }
    if status == usize::MAX - 2 {
        return Err(crate::Error::InvalidPadding);
    }
    let valid_end = input.len() - pad_mode;
    let offset = start + first_invalid(&input[start..valid_end], alphabet);
    Err(make_decode_error(input, offset))
}

/// Decode a whitespace-free prefix whose length is a multiple of four and at
/// least 32. Zero trailing output spill.
///
/// # Safety
/// AVX2 must be available. `input.len()` must be a multiple of four and at
/// least 32, and `output` must hold `input.len() / 4 * 3` bytes.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode_any_with(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
    streaming: bool,
) -> Result<usize, usize> {
    match unsafe { decode_any_full(input, output, alphabet, streaming, 0) } {
        Ok(n) => Ok(n),
        Err(crate::Error::InvalidByte { offset, .. }) => Err(offset),
        Err(_) => Err(first_invalid(input, alphabet)),
    }
}

/// Decode complete blocks of 32 alphabet bytes to 24 bytes, validating in place.
///
/// # Safety
/// The processor must support AVX2; output must have room for
/// `input.len() / 32 * 24` bytes.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode_with(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
    streaming: bool,
) -> Result<usize, usize> {
    let prefix = input.len() & !31;
    if prefix == 0 {
        return Ok(0);
    }
    unsafe { decode_any_with(&input[..prefix], output, alphabet, streaming) }?;
    Ok(prefix)
}
