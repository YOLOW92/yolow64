//! AVX-512 Base64 decoding, validation, MIME/PEM, and short-input kernels.

use super::decode_bw_asm::{
    STD_BW_DEC_PARAMS, URL_BW_DEC_PARAMS, yolow64_decode_bw_std4, yolow64_decode_bw_std4_nt,
    yolow64_decode_bw_url4, yolow64_decode_bw_url4_nt, yolow64_validate_bw4,
};
use super::decode_vbmi_asm::{
    STD_VBMI_DEC_PARAMS, URL_VBMI_DEC_PARAMS, yolow64_decode_mime76_vbmi,
    yolow64_decode_pem64_vbmi, yolow64_decode_vbmi_any, yolow64_decode_vbmi4_nt,
    yolow64_validate_vbmi4,
};
use crate::Alphabet;
use crate::tables::STANDARD_DEC_SHIFT;
use crate::tables::URL_DEC_SHIFT;
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

#[repr(C, align(64))]
struct Align64([u8; 64]);

const fn make_lut(url: bool, hi: bool) -> Align64 {
    let mut tbl = [0x80u8; 64];
    if hi {
        let mut i = 0u8;
        while i < 26 {
            tbl[(b'A' - 64 + i) as usize] = i;
            tbl[(b'a' - 64 + i) as usize] = i + 26;
            i += 1;
        }
        if url {
            tbl[(b'_' - 64) as usize] = 63;
        }
    } else {
        let mut d = 0u8;
        while d < 10 {
            tbl[(b'0' + d) as usize] = d + 52;
            d += 1;
        }
        if url {
            tbl[b'-' as usize] = 62;
        } else {
            tbl[b'+' as usize] = 62;
            tbl[b'/' as usize] = 63;
        }
    }
    Align64(tbl)
}

const STD_LUT_LO: Align64 = make_lut(false, false);
const STD_LUT_HI: Align64 = make_lut(false, true);
const URL_LUT_LO: Align64 = make_lut(true, false);
const URL_LUT_HI: Align64 = make_lut(true, true);

const PACK_LO48: Align64 = Align64({
    let mut out = [0u8; 64];
    let mut g = 0;
    while g < 16 {
        let b = (g * 4) as u8;
        out[g * 3] = b + 2;
        out[g * 3 + 1] = b + 1;
        out[g * 3 + 2] = b;
        g += 1;
    }
    out
});

// B1[16..48] at [0..32], B1[0..16] at [48..64] (also puts decode88 pad-check byte B1[16] at [0]).
const PACK_B1: Align64 = Align64({
    let mut out = [0u8; 64];
    let mut k = 0;
    while k < 32 {
        out[k] = PACK_LO48.0[16 + k];
        k += 1;
    }
    let mut k = 0;
    while k < 16 {
        out[48 + k] = PACK_LO48.0[k];
        k += 1;
    }
    out
});

// B2[32..48] at [0..16] (puts decode172 pad-check byte B2[32] at [0]), B2[0..32] at [32..64].
const PACK_B2: Align64 = Align64({
    let mut out = [0u8; 64];
    let mut k = 0;
    while k < 16 {
        out[k] = PACK_LO48.0[32 + k];
        k += 1;
    }
    let mut k = 0;
    while k < 32 {
        out[32 + k] = PACK_LO48.0[k];
        k += 1;
    }
    out
});

const SHIFT_40: Align64 = Align64({
    let mut out = [0u8; 64];
    let mut k = 0;
    while k < 64 {
        out[k] = ((40 + k) & 63) as u8;
        k += 1;
    }
    out
});

const SHIFT_20: Align64 = Align64({
    let mut out = [0u8; 64];
    let mut k = 0;
    while k < 64 {
        out[k] = ((20 + k) & 63) as u8;
        k += 1;
    }
    out
});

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

pub(super) fn first_invalid(input: &[u8], alphabet: Alphabet) -> usize {
    input
        .iter()
        .position(|&byte| match alphabet {
            Alphabet::Standard => !(byte.is_ascii_alphanumeric() || byte == b'+' || byte == b'/'),
            Alphabet::UrlSafe => !(byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_'),
        })
        .unwrap_or(0)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
unsafe fn vbmi_dec_tables(alphabet: Alphabet) -> (__m512i, __m512i, __m512i, __m512i, __m512i) {
    let (lo, hi) = match alphabet {
        Alphabet::Standard => (&STD_LUT_LO, &STD_LUT_HI),
        Alphabet::UrlSafe => (&URL_LUT_LO, &URL_LUT_HI),
    };
    unsafe {
        (
            _mm512_load_si512(lo.0.as_ptr().cast()),
            _mm512_load_si512(hi.0.as_ptr().cast()),
            _mm512_set1_epi16(0x0140),
            _mm512_set1_epi32(0x0001_1000),
            _mm512_load_si512(PACK_LO48.0.as_ptr().cast()),
        )
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
unsafe fn vbmi_decode_vec(
    bytes: __m512i,
    tbl_lo: __m512i,
    tbl_hi: __m512i,
    pair: __m512i,
    quad: __m512i,
    pack: __m512i,
) -> (__m512i, __m512i) {
    let val = _mm512_permutex2var_epi8(tbl_lo, bytes, tbl_hi);
    let bad = _mm512_or_si512(bytes, val);
    let pairs = _mm512_maddubs_epi16(val, pair);
    let groups = _mm512_madd_epi16(pairs, quad);
    let packed = _mm512_permutexvar_epi8(pack, groups);
    (packed, bad)
}

/// Unified AVX-512 VBMI decoder handling unpadded (`pad_mode == 0`),
/// single-`=` (`pad_mode == 1`), and double-`==` (`pad_mode == 2`) inputs
/// (`len >= 64`, `len % 4 == 0`) in a single assembly pass with zero spill.
///
/// For streaming / LLC-exceeding buffers (`>= 4 KiB`), uses Bézout's identity
/// (`gcd(3, 64) = 1`, `3^-1 ≡ 43 (mod 64)`) to peel `0..=63` quartets so *any*
/// output pointer alignment enters the 64-byte `vmovntdq %zmm` streaming loop.
///
/// # Safety
/// AVX-512F, AVX-512BW, AVX-512VL, and AVX-512VBMI must be available.
/// `input.len()` must be a multiple of 4 and `>= 64`, and trailing padding
/// bytes must match `pad_mode`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn decode_vbmi_full(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
    streaming: bool,
    pad_mode: usize,
) -> Result<usize, crate::Error> {
    debug_assert!(input.len() >= 64 && input.len().is_multiple_of(4) && pad_mode <= 2);
    let out_len = input.len() / 4 * 3 - pad_mode;
    if output.len() < out_len {
        return Err(crate::Error::OutputTooSmall);
    }
    let params = match alphabet {
        Alphabet::Standard => &STD_VBMI_DEC_PARAMS,
        Alphabet::UrlSafe => &URL_VBMI_DEC_PARAMS,
    };
    let full_prefix = if pad_mode == 0 {
        input.len()
    } else {
        input.len() - 4
    };
    let use_nt = full_prefix >= 4096 && (streaming || out_len >= crate::cpu::stream_floor());
    if use_nt {
        return unsafe {
            decode_vbmi_nt64_bezout(input, output, out_len, alphabet, params, pad_mode)
        };
    }

    let status = unsafe {
        yolow64_decode_vbmi_any(
            input.as_ptr(),
            output.as_mut_ptr().cast(),
            input.len(),
            params,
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
    Err(short_error(
        input,
        first_invalid(&input[..valid_end], alphabet),
    ))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
unsafe fn decode_vbmi_nt64_bezout(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    out_len: usize,
    alphabet: Alphabet,
    params: &super::decode_vbmi_asm::DecodeVbmiParams,
    pad_mode: usize,
) -> Result<usize, crate::Error> {
    let src = input.as_ptr();
    let dst = output.as_mut_ptr().cast::<u8>();
    // Bézout peel: gcd(3, 64) = 1 with 3 * 43 = 129 ≡ 1 (mod 64).
    // Peeling `q = ((-dst) mod 64) * 43 mod 64` quartets (<= 252 in -> <= 189 out)
    // advances `dst` to a strict 64-byte boundary for EVERY output address.
    let r = (64 - (dst as usize & 63)) & 63;
    let peel_q = (r * 43) & 63;
    let peel_in = peel_q * 4;
    let peel_out = peel_q * 3;
    if peel_q != 0 {
        if peel_in >= 64 {
            let status = unsafe { yolow64_decode_vbmi_any(src, dst, peel_in, params, 0) };
            if status != usize::MAX {
                return Err(short_error(
                    input,
                    first_invalid(&input[..peel_in], alphabet),
                ));
            }
        } else {
            let shifts = match alphabet {
                Alphabet::Standard => &STANDARD_DEC_SHIFT,
                Alphabet::UrlSafe => &URL_DEC_SHIFT,
            };
            for q in 0..peel_q {
                let p = q * 4;
                let o = q * 3;
                // SAFETY: `peel_in < 64 < 4096 <= full_prefix` and `peel_out < 48 < out_len`.
                unsafe {
                    let w = *shifts.t0.get_unchecked(*src.add(p) as usize)
                        | *shifts.t1.get_unchecked(*src.add(p + 1) as usize)
                        | *shifts.t2.get_unchecked(*src.add(p + 2) as usize)
                        | *shifts.t3.get_unchecked(*src.add(p + 3) as usize);
                    if (w as i32) < 0 {
                        return Err(short_error(
                            input,
                            first_invalid(&input[..peel_in], alphabet),
                        ));
                    }
                    *dst.add(o) = w as u8;
                    *dst.add(o + 1) = (w >> 8) as u8;
                    *dst.add(o + 2) = (w >> 16) as u8;
                }
            }
        }
    }

    let full_prefix = if pad_mode == 0 {
        input.len()
    } else {
        input.len() - 4
    };
    let groups = (full_prefix - peel_in) / 256;
    let nt_in = groups * 256;
    debug_assert_eq!((dst as usize + peel_out) & 63, 0);
    let status =
        unsafe { yolow64_decode_vbmi4_nt(src.add(peel_in), dst.add(peel_out), groups, params) };
    if status != usize::MAX {
        let offset = peel_in + first_invalid(&input[peel_in..peel_in + nt_in], alphabet);
        return Err(short_error(input, offset));
    }

    let tail_start = peel_in + nt_in;
    if tail_start == input.len() {
        return Ok(out_len);
    }
    let start = if input.len() - tail_start >= 64 {
        tail_start
    } else {
        input.len() - 64
    };
    // SAFETY: `yolow64_decode_vbmi4_nt` issued `sfence`, so temporal overlap is coherent.
    let status = unsafe {
        yolow64_decode_vbmi_any(
            src.add(start),
            dst.add(start / 4 * 3),
            input.len() - start,
            params,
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
    Err(short_error(input, offset))
}

/// Decode a whitespace-free prefix whose length is a multiple of four and at
/// least 64 using AVX-512 VBMI. Zero trailing output spill.
///
/// # Safety
/// AVX-512F, AVX-512BW, AVX-512VL, and AVX-512VBMI must be available.
/// `input.len()` must be a multiple of 4 and `>= 64`, and `output` must hold
/// `input.len() / 4 * 3` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn decode_vbmi_any_with(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
    streaming: bool,
) -> Result<usize, usize> {
    match unsafe { decode_vbmi_full(input, output, alphabet, streaming, 0) } {
        Ok(n) => Ok(n),
        Err(crate::Error::InvalidByte { offset, .. }) => Err(offset),
        Err(_) => Err(first_invalid(input, alphabet)),
    }
}

/// Validate a complete-64-byte-block prefix using AVX-512 VBMI.
///
/// # Safety
/// AVX-512F, AVX-512BW, AVX-512VL, and AVX-512VBMI must be available.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn validate_vbmi_bulk(input: &[u8], alphabet: Alphabet) -> bool {
    let mut at = 0usize;
    let groups = input.len() / 256;
    if groups > 0 {
        let params = match alphabet {
            Alphabet::Standard => &STD_VBMI_DEC_PARAMS,
            Alphabet::UrlSafe => &URL_VBMI_DEC_PARAMS,
        };
        let status = unsafe { yolow64_validate_vbmi4(input.as_ptr(), groups, params) };
        if status != usize::MAX {
            return false;
        }
        at = groups * 256;
    }
    let (lo, hi) = match alphabet {
        Alphabet::Standard => (&STD_LUT_LO, &STD_LUT_HI),
        Alphabet::UrlSafe => (&URL_LUT_LO, &URL_LUT_HI),
    };
    let tbl_lo = unsafe { _mm512_load_si512(lo.0.as_ptr().cast()) };
    let tbl_hi = unsafe { _mm512_load_si512(hi.0.as_ptr().cast()) };
    let mut err = _mm512_setzero_si512();
    while input.len() - at >= 64 {
        let bytes = unsafe { _mm512_loadu_si512(input.as_ptr().add(at).cast()) };
        let val = _mm512_permutex2var_epi8(tbl_lo, bytes, tbl_hi);
        err = _mm512_ternarylogic_epi32::<0xfe>(err, bytes, val);
        at += 64;
    }
    _mm512_movepi8_mask(err) == 0
}

/// Single-pass zero-copy AVX-512 VBMI MIME-76 and PEM-64 line decoder.
///
/// # Safety
/// AVX-512F, AVX-512BW, AVX-512VL, and AVX-512VBMI must be available.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn decode_mime_lines_vbmi(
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
    let params = match alphabet {
        Alphabet::Standard => &STD_VBMI_DEC_PARAMS,
        Alphabet::UrlSafe => &URL_VBMI_DEC_PARAMS,
    };
    let lines = unsafe {
        if is_76 {
            yolow64_decode_mime76_vbmi(
                input.as_ptr(),
                output.as_mut_ptr().cast(),
                max_lines,
                params,
                crlf,
            )
        } else {
            yolow64_decode_pem64_vbmi(
                input.as_ptr(),
                output.as_mut_ptr().cast(),
                max_lines,
                params,
                crlf,
            )
        }
    };
    if lines == usize::MAX || lines == 0 {
        return None;
    }
    Some((lines * stride, lines * out_per_line))
}

/// Decode `groups * 256` Base64 bytes -> `groups * 192` bytes using AVX-512 BW/VL
/// (no VBMI). Used for Skylake-SP verification and dispatch.
///
/// # Safety
/// AVX-512F, AVX-512BW, and AVX-512VL must be available, `input.len() >= groups * 256`,
/// and `output.len() >= groups * 192`.
#[allow(dead_code)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(crate) unsafe fn decode_bw_bulk4(
    src: *const u8,
    dst: *mut u8,
    groups: usize,
    alphabet: Alphabet,
    streaming: bool,
) -> usize {
    let head_out = groups * 192;
    let use_nt = groups >= 16
        && (dst as usize).is_multiple_of(16)
        && (streaming || head_out >= crate::cpu::stream_floor());
    unsafe {
        match (alphabet, use_nt) {
            (Alphabet::Standard, true) => {
                yolow64_decode_bw_std4_nt(src, dst, groups, &STD_BW_DEC_PARAMS)
            }
            (Alphabet::Standard, false) => {
                yolow64_decode_bw_std4(src, dst, groups, &STD_BW_DEC_PARAMS)
            }
            (Alphabet::UrlSafe, true) => {
                yolow64_decode_bw_url4_nt(src, dst, groups, &URL_BW_DEC_PARAMS)
            }
            (Alphabet::UrlSafe, false) => {
                yolow64_decode_bw_url4(src, dst, groups, &URL_BW_DEC_PARAMS)
            }
        }
    }
}

/// Validate `groups * 256` Base64 bytes using AVX-512 BW/VL (no VBMI).
///
/// # Safety
/// AVX-512F, AVX-512BW, and AVX-512VL must be available.
#[allow(dead_code)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(crate) unsafe fn validate_bw_bulk(input: &[u8], alphabet: Alphabet) -> bool {
    let groups = input.len() / 256;
    if groups == 0 {
        return true;
    }
    let params = match alphabet {
        Alphabet::Standard => &STD_BW_DEC_PARAMS,
        Alphabet::UrlSafe => &URL_BW_DEC_PARAMS,
    };
    unsafe { yolow64_validate_bw4(input.as_ptr(), groups, params) == usize::MAX }
}

/// Decode `input[..]` (length multiple of 4, `>= 256`) using AVX-512 BW/VL
/// for the 256B-aligned head, then AVX2 for any `< 256`-byte remainder.
///
/// # Safety
/// AVX-512F, AVX-512BW, AVX-512VL, and AVX2 must be available.
#[allow(dead_code)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
pub(crate) unsafe fn decode_bw_any_with(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
    streaming: bool,
) -> Result<usize, usize> {
    debug_assert!(input.len() >= 256 && input.len().is_multiple_of(4));
    let groups = input.len() / 256;
    let head_in = groups * 256;
    let head_out = groups * 192;
    let status = unsafe {
        decode_bw_bulk4(
            input.as_ptr(),
            output.as_mut_ptr().cast(),
            groups,
            alphabet,
            streaming,
        )
    };
    if status != usize::MAX {
        return Err(first_invalid(&input[..head_in], alphabet));
    }
    if head_in == input.len() {
        return Ok(head_out);
    }
    let rem_in = input.len() - head_in;
    if rem_in >= 32 {
        unsafe {
            crate::avx2::decode_any_with(
                &input[head_in..],
                &mut output[head_out..],
                alphabet,
                false,
            )
        }
        .map(|_| input.len() / 4 * 3)
        .map_err(|off| head_in + off)
    } else {
        // Overlap last 32 bytes via AVX2 (safe because input.len() >= 256).
        let start = input.len() - 32;
        unsafe {
            crate::avx2::decode_any_with(
                &input[start..],
                &mut output[start / 4 * 3..input.len() / 4 * 3],
                alphabet,
                false,
            )
        }
        .map(|_| input.len() / 4 * 3)
        .map_err(|off| start + off)
    }
}

// =============================================================================
// Straight-line AVX-512 VBMI short decoders (12..=172 chars)
// All loads and stores are exact-width unmasked operations (zero 64B masked
// ZMM overhang across 4 KiB page boundaries -> zero 24c/750c Zen 5 stalls).
// =============================================================================

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn load_11_padded_a(src: *const u8) -> __m512i {
    let all_a = _mm512_set1_epi8(b'A' as i8);
    // SAFETY: caller guarantees `src` is readable for 12 bytes (byte 11 is '=').
    let (lo, hi32) = unsafe {
        (
            _mm_loadl_epi64(src.cast()),
            (src.add(8) as *const u32).read_unaligned().to_le(),
        )
    };
    let hi_a = (hi32 & 0x00ff_ffff) | ((b'A' as u32) << 24);
    let x = _mm_insert_epi32::<2>(lo, hi_a as i32);
    let x = _mm_insert_epi32::<3>(x, 0x4141_4141u32 as i32);
    _mm512_inserti32x4::<0>(all_a, x)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn load_22_padded_aa(src: *const u8) -> __m512i {
    let all_a = _mm512_set1_epi8(b'A' as i8);
    // SAFETY: caller guarantees `src` is readable for 24 bytes (bytes 22..24 are "==").
    let (lo, hi64) = unsafe {
        (
            _mm_loadu_si128(src.cast()),
            (src.add(16) as *const u64).read_unaligned().to_le(),
        )
    };
    let hi_a = (hi64 & 0x0000_ffff_ffff_ffff) | 0x4141_0000_0000_0000u64;
    let hi_x = _mm_set_epi64x(0x4141_4141_4141_4141u64 as i64, hi_a as i64);
    let y = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi_x);
    _mm512_inserti64x4::<0>(all_a, y)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn load_43_padded_a(src: *const u8) -> __m512i {
    let all_a = _mm512_set1_epi8(b'A' as i8);
    // SAFETY: caller guarantees `src` is readable for 44 bytes (byte 43 is '=').
    let (y, lo, hi32) = unsafe {
        (
            _mm256_loadu_si256(src.cast()),
            _mm_loadl_epi64(src.add(32).cast()),
            (src.add(40) as *const u32).read_unaligned().to_le(),
        )
    };
    let hi_a = (hi32 & 0x00ff_ffff) | ((b'A' as u32) << 24);
    let x2 = _mm_insert_epi32::<2>(lo, hi_a as i32);
    let x2 = _mm_insert_epi32::<3>(x2, 0x4141_4141u32 as i32);
    let z = _mm512_inserti64x4::<0>(all_a, y);
    _mm512_inserti32x4::<2>(z, x2)
}

/// Decode 12 padded chars (`input[11] == '=' && input[10] != '='`) -> 8 bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn decode12(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, crate::Error> {
    if output.len() < 8 {
        return Err(crate::Error::OutputTooSmall);
    }
    let (tbl_lo, tbl_hi, pair, quad, pack) = unsafe { vbmi_dec_tables(alphabet) };
    let bytes = unsafe { load_11_padded_a(input.as_ptr()) };
    let (packed, bad) = unsafe { vbmi_decode_vec(bytes, tbl_lo, tbl_hi, pair, quad, pack) };
    let bad_mask = _mm512_movepi8_mask(bad);
    if bad_mask != 0 {
        return Err(short_error(input, bad_mask.trailing_zeros() as usize));
    }
    let lo128 = _mm512_castsi512_si128(packed);
    if _mm_extract_epi8::<8>(lo128) != 0 {
        return Err(crate::Error::InvalidPadding);
    }
    unsafe { _mm_storel_epi64(output.as_mut_ptr().cast(), lo128) };
    Ok(8)
}

/// Decode 16 chars -> 12 bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn decode16(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, crate::Error> {
    if output.len() < 12 {
        return Err(crate::Error::OutputTooSmall);
    }
    let (tbl_lo, tbl_hi, pair, quad, pack) = unsafe { vbmi_dec_tables(alphabet) };
    let x = unsafe { _mm_loadu_si128(input.as_ptr().cast()) };
    let bytes = _mm512_inserti32x4::<0>(_mm512_set1_epi8(b'A' as i8), x);
    let (packed, bad) = unsafe { vbmi_decode_vec(bytes, tbl_lo, tbl_hi, pair, quad, pack) };
    let bad_mask = _mm512_movepi8_mask(bad);
    if bad_mask != 0 {
        return Err(short_error(input, bad_mask.trailing_zeros() as usize));
    }
    let lo = _mm512_castsi512_si128(packed);
    let dst = output.as_mut_ptr().cast::<u8>();
    unsafe {
        _mm_storel_epi64(dst.cast(), lo);
        (dst.add(8) as *mut i32).write_unaligned(_mm_extract_epi32::<2>(lo));
    }
    Ok(12)
}

/// Decode 24 padded chars (`input[22..24] == "=="`) -> 16 bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn decode24(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, crate::Error> {
    if output.len() < 16 {
        return Err(crate::Error::OutputTooSmall);
    }
    let (tbl_lo, tbl_hi, pair, quad, pack) = unsafe { vbmi_dec_tables(alphabet) };
    let bytes = unsafe { load_22_padded_aa(input.as_ptr()) };
    let (packed, bad) = unsafe { vbmi_decode_vec(bytes, tbl_lo, tbl_hi, pair, quad, pack) };
    let bad_mask = _mm512_movepi8_mask(bad);
    if bad_mask != 0 {
        return Err(short_error(input, bad_mask.trailing_zeros() as usize));
    }
    let lane1 = _mm512_extracti32x4_epi32::<1>(packed);
    if (_mm_cvtsi128_si32(lane1) & 0xff) != 0 {
        return Err(crate::Error::InvalidPadding);
    }
    unsafe { _mm_storeu_si128(output.as_mut_ptr().cast(), _mm512_castsi512_si128(packed)) };
    Ok(16)
}

/// Decode 32 chars -> 24 bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn decode32(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, crate::Error> {
    if output.len() < 24 {
        return Err(crate::Error::OutputTooSmall);
    }
    let (tbl_lo, tbl_hi, pair, quad, pack) = unsafe { vbmi_dec_tables(alphabet) };
    let y = unsafe { _mm256_loadu_si256(input.as_ptr().cast()) };
    let bytes = _mm512_inserti64x4::<0>(_mm512_set1_epi8(b'A' as i8), y);
    let (packed, bad) = unsafe { vbmi_decode_vec(bytes, tbl_lo, tbl_hi, pair, quad, pack) };
    let bad_mask = _mm512_movepi8_mask(bad);
    if bad_mask != 0 {
        return Err(short_error(input, bad_mask.trailing_zeros() as usize));
    }
    let dst = output.as_mut_ptr().cast::<u8>();
    unsafe {
        _mm_storeu_si128(dst.cast(), _mm512_castsi512_si128(packed));
        _mm_storel_epi64(dst.add(16).cast(), _mm512_extracti32x4_epi32::<1>(packed));
    }
    Ok(24)
}

/// Decode 44 padded chars (`input[43] == '=' && input[42] != '='`) -> 32 bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn decode44(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, crate::Error> {
    if output.len() < 32 {
        return Err(crate::Error::OutputTooSmall);
    }
    let (tbl_lo, tbl_hi, pair, quad, pack) = unsafe { vbmi_dec_tables(alphabet) };
    let bytes = unsafe { load_43_padded_a(input.as_ptr()) };
    let (packed, bad) = unsafe { vbmi_decode_vec(bytes, tbl_lo, tbl_hi, pair, quad, pack) };
    let bad_mask = _mm512_movepi8_mask(bad);
    if bad_mask != 0 {
        return Err(short_error(input, bad_mask.trailing_zeros() as usize));
    }
    let lane2 = _mm512_extracti32x4_epi32::<2>(packed);
    if (_mm_cvtsi128_si32(lane2) & 0xff) != 0 {
        return Err(crate::Error::InvalidPadding);
    }
    unsafe { _mm256_storeu_si256(output.as_mut_ptr().cast(), _mm512_castsi512_si256(packed)) };
    Ok(32)
}

/// Decode 64 chars -> 48 bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn decode64(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, crate::Error> {
    if output.len() < 48 {
        return Err(crate::Error::OutputTooSmall);
    }
    let (tbl_lo, tbl_hi, pair, quad, pack) = unsafe { vbmi_dec_tables(alphabet) };
    let bytes = unsafe { _mm512_loadu_si512(input.as_ptr().cast()) };
    let (packed, bad) = unsafe { vbmi_decode_vec(bytes, tbl_lo, tbl_hi, pair, quad, pack) };
    let bad_mask = _mm512_movepi8_mask(bad);
    if bad_mask != 0 {
        return Err(short_error(input, bad_mask.trailing_zeros() as usize));
    }
    let dst = output.as_mut_ptr().cast::<u8>();
    unsafe {
        _mm256_storeu_si256(dst.cast(), _mm512_castsi512_si256(packed));
        _mm_storeu_si128(dst.add(32).cast(), _mm512_extracti32x4_epi32::<2>(packed));
    }
    Ok(48)
}

/// Decode 88 padded chars (`input[86..88] == "=="`) -> 64 bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn decode88(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, crate::Error> {
    if output.len() < 64 {
        return Err(crate::Error::OutputTooSmall);
    }
    let (tbl_lo, tbl_hi, pair, quad, pack0) = unsafe { vbmi_dec_tables(alphabet) };
    let pack1 = unsafe { _mm512_load_si512(PACK_B1.0.as_ptr().cast()) };
    let shift40 = unsafe { _mm512_load_si512(SHIFT_40.0.as_ptr().cast()) };
    let src = input.as_ptr();
    let b0 = unsafe { _mm512_loadu_si512(src.cast()) };
    // Unmasked 64B load flush against end (`[24..88)`), shifted in-register into `all_a`.
    let raw1 = unsafe { _mm512_loadu_si512(src.add(24).cast()) };
    let b1 =
        _mm512_mask_permutexvar_epi8(_mm512_set1_epi8(b'A' as i8), 0x003f_ffffu64, shift40, raw1);
    let (p0, bad0) = unsafe { vbmi_decode_vec(b0, tbl_lo, tbl_hi, pair, quad, pack0) };
    let (p1, bad1) = unsafe { vbmi_decode_vec(b1, tbl_lo, tbl_hi, pair, quad, pack1) };
    let err = _mm512_or_si512(bad0, bad1);
    if _mm512_movepi8_mask(err) != 0 {
        let m0 = _mm512_movepi8_mask(bad0);
        let offset = if m0 != 0 {
            m0.trailing_zeros() as usize
        } else {
            64 + _mm512_movepi8_mask(bad1).trailing_zeros() as usize
        };
        return Err(short_error(input, offset));
    }
    // PACK_B1 places B1[16] (trailing padding check byte) at byte 0 and B1[0..16] at [48..64].
    if (_mm_cvtsi128_si32(_mm512_castsi512_si128(p1)) & 0xff) != 0 {
        return Err(crate::Error::InvalidPadding);
    }
    let merged = _mm512_mask_mov_epi32(p0, 0xf000, p1);
    unsafe { _mm512_storeu_si512(output.as_mut_ptr().cast(), merged) };
    Ok(64)
}

/// Decode 128 chars -> 96 bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn decode128(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, crate::Error> {
    if output.len() < 96 {
        return Err(crate::Error::OutputTooSmall);
    }
    let (tbl_lo, tbl_hi, pair, quad, pack0) = unsafe { vbmi_dec_tables(alphabet) };
    let pack1 = unsafe { _mm512_load_si512(PACK_B1.0.as_ptr().cast()) };
    let src = input.as_ptr();
    let dst = output.as_mut_ptr();
    let b0 = unsafe { _mm512_loadu_si512(src.cast()) };
    let b1 = unsafe { _mm512_loadu_si512(src.add(64).cast()) };
    let (p0, bad0) = unsafe { vbmi_decode_vec(b0, tbl_lo, tbl_hi, pair, quad, pack0) };
    let (p1, bad1) = unsafe { vbmi_decode_vec(b1, tbl_lo, tbl_hi, pair, quad, pack1) };
    let err = _mm512_or_si512(bad0, bad1);
    if _mm512_movepi8_mask(err) != 0 {
        let m0 = _mm512_movepi8_mask(bad0);
        let offset = if m0 != 0 {
            m0.trailing_zeros() as usize
        } else {
            64 + _mm512_movepi8_mask(bad1).trailing_zeros() as usize
        };
        return Err(short_error(input, offset));
    }
    // Contiguous 64B + 32B stores (zero overlap, zero masked store).
    let out0 = _mm512_mask_mov_epi32(p0, 0xf000, p1);
    unsafe {
        _mm512_storeu_si512(dst.cast(), out0);
        _mm256_storeu_si256(dst.add(64).cast(), _mm512_castsi512_si256(p1));
    }
    Ok(96)
}

/// Decode 172 padded chars (`input[171] == '=' && input[170] != '='`) -> 128 bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn decode172(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, crate::Error> {
    if output.len() < 128 {
        return Err(crate::Error::OutputTooSmall);
    }
    let (tbl_lo, tbl_hi, pair, quad, pack0) = unsafe { vbmi_dec_tables(alphabet) };
    let pack1 = unsafe { _mm512_load_si512(PACK_B1.0.as_ptr().cast()) };
    let pack2 = unsafe { _mm512_load_si512(PACK_B2.0.as_ptr().cast()) };
    let shift20 = unsafe { _mm512_load_si512(SHIFT_20.0.as_ptr().cast()) };
    let src = input.as_ptr();
    let dst = output.as_mut_ptr();
    let b0 = unsafe { _mm512_loadu_si512(src.cast()) };
    let b1 = unsafe { _mm512_loadu_si512(src.add(64).cast()) };
    // Unmasked 64B load flush against end (`[108..172)`), shifted in-register into `all_a`.
    let raw2 = unsafe { _mm512_loadu_si512(src.add(108).cast()) };
    let b2 = _mm512_mask_permutexvar_epi8(
        _mm512_set1_epi8(b'A' as i8),
        (1u64 << 43) - 1,
        shift20,
        raw2,
    );
    let (p0, bad0) = unsafe { vbmi_decode_vec(b0, tbl_lo, tbl_hi, pair, quad, pack0) };
    let (p1, bad1) = unsafe { vbmi_decode_vec(b1, tbl_lo, tbl_hi, pair, quad, pack1) };
    let (p2, bad2) = unsafe { vbmi_decode_vec(b2, tbl_lo, tbl_hi, pair, quad, pack2) };
    let err = _mm512_ternarylogic_epi32::<0xfe>(bad0, bad1, bad2);
    if _mm512_movepi8_mask(err) != 0 {
        let offset = first_invalid(&input[..171], alphabet);
        return Err(short_error(input, offset));
    }
    // PACK_B2 places B2[32] (trailing padding check byte) at byte 0 and B2[0..32] at [32..64].
    if (_mm_cvtsi128_si32(_mm512_castsi512_si128(p2)) & 0xff) != 0 {
        return Err(crate::Error::InvalidPadding);
    }
    // Contiguous 64B + 64B stores (zero overlap, zero masked store).
    let out0 = _mm512_mask_mov_epi32(p0, 0xf000, p1);
    let out1 = _mm512_mask_mov_epi32(p1, 0xff00, p2);
    unsafe {
        _mm512_storeu_si512(dst.cast(), out0);
        _mm512_storeu_si512(dst.add(64).cast(), out1);
    }
    Ok(128)
}
