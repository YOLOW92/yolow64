//! AVX-512 Base64 encoding wrappers and straight-line VBMI short encoders.

use super::encode_asm::{
    STD_BW_ENC_PARAMS, STD_VBMI_ENC_PARAMS, URL_BW_ENC_PARAMS, URL_VBMI_ENC_PARAMS,
    yolow64_encode_bw, yolow64_encode_bw_nt, yolow64_encode_vbmi, yolow64_encode_vbmi_nt,
};
use crate::Alphabet;
use crate::tables::{STANDARD_ALPHABET, URL_ALPHABET};
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

/// Fast hand-scheduled AVX-512 VBMI assembly encoder (`input.len() >= 1`, cached stores).
/// Encodes all input bytes including trailing 1..2 bytes and optional `=` padding.
/// Returns the exact number of output bytes written.
///
/// # Safety
/// AVX-512F, AVX-512BW, AVX-512VL, and AVX-512VBMI must be available,
/// `input.len() >= 1`, and `output` must hold `encoded_len(input.len())` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn encode_vbmi_asm(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
    padding: bool,
) -> usize {
    debug_assert!(!input.is_empty());
    let params = match alphabet {
        Alphabet::Standard => &STD_VBMI_ENC_PARAMS,
        Alphabet::UrlSafe => &URL_VBMI_ENC_PARAMS,
    };
    unsafe {
        yolow64_encode_vbmi(
            input.as_ptr(),
            output.as_mut_ptr().cast(),
            input.len(),
            params,
            usize::from(padding),
        )
    }
}

/// Fast hand-scheduled AVX-512 VBMI non-temporal streaming encoder (`input.len() >= 48`,
/// 4-byte aligned `output`). Encodes all input bytes including trailing 1..2 bytes
/// and optional `=` padding. Returns exact output bytes written.
///
/// # Safety
/// AVX-512F, AVX-512BW, AVX-512VL, and AVX-512VBMI must be available,
/// `input.len() >= 48`, `output` must be 4-byte aligned and hold
/// `encoded_len(input.len())` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn encode_vbmi_asm_nt(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
    padding: bool,
) -> usize {
    debug_assert!(input.len() >= 48);
    debug_assert_eq!(output.as_mut_ptr() as usize % 4, 0);
    let params = match alphabet {
        Alphabet::Standard => &STD_VBMI_ENC_PARAMS,
        Alphabet::UrlSafe => &URL_VBMI_ENC_PARAMS,
    };
    unsafe {
        yolow64_encode_vbmi_nt(
            input.as_ptr(),
            output.as_mut_ptr().cast(),
            input.len(),
            params,
            usize::from(padding),
        )
    }
}

/// Hand-scheduled AVX-512 BW/VL (no-VBMI) cached encoder (`input.len() >= 48`).
///
/// # Safety
/// AVX-512F, AVX-512BW, and AVX-512VL must be available, `input.len() >= 48`,
/// and `output` must hold `input.len() / 3 * 4` bytes.
#[allow(dead_code)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(crate) unsafe fn encode_bw_asm(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert!(input.len() >= 48);
    let params = match alphabet {
        Alphabet::Standard => &STD_BW_ENC_PARAMS,
        Alphabet::UrlSafe => &URL_BW_ENC_PARAMS,
    };
    unsafe {
        yolow64_encode_bw(
            input.as_ptr(),
            output.as_mut_ptr().cast(),
            input.len(),
            params,
        )
    }
}

/// Hand-scheduled AVX-512 BW/VL (no-VBMI) non-temporal streaming encoder
/// (`input.len() >= 48`, 4-byte aligned `output`).
///
/// # Safety
/// AVX-512F, AVX-512BW, and AVX-512VL must be available, `input.len() >= 48`,
/// `output` must be 4-byte aligned and hold `input.len() / 3 * 4` bytes.
#[allow(dead_code)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(crate) unsafe fn encode_bw_asm_nt(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert!(input.len() >= 48);
    debug_assert_eq!(output.as_mut_ptr() as usize % 4, 0);
    let params = match alphabet {
        Alphabet::Standard => &STD_BW_ENC_PARAMS,
        Alphabet::UrlSafe => &URL_BW_ENC_PARAMS,
    };
    unsafe {
        yolow64_encode_bw_nt(
            input.as_ptr(),
            output.as_mut_ptr().cast(),
            input.len(),
            params,
        )
    }
}

#[repr(C, align(64))]
struct Align64([u8; 64]);

const VBMI_SHUF: Align64 = Align64({
    let mut shuf = [0u8; 64];
    let mut q = 0;
    while q < 8 {
        let base_in = (q * 6) as u8;
        let base_out = q * 8;
        shuf[base_out] = base_in + 5;
        shuf[base_out + 1] = base_in + 4;
        shuf[base_out + 2] = base_in + 3;
        shuf[base_out + 3] = base_in + 2;
        shuf[base_out + 4] = base_in + 1;
        shuf[base_out + 5] = base_in;
        q += 1;
    }
    shuf
});

const VBMI_CTRL: Align64 = Align64({
    let mut ctrl = [0u8; 64];
    let shifts = [42u8, 36, 30, 24, 18, 12, 6, 0];
    let mut i = 0;
    while i < 64 {
        ctrl[i] = shifts[i & 7];
        i += 1;
    }
    ctrl
});

const STD_LUT64: Align64 = Align64(*STANDARD_ALPHABET);
const URL_LUT64: Align64 = Align64(*URL_ALPHABET);

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
unsafe fn vbmi_consts(alphabet: Alphabet) -> (__m512i, __m512i, __m512i) {
    let lut = match alphabet {
        Alphabet::Standard => &STD_LUT64,
        Alphabet::UrlSafe => &URL_LUT64,
    };
    // SAFETY: all three arrays are 64-byte aligned, 64-byte constants.
    unsafe {
        (
            _mm512_load_si512(VBMI_SHUF.0.as_ptr().cast()),
            _mm512_load_si512(VBMI_CTRL.0.as_ptr().cast()),
            _mm512_load_si512(lut.0.as_ptr().cast()),
        )
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
unsafe fn vbmi_encode_vec(bytes: __m512i, shuf: __m512i, ctrl: __m512i, lut: __m512i) -> __m512i {
    let gathered = _mm512_permutexvar_epi8(shuf, bytes);
    let idx = _mm512_multishift_epi64_epi8(ctrl, gathered);
    _mm512_permutexvar_epi8(idx, lut)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn load_12(src: *const u8) -> __m512i {
    // SAFETY: caller guarantees `src` is readable for 12 bytes.
    let (lo, hi32) = unsafe {
        (
            _mm_loadl_epi64(src.cast()),
            (src.add(8) as *const i32).read_unaligned(),
        )
    };
    _mm512_zextsi128_si512(_mm_insert_epi32::<2>(lo, hi32))
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn load_24(src: *const u8) -> __m512i {
    // SAFETY: caller guarantees `src` is readable for 24 bytes.
    let (lo, hi) = unsafe {
        (
            _mm_loadu_si128(src.cast()),
            _mm_loadl_epi64(src.add(16).cast()),
        )
    };
    _mm512_zextsi256_si512(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi))
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn load_48(src: *const u8) -> __m512i {
    // SAFETY: caller guarantees `src` is readable for 48 bytes.
    let (lo, hi) = unsafe {
        (
            _mm256_loadu_si256(src.cast()),
            _mm_loadu_si128(src.add(32).cast()),
        )
    };
    _mm512_inserti32x4::<2>(_mm512_zextsi256_si512(lo), hi)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn store_12(dst: *mut u8, v: __m512i) {
    let lo = _mm512_castsi512_si128(v);
    // SAFETY: caller guarantees `dst` is writable for 12 bytes.
    unsafe {
        _mm_storel_epi64(dst.cast(), lo);
        (dst.add(8) as *mut i32).write_unaligned(_mm_extract_epi32::<2>(lo));
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn store_24(dst: *mut u8, v: __m512i) {
    // SAFETY: caller guarantees `dst` is writable for 24 bytes.
    unsafe {
        _mm_storeu_si128(dst.cast(), _mm512_castsi512_si128(v));
        _mm_storel_epi64(dst.add(16).cast(), _mm512_extracti32x4_epi32::<1>(v));
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn store_44(dst: *mut u8, v: __m512i) {
    let x2 = _mm512_extracti32x4_epi32::<2>(v);
    // SAFETY: caller guarantees `dst` is writable for 44 bytes.
    unsafe {
        _mm256_storeu_si256(dst.cast(), _mm512_castsi512_si256(v));
        _mm_storel_epi64(dst.add(32).cast(), x2);
        (dst.add(40) as *mut i32).write_unaligned(_mm_extract_epi32::<2>(x2));
    }
}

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
unsafe fn store_up_to_64(mut dst: *mut u8, v: __m512i, n: usize) {
    if n == 64 {
        unsafe { _mm512_storeu_si512(dst.cast(), v) };
        return;
    }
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

/// Encode 8 bytes -> 12 padded chars via single-ZMM AVX-512 VBMI.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn encode_8(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert_eq!(input.len(), 8);
    debug_assert!(output.len() >= 12);
    let (shuf, ctrl, lut) = unsafe { vbmi_consts(alphabet) };
    let bytes = _mm512_zextsi128_si512(unsafe { _mm_loadl_epi64(input.as_ptr().cast()) });
    let res = unsafe { vbmi_encode_vec(bytes, shuf, ctrl, lut) };
    let padded = _mm512_mask_blend_epi8(1u64 << 11, res, _mm512_set1_epi8(b'=' as i8));
    unsafe { store_12(output.as_mut_ptr().cast(), padded) };
    12
}

/// Encode 12 bytes -> 16 chars via single-ZMM AVX-512 VBMI.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn encode_12(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert!(input.len() >= 12);
    debug_assert!(output.len() >= 16);
    let (shuf, ctrl, lut) = unsafe { vbmi_consts(alphabet) };
    let bytes = unsafe { load_12(input.as_ptr()) };
    let res = unsafe { vbmi_encode_vec(bytes, shuf, ctrl, lut) };
    unsafe { _mm_storeu_si128(output.as_mut_ptr().cast(), _mm512_castsi512_si128(res)) };
    16
}

/// Encode 16 bytes -> 24 padded chars via single-ZMM AVX-512 VBMI.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn encode_16(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert_eq!(input.len(), 16);
    debug_assert!(output.len() >= 24);
    let (shuf, ctrl, lut) = unsafe { vbmi_consts(alphabet) };
    let bytes = _mm512_zextsi128_si512(unsafe { _mm_loadu_si128(input.as_ptr().cast()) });
    let res = unsafe { vbmi_encode_vec(bytes, shuf, ctrl, lut) };
    let padded = _mm512_mask_blend_epi8(0x00c0_0000u64, res, _mm512_set1_epi8(b'=' as i8));
    unsafe { store_24(output.as_mut_ptr().cast(), padded) };
    24
}

/// Encode 24 bytes -> 32 chars via single-ZMM AVX-512 VBMI.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn encode_24(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert_eq!(input.len(), 24);
    debug_assert!(output.len() >= 32);
    let (shuf, ctrl, lut) = unsafe { vbmi_consts(alphabet) };
    let bytes = unsafe { load_24(input.as_ptr()) };
    let res = unsafe { vbmi_encode_vec(bytes, shuf, ctrl, lut) };
    unsafe { _mm256_storeu_si256(output.as_mut_ptr().cast(), _mm512_castsi512_si256(res)) };
    32
}

/// Encode 32 bytes -> 44 padded chars via single-ZMM AVX-512 VBMI.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn encode_32(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert_eq!(input.len(), 32);
    debug_assert!(output.len() >= 44);
    let (shuf, ctrl, lut) = unsafe { vbmi_consts(alphabet) };
    let bytes = _mm512_zextsi256_si512(unsafe { _mm256_loadu_si256(input.as_ptr().cast()) });
    let res = unsafe { vbmi_encode_vec(bytes, shuf, ctrl, lut) };
    let padded = _mm512_mask_blend_epi8(1u64 << 43, res, _mm512_set1_epi8(b'=' as i8));
    unsafe { store_44(output.as_mut_ptr().cast(), padded) };
    44
}

/// Encode 48 bytes -> 64 chars via single-ZMM AVX-512 VBMI.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn encode_48(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert_eq!(input.len(), 48);
    debug_assert!(output.len() >= 64);
    let (shuf, ctrl, lut) = unsafe { vbmi_consts(alphabet) };
    let bytes = unsafe { load_48(input.as_ptr()) };
    let res = unsafe { vbmi_encode_vec(bytes, shuf, ctrl, lut) };
    unsafe { _mm512_storeu_si512(output.as_mut_ptr().cast(), res) };
    64
}

/// Encode 64 bytes -> 88 padded chars via two-ZMM AVX-512 VBMI.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn encode_64(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert_eq!(input.len(), 64);
    debug_assert!(output.len() >= 88);
    let (shuf, ctrl, lut) = unsafe { vbmi_consts(alphabet) };
    let src = input.as_ptr();
    let dst = output.as_mut_ptr().cast::<u8>();
    let b0 = unsafe { _mm512_loadu_si512(src.cast()) };
    let b1 = _mm512_zextsi128_si512(unsafe { _mm_loadu_si128(src.add(48).cast()) });
    let r0 = unsafe { vbmi_encode_vec(b0, shuf, ctrl, lut) };
    let r1 = unsafe { vbmi_encode_vec(b1, shuf, ctrl, lut) };
    let p1 = _mm512_mask_blend_epi8(0x00c0_0000u64, r1, _mm512_set1_epi8(b'=' as i8));
    unsafe {
        _mm512_storeu_si512(dst.cast(), r0);
        store_24(dst.add(64), p1);
    }
    88
}

/// Encode 96 bytes -> 128 chars via two-ZMM AVX-512 VBMI.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn encode_96(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert_eq!(input.len(), 96);
    debug_assert!(output.len() >= 128);
    let (shuf, ctrl, lut) = unsafe { vbmi_consts(alphabet) };
    let src = input.as_ptr();
    let dst = output.as_mut_ptr();
    let b0 = unsafe { _mm512_loadu_si512(src.cast()) };
    let b1 = unsafe { load_48(src.add(48)) };
    let r0 = unsafe { vbmi_encode_vec(b0, shuf, ctrl, lut) };
    let r1 = unsafe { vbmi_encode_vec(b1, shuf, ctrl, lut) };
    unsafe {
        _mm512_storeu_si512(dst.cast(), r0);
        _mm512_storeu_si512(dst.add(64).cast(), r1);
    }
    128
}

/// Encode 128 bytes -> 172 padded chars via three-ZMM AVX-512 VBMI.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn encode_128(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert_eq!(input.len(), 128);
    debug_assert!(output.len() >= 172);
    let (shuf, ctrl, lut) = unsafe { vbmi_consts(alphabet) };
    let src = input.as_ptr();
    let dst = output.as_mut_ptr().cast::<u8>();
    let b0 = unsafe { _mm512_loadu_si512(src.cast()) };
    let b1 = unsafe { _mm512_loadu_si512(src.add(48).cast()) };
    let b2 = _mm512_zextsi256_si512(unsafe { _mm256_loadu_si256(src.add(96).cast()) });
    let r0 = unsafe { vbmi_encode_vec(b0, shuf, ctrl, lut) };
    let r1 = unsafe { vbmi_encode_vec(b1, shuf, ctrl, lut) };
    let r2 = unsafe { vbmi_encode_vec(b2, shuf, ctrl, lut) };
    let p2 = _mm512_mask_blend_epi8(1u64 << 43, r2, _mm512_set1_epi8(b'=' as i8));
    unsafe {
        _mm512_storeu_si512(dst.cast(), r0);
        _mm512_storeu_si512(dst.add(64).cast(), r1);
        store_44(dst.add(128), p2);
    }
    172
}

/// Encode any arbitrary input of `1..=48` bytes in a single AVX-512 VBMI pass
/// using exact unmasked sub-vector loads and stores (zero masked memory ops ->
/// zero 24c/750c 4 KiB page-cross penalties on Zen 5).
///
/// # Safety
/// AVX-512F, AVX-512BW, AVX-512VL, and AVX-512VBMI must be available,
/// `1 <= input.len() <= 48`, and `output` must hold the exact encoded length.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn encode_up_to_48(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
    padding: bool,
) -> usize {
    let n = input.len();
    debug_assert!((1..=48).contains(&n));
    let (shuf, ctrl, lut) = unsafe { vbmi_consts(alphabet) };
    let src = input.as_ptr();
    let bytes = if n == 48 {
        unsafe { load_48(src) }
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
    };
    let res = unsafe { vbmi_encode_vec(bytes, shuf, ctrl, lut) };
    let full = n / 3 * 4;
    let rem = n % 3;
    let data_chars = full + if rem == 0 { 0 } else { rem + 1 };
    let total_chars = if rem != 0 && padding {
        full + 4
    } else {
        data_chars
    };
    let final_vec = if total_chars > data_chars {
        let out_mask = if total_chars == 64 {
            u64::MAX
        } else {
            (1u64 << total_chars) - 1
        };
        let pad_mask = out_mask ^ ((1u64 << data_chars) - 1);
        _mm512_mask_blend_epi8(pad_mask, res, _mm512_set1_epi8(b'=' as i8))
    } else {
        res
    };
    unsafe { store_up_to_64(output.as_mut_ptr().cast(), final_vec, total_chars) };
    total_chars
}
