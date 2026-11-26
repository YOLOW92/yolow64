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
/// 16-byte aligned `output`). Encodes all input bytes including trailing 1..2 bytes
/// and optional `=` padding. Returns exact output bytes written.
///
/// # Safety
/// AVX-512F, AVX-512BW, AVX-512VL, and AVX-512VBMI must be available,
/// `input.len() >= 48`, `output` must be 16-byte aligned and hold
/// `encoded_len(input.len())` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(crate) unsafe fn encode_vbmi_asm_nt(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
    padding: bool,
) -> usize {
    debug_assert!(input.len() >= 48);
    debug_assert_eq!(output.as_mut_ptr() as usize % 16, 0);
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
/// (`input.len() >= 48`, 16-byte aligned `output`).
///
/// # Safety
/// AVX-512F, AVX-512BW, and AVX-512VL must be available, `input.len() >= 48`,
/// `output` must be 16-byte aligned and hold `input.len() / 3 * 4` bytes.
#[allow(dead_code)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(crate) unsafe fn encode_bw_asm_nt(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    debug_assert!(input.len() >= 48);
    debug_assert_eq!(output.as_mut_ptr() as usize % 16, 0);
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
    unsafe { _mm512_mask_storeu_epi8(output.as_mut_ptr().cast(), 0x0fffu64, padded) };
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
    let bytes = unsafe { _mm512_maskz_loadu_epi8(0x0fffu64, input.as_ptr().cast()) };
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
    unsafe { _mm512_mask_storeu_epi8(output.as_mut_ptr().cast(), 0x00ff_ffffu64, padded) };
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
    let bytes = unsafe { _mm512_maskz_loadu_epi8(0x00ff_ffffu64, input.as_ptr().cast()) };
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
    unsafe {
        _mm512_mask_storeu_epi8(output.as_mut_ptr().cast(), (1u64 << 44) - 1, padded);
    }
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
    let bytes = unsafe { _mm512_maskz_loadu_epi8(0x0000_ffff_ffff_ffffu64, input.as_ptr().cast()) };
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
    let dst = output.as_mut_ptr();
    let b0 = unsafe { _mm512_loadu_si512(src.cast()) };
    let b1 = _mm512_zextsi128_si512(unsafe { _mm_loadu_si128(src.add(48).cast()) });
    let r0 = unsafe { vbmi_encode_vec(b0, shuf, ctrl, lut) };
    let r1 = unsafe { vbmi_encode_vec(b1, shuf, ctrl, lut) };
    let p1 = _mm512_mask_blend_epi8(0x00c0_0000u64, r1, _mm512_set1_epi8(b'=' as i8));
    unsafe {
        _mm512_storeu_si512(dst.cast(), r0);
        _mm512_mask_storeu_epi8(dst.add(64).cast(), 0x00ff_ffffu64, p1);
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
    let b1 = unsafe { _mm512_maskz_loadu_epi8(0x0000_ffff_ffff_ffffu64, src.add(48).cast()) };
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
    let dst = output.as_mut_ptr();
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
        _mm512_mask_storeu_epi8(dst.add(128).cast(), (1u64 << 44) - 1, p2);
    }
    172
}

/// Encode any arbitrary input of `1..=48` bytes in a single masked ZMM pass!
/// Handles both padded and unpadded output with zero scalar loops.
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
    let in_mask = (1u64 << n) - 1;
    let bytes = unsafe { _mm512_maskz_loadu_epi8(in_mask, input.as_ptr().cast()) };
    let res = unsafe { vbmi_encode_vec(bytes, shuf, ctrl, lut) };
    let full = n / 3 * 4;
    let rem = n % 3;
    let data_chars = full + if rem == 0 { 0 } else { rem + 1 };
    let total_chars = if rem != 0 && padding {
        full + 4
    } else {
        data_chars
    };
    let out_mask = if total_chars == 64 {
        u64::MAX
    } else {
        (1u64 << total_chars) - 1
    };
    let final_vec = if total_chars > data_chars {
        let pad_mask = out_mask ^ ((1u64 << data_chars) - 1);
        _mm512_mask_blend_epi8(pad_mask, res, _mm512_set1_epi8(b'=' as i8))
    } else {
        res
    };
    unsafe { _mm512_mask_storeu_epi8(output.as_mut_ptr().cast(), out_mask, final_vec) };
    total_chars
}
