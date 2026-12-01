//! AArch64 NEON bulk kernels using hardware de-interleaving (`vld3q_u8` / `vld4q_u8`),
//! 64-byte hardware table lookup (`vqtbl4q_u8` / `vqtbx4q_u8`), and interleaving stores
//! (`vst4q_u8` / `vst3q_u8`) — zero stack spills (Muła & Lemire, ACM TWEB 2018).

use crate::Alphabet;
use crate::tables::{STANDARD_ALPHABET, URL_ALPHABET};
use std::arch::aarch64::*;
use std::mem::MaybeUninit;

const fn make_neon_lut(url: bool, hi: bool) -> [u8; 64] {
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
    tbl
}

static STD_DEC_LO: [u8; 64] = make_neon_lut(false, false);
static STD_DEC_HI: [u8; 64] = make_neon_lut(false, true);
static URL_DEC_LO: [u8; 64] = make_neon_lut(true, false);
static URL_DEC_HI: [u8; 64] = make_neon_lut(true, true);

/// Encode complete 48-byte blocks into 64-byte Base64 outputs using NEON
/// `vld3q_u8` + `vqtbl4q_u8` + `vst4q_u8`.
///
/// # Safety
/// The CPU must support NEON, and `output` must fit every encoded group.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn encode(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> usize {
    let table = match alphabet {
        Alphabet::Standard => STANDARD_ALPHABET,
        Alphabet::UrlSafe => URL_ALPHABET,
    };
    let src = input.as_ptr();
    let dst = output.as_mut_ptr().cast::<u8>();
    let mut at = 0usize;
    let mut out = 0usize;

    // SAFETY: `table` is 64 bytes; NEON support is guaranteed by the caller.
    unsafe {
        let lut = vld1q_u8_x4(table.as_ptr());
        let mask3f = vdupq_n_u8(0x3f);

        while input.len() - at >= 48 {
            let rgb = vld3q_u8(src.add(at));
            let s0 = vshrq_n_u8::<2>(rgb.0);
            let s1 = vandq_u8(
                vorrq_u8(vshlq_n_u8::<4>(rgb.0), vshrq_n_u8::<4>(rgb.1)),
                mask3f,
            );
            let s2 = vandq_u8(
                vorrq_u8(vshlq_n_u8::<2>(rgb.1), vshrq_n_u8::<6>(rgb.2)),
                mask3f,
            );
            let s3 = vandq_u8(rgb.2, mask3f);

            let c0 = vqtbl4q_u8(lut, s0);
            let c1 = vqtbl4q_u8(lut, s1);
            let c2 = vqtbl4q_u8(lut, s2);
            let c3 = vqtbl4q_u8(lut, s3);

            vst4q_u8(dst.add(out), uint8x16x4_t(c0, c1, c2, c3));
            at += 48;
            out += 64;
        }
    }
    at
}

fn first_invalid(input: &[u8], alphabet: Alphabet) -> usize {
    input
        .iter()
        .position(|&byte| match alphabet {
            Alphabet::Standard => !(byte.is_ascii_alphanumeric() || byte == b'+' || byte == b'/'),
            Alphabet::UrlSafe => !(byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_'),
        })
        .unwrap_or(0)
}

/// Decode complete 64-byte Base64 blocks into 48-byte binary outputs using NEON
/// `vld4q_u8` + `vqtbl4q_u8`/`vqtbx4q_u8` + `vst3q_u8`, validating all 256 byte
/// values via MSB accumulation (`err |= raw | val`) with zero stack spills.
///
/// # Safety
/// The CPU must support NEON, `input.len()` must be a multiple of 64 (or the
/// caller only relies on complete 64-byte blocks), and `output` must fit 48
/// bytes per 64-byte input block.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn decode(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
) -> Result<usize, usize> {
    let (lo_tbl, hi_tbl) = match alphabet {
        Alphabet::Standard => (&STD_DEC_LO, &STD_DEC_HI),
        Alphabet::UrlSafe => (&URL_DEC_LO, &URL_DEC_HI),
    };
    let blocks = input.len() / 64;
    if blocks == 0 {
        return Ok(0);
    }
    let src = input.as_ptr();
    let dst = output.as_mut_ptr().cast::<u8>();

    // SAFETY: `lo_tbl` and `hi_tbl` are 64 bytes each; `blocks * 64 <= input.len()`
    // and `blocks * 48 <= output.len()`.
    unsafe {
        let lut_lo = vld1q_u8_x4(lo_tbl.as_ptr());
        let lut_hi = vld1q_u8_x4(hi_tbl.as_ptr());
        let v64 = vdupq_n_u8(64);
        let mut err = vdupq_n_u8(0);

        macro_rules! lookup {
            ($x:expr) => {{
                let lo = vqtbl4q_u8(lut_lo, $x);
                let val = vqtbx4q_u8(lo, lut_hi, vsubq_u8($x, v64));
                err = vorrq_u8(err, vorrq_u8($x, val));
                val
            }};
        }

        for block in 0..blocks {
            let q = vld4q_u8(src.add(block * 64));
            let v0 = lookup!(q.0);
            let v1 = lookup!(q.1);
            let v2 = lookup!(q.2);
            let v3 = lookup!(q.3);

            let out0 = vorrq_u8(vshlq_n_u8::<2>(v0), vshrq_n_u8::<4>(v1));
            let out1 = vorrq_u8(vshlq_n_u8::<4>(v1), vshrq_n_u8::<2>(v2));
            let out2 = vorrq_u8(vshlq_n_u8::<6>(v2), v3);

            vst3q_u8(dst.add(block * 48), uint8x16x3_t(out0, out1, out2));
        }

        if (vmaxvq_u8(err) & 0x80) != 0 {
            return Err(first_invalid(&input[..blocks * 64], alphabet));
        }
    }
    Ok(blocks * 64)
}
