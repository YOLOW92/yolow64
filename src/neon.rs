//! AArch64 NEON bulk kernels using hardware de-interleaving (`vld3q_u8` / `vld4q_u8`),
//! 64-byte hardware table lookup (`vqtbl4q_u8` / `vqtbx4q_u8`), shift-insert (`vsliq_n_u8`),
//! and interleaving stores (`vst4q_u8` / `vst3q_u8`) — 2× unrolled with zero stack spills
//! (Muła & Lemire, ACM TWEB 2018).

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

/// Encode complete 48-byte blocks into 64-byte Base64 outputs using 2× unrolled
/// NEON `vld3q_u8` + `vsliq_n_u8` + `vqtbl4q_u8` + `vst4q_u8`.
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

        macro_rules! encode_block {
            ($rgb:expr) => {{
                let s0 = vshrq_n_u8::<2>($rgb.0);
                let s1 = vandq_u8(vsliq_n_u8::<4>(vshrq_n_u8::<4>($rgb.1), $rgb.0), mask3f);
                let s2 = vandq_u8(vsliq_n_u8::<2>(vshrq_n_u8::<6>($rgb.2), $rgb.1), mask3f);
                let s3 = vandq_u8($rgb.2, mask3f);
                uint8x16x4_t(
                    vqtbl4q_u8(lut, s0),
                    vqtbl4q_u8(lut, s1),
                    vqtbl4q_u8(lut, s2),
                    vqtbl4q_u8(lut, s3),
                )
            }};
        }

        while input.len() - at >= 96 {
            let rgb0 = vld3q_u8(src.add(at));
            let rgb1 = vld3q_u8(src.add(at + 48));
            let out0 = encode_block!(rgb0);
            let out1 = encode_block!(rgb1);
            vst4q_u8(dst.add(out), out0);
            vst4q_u8(dst.add(out + 64), out1);
            at += 96;
            out += 128;
        }

        while input.len() - at >= 48 {
            let rgb = vld3q_u8(src.add(at));
            vst4q_u8(dst.add(out), encode_block!(rgb));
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

/// Validate a complete-16-byte-block prefix using linear NEON 128-byte LUT
/// lookups (`vld1q_u8` + `vqtbl4q_u8`/`vqtbx4q_u8`) with dual error accumulators.
///
/// # Safety
/// The CPU must support NEON.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn validate_bulk(input: &[u8], alphabet: Alphabet) -> bool {
    let (lo_tbl, hi_tbl) = match alphabet {
        Alphabet::Standard => (&STD_DEC_LO, &STD_DEC_HI),
        Alphabet::UrlSafe => (&URL_DEC_LO, &URL_DEC_HI),
    };
    let src = input.as_ptr();
    let mut at = 0usize;

    // SAFETY: `lo_tbl` and `hi_tbl` are 64 bytes each; all loads are in bounds.
    unsafe {
        let lut_lo = vld1q_u8_x4(lo_tbl.as_ptr());
        let lut_hi = vld1q_u8_x4(hi_tbl.as_ptr());
        let v64 = vdupq_n_u8(64);
        let mut err0 = vdupq_n_u8(0);
        let mut err1 = vdupq_n_u8(0);

        macro_rules! check_vec {
            ($x:expr, $err:ident) => {{
                let lo = vqtbl4q_u8(lut_lo, $x);
                let val = vqtbx4q_u8(lo, lut_hi, vsubq_u8($x, v64));
                $err = vorrq_u8($err, vorrq_u8($x, val));
            }};
        }

        while input.len() - at >= 64 {
            let x0 = vld1q_u8(src.add(at));
            let x1 = vld1q_u8(src.add(at + 16));
            let x2 = vld1q_u8(src.add(at + 32));
            let x3 = vld1q_u8(src.add(at + 48));
            check_vec!(x0, err0);
            check_vec!(x1, err1);
            check_vec!(x2, err0);
            check_vec!(x3, err1);
            at += 64;
        }
        while input.len() - at >= 16 {
            let x = vld1q_u8(src.add(at));
            check_vec!(x, err0);
            at += 16;
        }

        (vmaxvq_u8(vorrq_u8(err0, err1)) & 0x80) == 0
    }
}

/// Decode complete 64-byte Base64 blocks into 48-byte binary outputs using 2×
/// unrolled NEON `vld4q_u8` + `vqtbl4q_u8`/`vqtbx4q_u8` + `vst3q_u8`, validating
/// all 256 byte values via dual MSB accumulators (`err |= raw | val`).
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
        let mut err0 = vdupq_n_u8(0);
        let mut err1 = vdupq_n_u8(0);

        macro_rules! lookup {
            ($x:expr, $err:ident) => {{
                let lo = vqtbl4q_u8(lut_lo, $x);
                let val = vqtbx4q_u8(lo, lut_hi, vsubq_u8($x, v64));
                $err = vorrq_u8($err, vorrq_u8($x, val));
                val
            }};
        }

        macro_rules! pack_block {
            ($q:expr, $err:ident) => {{
                let v0 = lookup!($q.0, $err);
                let v1 = lookup!($q.1, $err);
                let v2 = lookup!($q.2, $err);
                let v3 = lookup!($q.3, $err);
                let out0 = vorrq_u8(vshlq_n_u8::<2>(v0), vshrq_n_u8::<4>(v1));
                let out1 = vorrq_u8(vshlq_n_u8::<4>(v1), vshrq_n_u8::<2>(v2));
                let out2 = vsliq_n_u8::<6>(v3, v2);
                uint8x16x3_t(out0, out1, out2)
            }};
        }

        let mut block = 0usize;
        while block + 2 <= blocks {
            let q0 = vld4q_u8(src.add(block * 64));
            let q1 = vld4q_u8(src.add((block + 1) * 64));
            let p0 = pack_block!(q0, err0);
            let p1 = pack_block!(q1, err1);
            vst3q_u8(dst.add(block * 48), p0);
            vst3q_u8(dst.add((block + 1) * 48), p1);
            block += 2;
        }
        if block < blocks {
            let q = vld4q_u8(src.add(block * 64));
            vst3q_u8(dst.add(block * 48), pack_block!(q, err0));
        }

        if (vmaxvq_u8(vorrq_u8(err0, err1)) & 0x80) != 0 {
            return Err(first_invalid(&input[..blocks * 64], alphabet));
        }
    }
    Ok(blocks * 64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;

    #[test]
    fn neon_encode_decode_validate_exhaustive_bytes() {
        if !crate::cpu::neon_available() {
            return;
        }
        for (alphabet, eng) in [
            (
                Alphabet::Standard,
                &base64::engine::general_purpose::STANDARD,
            ),
            (
                Alphabet::UrlSafe,
                &base64::engine::general_purpose::URL_SAFE,
            ),
        ] {
            let is_valid = |b: u8| match alphabet {
                Alphabet::Standard => b.is_ascii_alphanumeric() || b == b'+' || b == b'/',
                Alphabet::UrlSafe => b.is_ascii_alphanumeric() || b == b'-' || b == b'_',
            };
            for raw_len in [48usize, 96, 144, 192, 384] {
                let raw: Vec<u8> = (0..raw_len).map(|i| (i * 73 + 19) as u8).collect();
                let expected = eng.encode(&raw).into_bytes();
                let mut enc_buf = vec![MaybeUninit::new(0xa5u8); expected.len() + 32];
                let consumed =
                    unsafe { encode(&raw, &mut enc_buf[16..16 + expected.len()], alphabet) };
                assert_eq!(consumed, raw_len);
                let enc_raw = unsafe {
                    std::slice::from_raw_parts(enc_buf.as_ptr().cast::<u8>(), enc_buf.len())
                };
                assert_eq!(&enc_raw[16..16 + expected.len()], expected.as_slice());
                assert!(enc_raw[..16].iter().all(|&b| b == 0xa5));
                assert!(enc_raw[16 + expected.len()..].iter().all(|&b| b == 0xa5));

                assert!(unsafe { validate_bulk(&expected, alphabet) });
                let mut dec_buf = vec![MaybeUninit::new(0x5au8); raw_len + 32];
                let dec_n =
                    unsafe { decode(&expected, &mut dec_buf[16..16 + raw_len], alphabet) }.unwrap();
                assert_eq!(dec_n, expected.len());
                let dec_raw = unsafe {
                    std::slice::from_raw_parts(dec_buf.as_ptr().cast::<u8>(), dec_buf.len())
                };
                assert_eq!(&dec_raw[16..16 + raw_len], raw.as_slice());
                assert!(dec_raw[..16].iter().all(|&b| b == 0x5a));
                assert!(dec_raw[16 + raw_len..].iter().all(|&b| b == 0x5a));
            }

            // Exhaustive 0..=255 byte rejection across 3 blocks (192 bytes: 2× unrolled + 1× tail).
            let base = vec![b'A'; 192];
            let mut out = vec![MaybeUninit::<u8>::uninit(); 144];
            for pos in [0usize, 1, 15, 16, 63, 64, 127, 128, 191] {
                for byte in 0..=255u8 {
                    let mut buf = base.clone();
                    buf[pos] = byte;
                    let dec_res = unsafe { decode(&buf, &mut out, alphabet) };
                    let val_ok = unsafe { validate_bulk(&buf, alphabet) };
                    if is_valid(byte) {
                        assert_eq!(dec_res, Ok(192), "valid byte={byte} pos={pos}");
                        assert!(val_ok, "validate valid byte={byte} pos={pos}");
                    } else {
                        assert_eq!(dec_res, Err(pos), "invalid byte={byte} pos={pos}");
                        assert!(!val_ok, "validate invalid byte={byte} pos={pos}");
                    }
                }
            }
        }
    }
}
