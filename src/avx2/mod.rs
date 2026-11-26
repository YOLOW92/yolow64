mod decode;
mod decode_asm;
mod decode_short;
mod encode;
mod encode_asm;
mod whitespace;

pub(crate) use decode::{
    decode_any_with, decode_hash4_tail44, decode_hash4_tail88, decode_mime_lines, decode_with,
    validate_bulk,
};
pub(crate) use decode_short::{
    decode12, decode16, decode24, decode32, decode44, decode64, decode88, decode128, decode172,
};
pub(crate) use encode::{
    encode_8, encode_12, encode_16, encode_24, encode_32, encode_48, encode_64, encode_96,
    encode_128, encode_fast_asm, encode_fast_asm_nt, encode_load16,
};
pub(crate) use whitespace::{filter_whitespace, first_special};

#[cfg(test)]
mod tests {
    use super::decode_asm::{
        STD_PARAMS, URL_PARAMS, yolow64_decode_std4, yolow64_decode_std4_exact, yolow64_decode_url4,
    };
    use super::encode::mulhi_epu16;
    use super::*;
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    #[test]
    fn whitespace_filter_matches_scalar_for_all_bytes_and_boundaries() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut input = [0u8; 192];
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 192] {
            for byte in 0..=255u8 {
                for (i, b) in input.iter_mut().enumerate() {
                    *b = if i % 7 == 0 { byte } else { (i * 73) as u8 };
                }
                for capacity in [0, 1, 31, 32, 33, 64, 127, 192] {
                    let mut storage = [MaybeUninit::new(0xa5u8); 208];
                    // SAFETY: AVX2 was detected and both disjoint slices are
                    // valid for their respective lengths.
                    let (consumed, written) =
                        unsafe { filter_whitespace(&input[..len], &mut storage[8..8 + capacity]) };
                    let expected: Vec<u8> = input[..consumed]
                        .iter()
                        .copied()
                        .filter(|b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
                        .collect();
                    assert_eq!(consumed, len.min(capacity));
                    assert_eq!(written, expected.len());
                    // SAFETY: the whole array was initialized before calling
                    // the filter, which only writes initialized bytes.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(storage.as_ptr().cast::<u8>(), storage.len())
                    };
                    assert_eq!(&bytes[8..8 + written], expected);
                    assert!(bytes[..8].iter().all(|&b| b == 0xa5));
                    assert!(bytes[8 + capacity..].iter().all(|&b| b == 0xa5));
                }
            }
        }
    }

    #[test]
    fn decode_asm_std4_and_url4_match_reference() {
        use base64::Engine as _;
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let decoded: Vec<u8> = (0..96).map(|i| (i * 37 + 11) as u8).collect();
        let std_enc = base64::engine::general_purpose::STANDARD.encode(&decoded);
        let url_enc = base64::engine::general_purpose::URL_SAFE.encode(&decoded);

        // Spill variant writes 4 extra bytes past 96.
        let mut out_spill = [0x55u8; 100];
        // SAFETY: AVX2 is available and `out_spill` has 4 bytes of trailing room.
        let status = unsafe {
            yolow64_decode_std4(std_enc.as_ptr(), out_spill.as_mut_ptr(), 1, &STD_PARAMS)
        };
        assert_eq!(status, usize::MAX);
        assert_eq!(&out_spill[..96], &decoded[..]);

        // Exact variant writes strictly 96 bytes (canary at index 96 untouched).
        let mut out_exact = [0xa5u8; 97];
        // SAFETY: AVX2 is available; exact variant writes strictly 96 bytes.
        let status = unsafe {
            yolow64_decode_std4_exact(std_enc.as_ptr(), out_exact.as_mut_ptr(), 1, &STD_PARAMS)
        };
        assert_eq!(status, usize::MAX);
        assert_eq!(&out_exact[..96], &decoded[..]);
        assert_eq!(out_exact[96], 0xa5);

        let mut out_url = [0x55u8; 100];
        // SAFETY: AVX2 is available and `out_url` has 4 bytes of trailing room.
        let status =
            unsafe { yolow64_decode_url4(url_enc.as_ptr(), out_url.as_mut_ptr(), 1, &URL_PARAMS) };
        assert_eq!(status, usize::MAX);
        assert_eq!(&out_url[..96], &decoded[..]);
    }

    #[test]
    fn mulhi_matches_words() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        // SAFETY: AVX2 was detected and the store writes exactly 32 bytes into
        // the 16-element u16 array.
        let out = unsafe {
            let a = _mm256_setr_epi16(
                0x1234, -1, -32767, 7, 0x4000, 0x3333, 0x1111, -21555, 0x1234, -1, -32767, 7,
                0x4000, 0x3333, 0x1111, -21555,
            );
            let b = _mm256_set1_epi32(0x04000040);
            let got = mulhi_epu16(a, b);
            let mut out = [0u16; 16];
            _mm256_storeu_si256(out.as_mut_ptr().cast(), got);
            out
        };
        for (i, &x) in out.iter().enumerate() {
            let m = if i % 2 == 0 { 0x40 } else { 0x400 };
            let input = [
                0x1234u16, 0xffff, 0x8001, 7, 0x4000, 0x3333, 0x1111, 0xabcd, 0x1234, 0xffff,
                0x8001, 7, 0x4000, 0x3333, 0x1111, 0xabcd,
            ][i];
            assert_eq!(x, ((input as u32 * m) >> 16) as u16, "word {i}");
        }
    }
}
