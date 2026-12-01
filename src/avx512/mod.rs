//! AVX-512 Base64 encoding, decoding, validation, and whitespace kernels.
//!
//! Covers three hardware sub-tiers on x86-64:
//! - **AVX-512 BW/VL** (`avx512f + avx512bw + avx512vl`, e.g. Skylake-SP):
//!   512-bit De Morgan decode/validate (`vpternlogd`), 512-bit `vpermd`+`vpshufb`
//!   encode, and 128-byte/iter `first_special`.
//! - **AVX-512 VBMI** (`+ avx512vbmi`, e.g. Ice Lake, Zen 4/5):
//!   3-op `vpermb`+`vpmultishiftqb`+`vpermb` encode (3-constant medium fast
//!   path, single-block L1d-writeback Store-Queue pacing band, 4×2
//!   modulo-scheduled L1/L2 software pipelining, and 4-block `prefetchw +2048`
//!   in the L3 RFO window), 5-op `vpermt2b`+`vpternlogd`+`vpmaddubsw`+`vpmaddwd`
//!   +`vpermb` decode with `vmovdqa32 {%k5/%k6/%k7}` 3×64B contiguous
//!   interleaved stores (eliminating 4K page-split ROB stalls), 4×2 L1d/L2
//!   overlapping loop with contiguous drain, `vmovdqa32`-stitched 64-byte NT
//!   streaming (`gcd(4,64)=4` encode peeling, Bézout `gcd(3,64)=1` decode
//!   peeling), zero-masked-memory-op short/tail kernels, and zero-copy 4-line
//!   MIME-76 / PEM-64 decoders.
//! - **AVX-512 VBMI2** (`+ avx512vbmi2`):
//!   Branchless 64-byte/iter `vpcompressb` whitespace compaction.

mod decode;
mod decode_bw_asm;
mod decode_vbmi_asm;
mod encode;
mod encode_asm;
mod whitespace;

#[allow(unused_imports)]
pub(crate) use decode::{
    decode_bw_any_with, decode_bw_bulk4, decode_mime_lines_vbmi, decode_vbmi_any_with,
    decode_vbmi_full, decode12, decode16, decode24, decode32, decode44, decode64, decode88,
    decode128, decode172, validate_bw_bulk, validate_vbmi_bulk,
};
#[allow(unused_imports)]
pub(crate) use encode::{
    encode_8, encode_12, encode_16, encode_24, encode_32, encode_48, encode_64, encode_96,
    encode_128, encode_bw_asm, encode_bw_asm_nt, encode_up_to_48, encode_vbmi_asm,
    encode_vbmi_asm_nt,
};
pub(crate) use whitespace::{filter_whitespace_vbmi2, first_special};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Alphabet;
    use base64::Engine as _;
    use std::mem::MaybeUninit;

    #[test]
    fn encode_vbmi_and_bw_match_reference_all_lengths_and_alignments() {
        let has_bw = std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl");
        if !has_bw {
            return;
        }
        let has_vbmi = std::is_x86_feature_detected!("avx512vbmi");

        let max_len = 6_291_650usize;
        let input: Vec<u8> = (0..max_len).map(|i| (i * 73 + 19) as u8).collect();
        let lengths = [
            48usize, 49, 50, 51, 63, 64, 65, 95, 96, 97, 111, 112, 113, 191, 192, 193, 207, 208,
            209, 383, 384, 385, 399, 400, 401, 575, 576, 577, 783, 784, 785, 4096, 8575, 8576,
            8577, 16384, 20_480, 20_481, 20_528, 32768, 32769, 49151, 49152, 49153, 163_840,
            163_841, 393_216, 655_360, 655_361, 655_552, 1_572_864, 6_291_456, 6_291_457,
            6_291_648,
        ];

        for (alphabet, engine) in [
            (
                Alphabet::Standard,
                &base64::engine::general_purpose::STANDARD,
            ),
            (
                Alphabet::UrlSafe,
                &base64::engine::general_purpose::URL_SAFE,
            ),
        ] {
            for &len in &lengths {
                let groups = len / 3 * 3;
                let expected = engine.encode(&input[..groups]).into_bytes();
                let out_len = expected.len();

                // Test BW & VBMI cached + NT across 4-byte alignment classes (gcd(4,64)=4) + unaligned (1)
                for &align in &[0usize, 1, 4, 8, 12, 16, 20, 32, 48, 60] {
                    let mut buf = vec![MaybeUninit::new(0xa5u8); align + out_len + 128];
                    let base = (64 - (buf.as_ptr() as usize % 64)) % 64 + align;
                    let consumed = unsafe {
                        encode_bw_asm(&input[..len], &mut buf[base..base + out_len], alphabet)
                    };
                    assert_eq!(consumed, groups, "bw cached len={len} align={align}");
                    let raw =
                        unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len()) };
                    assert_eq!(
                        &raw[base..base + out_len],
                        expected.as_slice(),
                        "bw cached data len={len}"
                    );
                    assert!(raw[..base].iter().all(|&b| b == 0xa5));
                    assert!(raw[base + out_len..].iter().all(|&b| b == 0xa5));

                    if align % 4 == 0 {
                        buf.fill(MaybeUninit::new(0x5au8));
                        let consumed = unsafe {
                            encode_bw_asm_nt(
                                &input[..len],
                                &mut buf[base..base + out_len],
                                alphabet,
                            )
                        };
                        assert_eq!(consumed, groups, "bw nt len={len} align={align}");
                        let raw = unsafe {
                            std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len())
                        };
                        assert_eq!(
                            &raw[base..base + out_len],
                            expected.as_slice(),
                            "bw nt data len={len} align={align}"
                        );
                        assert!(raw[..base].iter().all(|&b| b == 0x5a));
                        assert!(raw[base + out_len..].iter().all(|&b| b == 0x5a));
                    }

                    if has_vbmi {
                        for (padding, eng_full) in [
                            (
                                true,
                                match alphabet {
                                    Alphabet::Standard => {
                                        &base64::engine::general_purpose::STANDARD
                                    }
                                    Alphabet::UrlSafe => &base64::engine::general_purpose::URL_SAFE,
                                },
                            ),
                            (
                                false,
                                match alphabet {
                                    Alphabet::Standard => {
                                        &base64::engine::general_purpose::STANDARD_NO_PAD
                                    }
                                    Alphabet::UrlSafe => {
                                        &base64::engine::general_purpose::URL_SAFE_NO_PAD
                                    }
                                },
                            ),
                        ] {
                            let exp_full = eng_full.encode(&input[..len]).into_bytes();
                            let full_out = exp_full.len();
                            let mut fbuf = vec![MaybeUninit::new(0xa5u8); align + full_out + 128];
                            let fbase = (64 - (fbuf.as_ptr() as usize % 64)) % 64 + align;
                            let written = unsafe {
                                encode_vbmi_asm(
                                    &input[..len],
                                    &mut fbuf[fbase..fbase + full_out],
                                    alphabet,
                                    padding,
                                )
                            };
                            assert_eq!(written, full_out, "vbmi cached len={len} pad={padding}");
                            let raw = unsafe {
                                std::slice::from_raw_parts(fbuf.as_ptr().cast::<u8>(), fbuf.len())
                            };
                            assert_eq!(
                                &raw[fbase..fbase + full_out],
                                exp_full.as_slice(),
                                "vbmi cached data len={len} pad={padding}"
                            );
                            assert!(raw[..fbase].iter().all(|&b| b == 0xa5));
                            assert!(raw[fbase + full_out..].iter().all(|&b| b == 0xa5));

                            if align % 4 == 0 {
                                fbuf.fill(MaybeUninit::new(0x5au8));
                                let written = unsafe {
                                    encode_vbmi_asm_nt(
                                        &input[..len],
                                        &mut fbuf[fbase..fbase + full_out],
                                        alphabet,
                                        padding,
                                    )
                                };
                                assert_eq!(
                                    written, full_out,
                                    "vbmi nt len={len} align={align} pad={padding}"
                                );
                                let raw = unsafe {
                                    std::slice::from_raw_parts(
                                        fbuf.as_ptr().cast::<u8>(),
                                        fbuf.len(),
                                    )
                                };
                                assert_eq!(
                                    &raw[fbase..fbase + full_out],
                                    exp_full.as_slice(),
                                    "vbmi nt data len={len} align={align} pad={padding}"
                                );
                                assert!(raw[..fbase].iter().all(|&b| b == 0x5a));
                                assert!(raw[fbase + full_out..].iter().all(|&b| b == 0x5a));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn encode_vbmi_short_kernels_match_reference() {
        let has_vbmi = std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vbmi");
        if !has_vbmi {
            return;
        }
        let input: Vec<u8> = (0..128).map(|i| (i * 53 + 11) as u8).collect();
        for (alphabet, pad_eng, nopad_eng) in [
            (
                Alphabet::Standard,
                &base64::engine::general_purpose::STANDARD,
                &base64::engine::general_purpose::STANDARD_NO_PAD,
            ),
            (
                Alphabet::UrlSafe,
                &base64::engine::general_purpose::URL_SAFE,
                &base64::engine::general_purpose::URL_SAFE_NO_PAD,
            ),
        ] {
            for len in 1..=48 {
                for (padding, eng) in [(true, pad_eng), (false, nopad_eng)] {
                    let expected = eng.encode(&input[..len]).into_bytes();
                    let mut buf = [MaybeUninit::new(0xa5u8); 80];
                    let n = unsafe {
                        encode_up_to_48(
                            &input[..len],
                            &mut buf[8..8 + expected.len()],
                            alphabet,
                            padding,
                        )
                    };
                    assert_eq!(n, expected.len());
                    let raw =
                        unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len()) };
                    assert_eq!(
                        &raw[8..8 + n],
                        expected.as_slice(),
                        "up_to_48 len={len} pad={padding}"
                    );
                    assert!(raw[..8].iter().all(|&b| b == 0xa5));
                    assert!(raw[8 + n..].iter().all(|&b| b == 0xa5));
                }
            }
            for &len in &[8usize, 12, 16, 24, 32, 48, 64, 96, 128] {
                let expected = pad_eng.encode(&input[..len]).into_bytes();
                let mut buf = vec![MaybeUninit::new(0xa5u8); expected.len() + 32];
                let n = unsafe {
                    match len {
                        8 => encode_8(&input[..8], &mut buf[16..16 + expected.len()], alphabet),
                        12 => encode_12(&input[..12], &mut buf[16..16 + expected.len()], alphabet),
                        16 => encode_16(&input[..16], &mut buf[16..16 + expected.len()], alphabet),
                        24 => encode_24(&input[..24], &mut buf[16..16 + expected.len()], alphabet),
                        32 => encode_32(&input[..32], &mut buf[16..16 + expected.len()], alphabet),
                        48 => encode_48(&input[..48], &mut buf[16..16 + expected.len()], alphabet),
                        64 => encode_64(&input[..64], &mut buf[16..16 + expected.len()], alphabet),
                        96 => encode_96(&input[..96], &mut buf[16..16 + expected.len()], alphabet),
                        128 => {
                            encode_128(&input[..128], &mut buf[16..16 + expected.len()], alphabet)
                        }
                        _ => unreachable!(),
                    }
                };
                assert_eq!(n, expected.len());
                let raw =
                    unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len()) };
                assert_eq!(
                    &raw[16..16 + n],
                    expected.as_slice(),
                    "short len={len} {alphabet:?}"
                );
                assert!(raw[..16].iter().all(|&b| b == 0xa5));
                assert!(raw[16 + n..].iter().all(|&b| b == 0xa5));
            }
        }
    }

    #[test]
    fn decode_and_validate_vbmi_and_bw_exhaustive_bytes_and_alignments() {
        let has_bw = std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl");
        if !has_bw {
            return;
        }
        let has_vbmi = std::is_x86_feature_detected!("avx512vbmi");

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

            // Roundtrip + canary + alignment classes across every regime crossover
            // (8/9 groups, 112/113 groups, 853/854 groups, 3413/3414 groups, 32768/32769 groups + Bézout NT)
            for &raw_len in &[
                192usize, 240, 384, 576, 768, 1536, 1728, 1920, 2112, 2304, 2496, 2688, 3072, 6144,
                21_504, 21_696, 36864, 163_776, 163_968, 655_296, 655_488, 6_291_456, 6_291_648,
            ] {
                let raw: Vec<u8> = (0..raw_len).map(|i| (i * 41 + 7) as u8).collect();
                let enc = eng.encode(&raw).into_bytes();
                assert!(enc.len().is_multiple_of(4));

                for streaming in [false, true] {
                    for &align in &[0usize, 1, 2, 3, 7, 15, 16, 29, 32, 48, 63] {
                        let mut buf = vec![MaybeUninit::new(0xa5u8); align + raw_len + 128];
                        let base = (64 - (buf.as_ptr() as usize % 64)) % 64 + align;
                        let n = unsafe {
                            decode_bw_any_with(
                                &enc,
                                &mut buf[base..base + raw_len],
                                alphabet,
                                streaming,
                            )
                        }
                        .unwrap();
                        assert_eq!(n, raw_len);
                        let got = unsafe {
                            std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len())
                        };
                        assert_eq!(
                            &got[base..base + raw_len],
                            raw.as_slice(),
                            "bw dec raw_len={raw_len} st={streaming} al={align}"
                        );
                        assert!(got[..base].iter().all(|&b| b == 0xa5));
                        assert!(got[base + raw_len..].iter().all(|&b| b == 0xa5));

                        if has_vbmi {
                            buf.fill(MaybeUninit::new(0x5au8));
                            let n = unsafe {
                                decode_vbmi_any_with(
                                    &enc,
                                    &mut buf[base..base + raw_len],
                                    alphabet,
                                    streaming,
                                )
                            }
                            .unwrap();
                            assert_eq!(n, raw_len);
                            let got = unsafe {
                                std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len())
                            };
                            assert_eq!(
                                &got[base..base + raw_len],
                                raw.as_slice(),
                                "vbmi dec raw_len={raw_len} st={streaming} al={align}"
                            );
                            assert!(got[..base].iter().all(|&b| b == 0x5a));
                            assert!(got[base + raw_len..].iter().all(|&b| b == 0x5a));
                        }
                    }
                }
            }

            // Exhaustive 0..=255 byte rejection across all 4 ZMM blocks (256B) + tail (64B)
            let base_in = vec![b'A'; 320];
            let mut out = vec![MaybeUninit::<u8>::uninit(); 240];
            for pos in [0usize, 1, 63, 64, 127, 128, 191, 192, 255, 256, 319] {
                for byte in 0..=255u8 {
                    let mut buf = base_in.clone();
                    buf[pos] = byte;
                    let bw_res = unsafe { decode_bw_any_with(&buf, &mut out, alphabet, false) };
                    if is_valid(byte) {
                        assert_eq!(bw_res, Ok(240), "bw valid byte={byte} pos={pos}");
                        if pos < 256 {
                            assert!(unsafe { validate_bw_bulk(&buf[..256], alphabet) });
                        }
                    } else {
                        assert_eq!(bw_res, Err(pos), "bw invalid byte={byte} pos={pos}");
                        if pos < 256 {
                            assert!(!unsafe { validate_bw_bulk(&buf[..256], alphabet) });
                        }
                    }
                    if has_vbmi {
                        let vbmi_res =
                            unsafe { decode_vbmi_any_with(&buf, &mut out, alphabet, false) };
                        let val_ok = unsafe { validate_vbmi_bulk(&buf, alphabet) };
                        if is_valid(byte) {
                            assert_eq!(vbmi_res, Ok(240), "vbmi valid byte={byte} pos={pos}");
                            assert!(val_ok, "vbmi validate valid byte={byte} pos={pos}");
                        } else {
                            assert_eq!(vbmi_res, Err(pos), "vbmi invalid byte={byte} pos={pos}");
                            assert!(!val_ok, "vbmi validate invalid byte={byte} pos={pos}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn vbmi_full_padded_tails_and_encode_masked_tails_exact_with_canaries() {
        let has_vbmi = std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vbmi");
        if !has_vbmi {
            return;
        }
        // Exhaustively sweep all 1..=47 byte remainder widths across:
        // - 0 groups (48..=96 raw)
        // - 1..2 groups interleaved contiguous (192..=260 raw)
        // - 12..13 groups crossover (2304..=2560 raw)
        let mut raw_lens: Vec<usize> = (48..=96).collect();
        raw_lens.extend(192..=260);
        raw_lens.extend(2304..=2560);
        for (alphabet, eng, nopad_eng) in [
            (
                Alphabet::Standard,
                &base64::engine::general_purpose::STANDARD,
                &base64::engine::general_purpose::STANDARD_NO_PAD,
            ),
            (
                Alphabet::UrlSafe,
                &base64::engine::general_purpose::URL_SAFE,
                &base64::engine::general_purpose::URL_SAFE_NO_PAD,
            ),
        ] {
            for &raw_len in &raw_lens {
                let raw: Vec<u8> = (0..raw_len).map(|i| (i * 67 + 23) as u8).collect();
                for (padding, e) in [(true, eng), (false, nopad_eng)] {
                    let expected = e.encode(&raw).into_bytes();
                    let mut ebuf = vec![MaybeUninit::new(0xa5u8); expected.len() + 128];
                    let written = unsafe {
                        encode_vbmi_asm(&raw, &mut ebuf[64..64 + expected.len()], alphabet, padding)
                    };
                    assert_eq!(written, expected.len());
                    let got = unsafe {
                        std::slice::from_raw_parts(ebuf.as_ptr().cast::<u8>(), ebuf.len())
                    };
                    assert_eq!(
                        &got[64..64 + expected.len()],
                        expected.as_slice(),
                        "enc tail raw_len={raw_len} pad={padding}"
                    );
                    assert!(got[..64].iter().all(|&b| b == 0xa5));
                    assert!(got[64 + expected.len()..].iter().all(|&b| b == 0xa5));
                }

                let enc = eng.encode(&raw).into_bytes();
                let pad_mode = if enc[enc.len() - 1] != b'=' {
                    0
                } else if enc[enc.len() - 2] != b'=' {
                    1
                } else {
                    2
                };
                let mut dbuf = vec![MaybeUninit::new(0x5au8); raw_len + 128];
                let n = unsafe {
                    decode_vbmi_full(&enc, &mut dbuf[64..64 + raw_len], alphabet, false, pad_mode)
                }
                .unwrap();
                assert_eq!(n, raw_len);
                let got =
                    unsafe { std::slice::from_raw_parts(dbuf.as_ptr().cast::<u8>(), dbuf.len()) };
                assert_eq!(
                    &got[64..64 + raw_len],
                    raw.as_slice(),
                    "dec tail raw_len={raw_len} pad_mode={pad_mode}"
                );
                assert!(got[..64].iter().all(|&b| b == 0x5a));
                assert!(got[64 + raw_len..].iter().all(|&b| b == 0x5a));

                // Non-zero trailing padding bits must return InvalidPadding.
                if pad_mode > 0 {
                    let mut bad_pad = enc.clone();
                    let idx = bad_pad.len() - pad_mode - 1;
                    // Flip bit 0 of the sextet before '=' (always a padding bit).
                    bad_pad[idx] = if bad_pad[idx] == b'B' { b'A' } else { b'B' };
                    // Ensure the flipped char actually has a non-zero trailing bit.
                    let val = match bad_pad[idx] {
                        b'A'..=b'Z' => bad_pad[idx] - b'A',
                        b'a'..=b'z' => bad_pad[idx] - b'a' + 26,
                        b'0'..=b'9' => bad_pad[idx] - b'0' + 52,
                        b'+' | b'-' => 62,
                        b'/' | b'_' => 63,
                        _ => unreachable!(),
                    };
                    let mask = if pad_mode == 2 { 0x0f } else { 0x03 };
                    if val & mask != 0 {
                        let res = unsafe {
                            decode_vbmi_full(
                                &bad_pad,
                                &mut dbuf[64..64 + raw_len],
                                alphabet,
                                false,
                                pad_mode,
                            )
                        };
                        assert_eq!(
                            res,
                            Err(crate::Error::InvalidPadding),
                            "bad trailing bits raw_len={raw_len} pad_mode={pad_mode}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn whitespace_vbmi2_and_first_special_match_scalar_exhaustively() {
        let has_bw = std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl");
        if !has_bw {
            return;
        }
        let has_vbmi2 =
            std::is_x86_feature_detected!("avx512vbmi2") && std::is_x86_feature_detected!("popcnt");

        let mut input = [0u8; 320];
        for len in [0usize, 1, 31, 63, 64, 65, 127, 128, 129, 192, 255, 320] {
            for byte in 0..=255u8 {
                for (i, b) in input[..len].iter_mut().enumerate() {
                    *b = if i % 11 == 0 { byte } else { b'A' };
                }
                for ws in [false, true] {
                    let expected = input[..len].iter().position(|&b| {
                        b == b'=' || (ws && matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
                    });
                    assert_eq!(
                        unsafe { first_special(&input[..len], ws) },
                        expected,
                        "first_special len={len} byte={byte} ws={ws}"
                    );
                }
                if has_vbmi2 {
                    for cap in [0usize, 1, 63, 64, 65, 128, 255, 320] {
                        let mut storage = [MaybeUninit::new(0xa5u8); 352];
                        let (consumed, written) = unsafe {
                            filter_whitespace_vbmi2(&input[..len], &mut storage[16..16 + cap])
                        };
                        let expected: Vec<u8> = input[..consumed]
                            .iter()
                            .copied()
                            .filter(|b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
                            .collect();
                        assert_eq!(consumed, len.min(cap));
                        assert_eq!(written, expected.len());
                        let bytes = unsafe {
                            std::slice::from_raw_parts(storage.as_ptr().cast::<u8>(), storage.len())
                        };
                        assert_eq!(&bytes[16..16 + written], expected.as_slice());
                        assert!(bytes[..16].iter().all(|&b| b == 0xa5));
                        assert!(bytes[16 + cap..].iter().all(|&b| b == 0xa5));
                    }
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn avx512_lab() {
        use std::hint::black_box;
        use std::time::Instant;

        let has_avx2 = std::is_x86_feature_detected!("avx2");
        let has_bw = std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl");
        let has_vbmi = has_bw && std::is_x86_feature_detected!("avx512vbmi");
        println!("CPU features: avx2={has_avx2} avx512bw={has_bw} avx512vbmi={has_vbmi}");
        if !has_avx2 || !has_bw {
            return;
        }

        let mode = std::env::var("LAB_MODE").unwrap_or_else(|_| "all".to_string());
        let run_avx2 = mode == "all" || mode == "avx2";
        let run_bw = mode == "all" || mode == "bw";
        let run_vbmi = (mode == "all" || mode == "vbmi") && has_vbmi;
        let sizes = [
            192usize, 384, 768, 1536, 4096, 16384, 65536, 262144, 1048576, 4194304,
        ];
        println!("op,size,avx2_gbps,bw_gbps,vbmi_gbps,bw_vs_avx2,vbmi_vs_avx2");
        for &size in &sizes {
            let aligned_raw = size / 192 * 192;
            let raw_len = aligned_raw.max(192);
            let enc_len = raw_len / 3 * 4;
            let raw: Vec<u8> = (0..raw_len).map(|i| (i * 73 + 19) as u8).collect();
            let enc = base64::engine::general_purpose::STANDARD
                .encode(&raw)
                .into_bytes();
            let mut out_enc = vec![MaybeUninit::<u8>::uninit(); enc_len + 128];
            let mut out_dec = vec![MaybeUninit::<u8>::uninit(); raw_len + 128];
            let enc_off = (64 - (out_enc.as_ptr() as usize % 64)) % 64;
            let dec_off = (64 - (out_dec.as_ptr() as usize % 64)) % 64;
            let iters = (16 * 1024 * 1024 / raw_len).clamp(8, 50_000);

            fn bench<F: FnMut()>(iters: usize, bytes: usize, mut f: F) -> f64 {
                let mut samples = Vec::with_capacity(7);
                for _ in 0..7 {
                    let t = Instant::now();
                    for _ in 0..iters {
                        f();
                    }
                    samples.push(t.elapsed().as_secs_f64() * 1e9 / iters as f64);
                }
                samples.sort_by(f64::total_cmp);
                bytes as f64 / samples[3]
            }

            let enc_avx2 = if run_avx2 {
                bench(iters, raw_len, || {
                    let dst = &mut out_enc[enc_off..enc_off + enc_len];
                    black_box(unsafe {
                        crate::avx2::encode_fast_asm(
                            black_box(&raw),
                            black_box(dst),
                            Alphabet::Standard,
                        )
                    });
                })
            } else {
                0.0
            };
            let enc_bw = if run_bw {
                bench(iters, raw_len, || {
                    let dst = &mut out_enc[enc_off..enc_off + enc_len];
                    black_box(unsafe {
                        encode_bw_asm(black_box(&raw), black_box(dst), Alphabet::Standard)
                    });
                })
            } else {
                0.0
            };
            let enc_vbmi = if run_vbmi {
                bench(iters, raw_len, || {
                    let dst = &mut out_enc[enc_off..enc_off + enc_len];
                    black_box(unsafe {
                        encode_vbmi_asm(black_box(&raw), black_box(dst), Alphabet::Standard, true)
                    });
                })
            } else {
                0.0
            };
            println!(
                "encode,{raw_len},{enc_avx2:.2},{enc_bw:.2},{enc_vbmi:.2},{:.3}x,{:.3}x",
                if enc_avx2 > 0.0 {
                    enc_bw / enc_avx2
                } else {
                    0.0
                },
                if enc_avx2 > 0.0 {
                    enc_vbmi / enc_avx2
                } else {
                    0.0
                }
            );

            let dec_avx2 = if run_avx2 {
                bench(iters, raw_len, || {
                    let dst = &mut out_dec[dec_off..dec_off + raw_len];
                    black_box(
                        unsafe {
                            crate::avx2::decode_with(
                                black_box(&enc),
                                black_box(dst),
                                Alphabet::Standard,
                                false,
                            )
                        }
                        .unwrap(),
                    );
                })
            } else {
                0.0
            };
            let dec_bw = if run_bw {
                bench(iters, raw_len, || {
                    let dst = &mut out_dec[dec_off..dec_off + raw_len];
                    black_box(
                        unsafe {
                            decode_bw_any_with(
                                black_box(&enc),
                                black_box(dst),
                                Alphabet::Standard,
                                false,
                            )
                        }
                        .unwrap(),
                    );
                })
            } else {
                0.0
            };
            let dec_vbmi = if run_vbmi {
                bench(iters, raw_len, || {
                    let dst = &mut out_dec[dec_off..dec_off + raw_len];
                    black_box(
                        unsafe {
                            decode_vbmi_any_with(
                                black_box(&enc),
                                black_box(dst),
                                Alphabet::Standard,
                                false,
                            )
                        }
                        .unwrap(),
                    );
                })
            } else {
                0.0
            };
            println!(
                "decode,{raw_len},{dec_avx2:.2},{dec_bw:.2},{dec_vbmi:.2},{:.3}x,{:.3}x",
                if dec_avx2 > 0.0 {
                    dec_bw / dec_avx2
                } else {
                    0.0
                },
                if dec_avx2 > 0.0 {
                    dec_vbmi / dec_avx2
                } else {
                    0.0
                }
            );
        }

        if std::is_x86_feature_detected!("avx512vbmi2")
            && std::is_x86_feature_detected!("popcnt")
            && (mode == "all" || mode == "vbmi")
        {
            println!("ws_density,size,avx2_gbps,vbmi2_gbps,speedup");
            for &(label, period) in &[("0pct", 0usize), ("1.5pct", 67), ("10pct", 10)] {
                for &size in &[4096usize, 65536] {
                    let input: Vec<u8> = (0..size)
                        .map(|i| {
                            if period != 0 && i % period == 0 {
                                b' '
                            } else {
                                b'A'
                            }
                        })
                        .collect();
                    let mut dst = vec![MaybeUninit::<u8>::uninit(); size + 64];
                    let iters = (16 * 1024 * 1024 / size).clamp(32, 50_000);
                    fn bench_ws<F: FnMut()>(iters: usize, bytes: usize, mut f: F) -> f64 {
                        let mut samples = Vec::with_capacity(7);
                        for _ in 0..7 {
                            let t = Instant::now();
                            for _ in 0..iters {
                                f();
                            }
                            samples.push(t.elapsed().as_secs_f64() * 1e9 / iters as f64);
                        }
                        samples.sort_by(f64::total_cmp);
                        bytes as f64 / samples[3]
                    }
                    let avx2_g = bench_ws(iters, size, || {
                        black_box(unsafe {
                            crate::avx2::filter_whitespace(
                                black_box(&input),
                                black_box(&mut dst[..size]),
                            )
                        });
                    });
                    let vbmi2_g = bench_ws(iters, size, || {
                        black_box(unsafe {
                            filter_whitespace_vbmi2(black_box(&input), black_box(&mut dst[..size]))
                        });
                    });
                    println!(
                        "{label},{size},{avx2_g:.2},{vbmi2_g:.2},{:.3}x",
                        vbmi2_g / avx2_g
                    );
                }
            }
        }
    }
}
