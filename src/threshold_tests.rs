//! Regression tests for CPU-feature fallbacks, exact-length short encoders,
//! and aligned/unaligned non-temporal streaming encode/decode paths.

#[cfg(target_arch = "x86_64")]
use crate::Alphabet;

/// Exercise the no-BMI2 fallback on a CPU that supports BMI2. The override is
/// thread-local so parallel tests are unaffected.
#[test]
#[cfg(target_arch = "x86_64")]
fn bmi2_fallback_short_paths() {
    use base64::Engine as _;

    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            crate::cpu::FORCE_NO_BMI2.with(|forced| forced.set(false));
        }
    }
    crate::cpu::FORCE_NO_BMI2.with(|forced| forced.set(true));
    let _reset = Reset;

    for (alphabet, reference) in [
        (
            Alphabet::Standard,
            &base64::engine::general_purpose::STANDARD,
        ),
        (
            Alphabet::UrlSafe,
            &base64::engine::general_purpose::URL_SAFE,
        ),
    ] {
        let codec = crate::Codec {
            alphabet,
            padding: true,
            ignore_whitespace: false,
        };
        for &payload in &[8usize, 12, 16, 24, 32, 48, 64, 96, 128, 8192, 16384] {
            let raw: Vec<u8> = (0..payload).map(|i| (i * 29 + 7) as u8).collect();
            let encoded = reference.encode(&raw).into_bytes();
            let mut output = vec![0u8; payload];
            let written = codec.decode(&encoded, &mut output).unwrap();
            assert_eq!(written, payload);
            assert_eq!(output, raw, "fallback mismatch for {alphabet:?} {payload}");
            let mut bad = encoded.clone();
            bad[0] = b'!';
            assert!(codec.decode(&bad, &mut output).is_err());
        }
    }
}

/// Exercise the no-AVX2 scalar fallback on a CPU that supports AVX2. The
/// override is thread-local so parallel tests are unaffected.
#[test]
#[cfg(target_arch = "x86_64")]
fn no_avx2_fallback_paths() {
    use base64::Engine as _;

    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            crate::cpu::FORCE_NO_AVX2.with(|forced| forced.set(false));
        }
    }
    crate::cpu::FORCE_NO_AVX2.with(|forced| forced.set(true));
    let _reset = Reset;

    assert!(!crate::cpu::avx2_available());
    for (alphabet, padding, reference) in [
        (
            Alphabet::Standard,
            true,
            &base64::engine::general_purpose::STANDARD,
        ),
        (
            Alphabet::Standard,
            false,
            &base64::engine::general_purpose::STANDARD_NO_PAD,
        ),
        (
            Alphabet::UrlSafe,
            true,
            &base64::engine::general_purpose::URL_SAFE,
        ),
        (
            Alphabet::UrlSafe,
            false,
            &base64::engine::general_purpose::URL_SAFE_NO_PAD,
        ),
    ] {
        for ignore_whitespace in [false, true] {
            let codec = crate::Codec {
                alphabet,
                padding,
                ignore_whitespace,
            };
            for &payload in &[0usize, 1, 2, 3, 8, 12, 16, 24, 32, 48, 64, 128, 4097] {
                let raw: Vec<u8> = (0..payload).map(|i| (i * 29 + 7) as u8).collect();
                let expected = reference.encode(&raw);
                let encoded = codec.encode_to_string(&raw).unwrap();
                assert_eq!(encoded, expected, "encode mismatch for {codec:?} {payload}");

                let mut wire = encoded.as_bytes().to_vec();
                if ignore_whitespace && !wire.is_empty() {
                    let mid = wire.len() / 2;
                    wire.splice(mid..mid, *b" \r\n\t");
                }
                let decoded = codec.decode_to_vec(&wire).unwrap();
                assert_eq!(decoded, raw, "decode mismatch for {codec:?} {payload}");

                let mut stream = crate::Decoder::new(codec);
                let mut stream_out = Vec::new();
                let split = wire.len() / 2;
                stream.feed(&wire[..split], &mut stream_out).unwrap();
                stream.feed(&wire[split..], &mut stream_out).unwrap();
                stream.finish(&mut stream_out).unwrap();
                assert_eq!(stream_out, raw, "stream mismatch for {codec:?} {payload}");
            }
        }
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn streaming_encode_matches_reference() {
    use base64::Engine as _;

    if !crate::cpu::avx2_available() {
        return;
    }
    let floor = crate::cpu::stream_floor();
    if floor == usize::MAX || floor > 32 * 1024 * 1024 {
        return;
    }
    let size = floor + 4096 + 7;
    let input: Vec<u8> = (0..size).map(|i| (i * 73 + 19) as u8).collect();
    let url_codec = crate::Codec {
        alphabet: Alphabet::UrlSafe,
        padding: true,
        ignore_whitespace: false,
    };
    let cases = [
        (
            crate::STANDARD,
            base64::engine::general_purpose::STANDARD.encode(&input),
        ),
        (
            url_codec,
            base64::engine::general_purpose::URL_SAFE.encode(&input),
        ),
    ];
    let cap = crate::STANDARD.encoded_len(size).unwrap();
    let mut storage = vec![0u8; cap + 65];
    for (codec, expected) in cases {
        for offset in [0usize, 1] {
            let start = (64 - storage.as_ptr() as usize % 64) % 64 + offset;
            let output = &mut storage[start..start + cap];
            let n = codec.encode(&input, output).unwrap();
            assert_eq!(n, cap);
            assert_eq!(&output[..n], expected.as_bytes());
        }
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn encode_16_matches_reference() {
    use base64::Engine as _;

    if !crate::cpu::avx2_available() {
        return;
    }
    let url = crate::Codec {
        alphabet: Alphabet::UrlSafe,
        padding: true,
        ignore_whitespace: false,
    };
    let unpadded = crate::Codec {
        alphabet: Alphabet::Standard,
        padding: false,
        ignore_whitespace: false,
    };
    for &size in &[8usize, 16, 32] {
        let input: Vec<u8> = (0..size).map(|i| (i * 73 + 19) as u8).collect();
        for (codec, expected) in [
            (
                crate::STANDARD,
                base64::engine::general_purpose::STANDARD.encode(&input),
            ),
            (
                url,
                base64::engine::general_purpose::URL_SAFE.encode(&input),
            ),
            (
                unpadded,
                base64::engine::general_purpose::STANDARD_NO_PAD.encode(&input),
            ),
        ] {
            let cap = codec.encoded_len(input.len()).unwrap();
            let mut output = vec![0u8; cap];
            let n = codec.encode(&input, &mut output).unwrap();
            assert_eq!(n, cap);
            assert_eq!(&output[..n], expected.as_bytes(), "size={size}");
        }
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn encode_streaming_api_matches_reference() {
    use base64::Engine as _;

    if !crate::cpu::avx2_available() {
        return;
    }
    let url_codec = crate::Codec {
        alphabet: Alphabet::UrlSafe,
        padding: true,
        ignore_whitespace: false,
    };
    for &size in &[4096usize, 64 * 1024, 1024 * 1024] {
        let input: Vec<u8> = (0..size).map(|i| (i * 73 + 19) as u8).collect();
        let cases = [
            (
                crate::STANDARD,
                base64::engine::general_purpose::STANDARD.encode(&input),
            ),
            (
                url_codec,
                base64::engine::general_purpose::URL_SAFE.encode(&input),
            ),
        ];
        let cap = crate::STANDARD.encoded_len(size).unwrap();
        let mut storage = vec![0u8; cap + 65];
        for (codec, expected) in cases {
            for offset in [0usize, 1] {
                let start = (64 - storage.as_ptr() as usize % 64) % 64 + offset;
                let output = &mut storage[start..start + cap];
                let n = codec.encode_streaming(&input, output).unwrap();
                assert_eq!(n, cap, "size={size} offset={offset}");
                assert_eq!(
                    &output[..n],
                    expected.as_bytes(),
                    "size={size} offset={offset}"
                );
            }
        }
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn decode_streaming_api_matches_reference() {
    use base64::Engine as _;

    if !crate::cpu::avx2_available() {
        return;
    }
    let url_codec = crate::Codec {
        alphabet: Alphabet::UrlSafe,
        padding: true,
        ignore_whitespace: false,
    };
    for &size in &[4096usize, 8192, 65536, 65537] {
        let raw: Vec<u8> = (0..size).map(|i| (i * 73 + 19) as u8).collect();
        let cases = [
            (
                crate::STANDARD,
                base64::engine::general_purpose::STANDARD
                    .encode(&raw)
                    .into_bytes(),
            ),
            (
                url_codec,
                base64::engine::general_purpose::URL_SAFE
                    .encode(&raw)
                    .into_bytes(),
            ),
        ];
        let mut storage = vec![0xa5u8; size + 66];
        for (codec, encoded) in cases {
            for offset in [0usize, 1] {
                let start = (64 - storage.as_ptr() as usize % 64) % 64 + offset;
                storage[start + size] = 0xa5;
                let output = &mut storage[start..start + size];
                let n = codec.decode_streaming(&encoded, output).unwrap();
                assert_eq!(n, size, "size={size} offset={offset}");
                assert_eq!(&output[..n], raw.as_slice(), "size={size} offset={offset}");
                assert_eq!(
                    storage[start + size],
                    0xa5,
                    "canary overwritten size={size} offset={offset}"
                );
            }
        }
    }
}

/// Exercise every supported x86-64 SIMD tier (`Scalar`, `Avx2`, `Avx512Bw`,
/// `Avx512Vbmi`, `Avx512Vbmi2`) through the full public API and verify bit-exact
/// output, canary safety, whitespace/MIME/PEM handling, and identical errors.
#[test]
#[cfg(target_arch = "x86_64")]
fn all_simd_tiers_match_scalar_public_api() {
    use crate::cpu::{FORCE_MAX_SIMD, X86Simd, x86_simd};
    use base64::Engine as _;

    struct ResetCap;
    impl Drop for ResetCap {
        fn drop(&mut self) {
            FORCE_MAX_SIMD.with(|c| c.set(u8::MAX));
        }
    }
    let _guard = ResetCap;

    let native = x86_simd();
    let tiers: Vec<X86Simd> = [
        X86Simd::Scalar,
        X86Simd::Avx2,
        X86Simd::Avx512Bw,
        X86Simd::Avx512Vbmi,
        X86Simd::Avx512Vbmi2,
    ]
    .into_iter()
    .filter(|&t| t <= native)
    .collect();

    let sizes = [
        0usize, 1, 2, 3, 8, 12, 16, 24, 32, 47, 48, 49, 64, 96, 128, 191, 192, 193, 207, 208, 209,
        256, 383, 384, 511, 512, 513, 575, 576, 577, 768, 1536, 4096, 8192, 49151, 49152, 49153,
        65536, 65537,
    ];
    let max_size = *sizes.last().unwrap();
    let master_raw: Vec<u8> = (0..max_size).map(|i| (i * 73 + 19) as u8).collect();

    for &tier in &tiers {
        FORCE_MAX_SIMD.with(|c| c.set(tier as u8));
        assert_eq!(x86_simd(), tier);

        for (alphabet, padding, reference) in [
            (
                Alphabet::Standard,
                true,
                &base64::engine::general_purpose::STANDARD,
            ),
            (
                Alphabet::Standard,
                false,
                &base64::engine::general_purpose::STANDARD_NO_PAD,
            ),
            (
                Alphabet::UrlSafe,
                true,
                &base64::engine::general_purpose::URL_SAFE,
            ),
            (
                Alphabet::UrlSafe,
                false,
                &base64::engine::general_purpose::URL_SAFE_NO_PAD,
            ),
        ] {
            let strict = crate::Codec {
                alphabet,
                padding,
                ignore_whitespace: false,
            };
            let ws_codec = crate::Codec {
                ignore_whitespace: true,
                ..strict
            };

            for &size in &sizes {
                let raw = &master_raw[..size];
                let expected_enc = reference.encode(raw).into_bytes();
                let enc_len = expected_enc.len();

                // Cached encode + validate + cached decode
                let mut enc_buf = vec![0xa5u8; enc_len + 128];
                let e_base = (64 - enc_buf.as_ptr() as usize % 64) % 64;
                let written = strict
                    .encode(raw, &mut enc_buf[e_base..e_base + enc_len])
                    .unwrap();
                assert_eq!(written, enc_len, "tier={tier:?} encode len size={size}");
                assert_eq!(
                    &enc_buf[e_base..e_base + enc_len],
                    expected_enc.as_slice(),
                    "tier={tier:?} encode data {strict:?} size={size}"
                );
                assert!(enc_buf[..e_base].iter().all(|&b| b == 0xa5));
                assert!(enc_buf[e_base + enc_len..].iter().all(|&b| b == 0xa5));

                assert_eq!(
                    strict.validate(&expected_enc),
                    Ok(size),
                    "tier={tier:?} validate {strict:?} size={size}"
                );

                let mut dec_buf = vec![0x5au8; size + 128];
                let d_base = (64 - dec_buf.as_ptr() as usize % 64) % 64;
                let dec_n = strict
                    .decode(&expected_enc, &mut dec_buf[d_base..d_base + size])
                    .unwrap();
                assert_eq!(dec_n, size, "tier={tier:?} decode len size={size}");
                assert_eq!(
                    &dec_buf[d_base..d_base + size],
                    raw,
                    "tier={tier:?} decode data {strict:?} size={size}"
                );
                assert!(dec_buf[..d_base].iter().all(|&b| b == 0x5a));
                assert!(dec_buf[d_base + size..].iter().all(|&b| b == 0x5a));
                assert_eq!(
                    strict.decode_to_vec(&expected_enc).unwrap(),
                    raw,
                    "tier={tier:?} decode_to_vec {strict:?} size={size}"
                );

                // Streaming encode + streaming decode across all 16B alignment classes + unaligned
                if size >= 4096 {
                    for &align in &[0usize, 1, 16, 32, 48] {
                        let mut s_enc = vec![0xa5u8; align + enc_len + 128];
                        let sb = (64 - s_enc.as_ptr() as usize % 64) % 64 + align;
                        let n = strict
                            .encode_streaming(raw, &mut s_enc[sb..sb + enc_len])
                            .unwrap();
                        assert_eq!(n, enc_len);
                        assert_eq!(&s_enc[sb..sb + enc_len], expected_enc.as_slice());
                        assert!(s_enc[..sb].iter().all(|&b| b == 0xa5));
                        assert!(s_enc[sb + enc_len..].iter().all(|&b| b == 0xa5));

                        let mut s_dec = vec![0x5au8; align + size + 128];
                        let db = (64 - s_dec.as_ptr() as usize % 64) % 64 + align;
                        let n = strict
                            .decode_streaming(&expected_enc, &mut s_dec[db..db + size])
                            .unwrap();
                        assert_eq!(n, size);
                        assert_eq!(&s_dec[db..db + size], raw);
                        assert!(s_dec[..db].iter().all(|&b| b == 0x5a));
                        assert!(s_dec[db + size..].iter().all(|&b| b == 0x5a));
                    }
                }
            }

            // MIME-76, PEM-64, and irregular dense whitespace + streaming Decoder
            let ws_raw = &master_raw[..4097];
            let ws_enc = reference.encode(ws_raw).into_bytes();
            for (line_len, eol) in [
                (76usize, &b"\r\n"[..]),
                (76, &b"\n"[..]),
                (64, &b"\r\n"[..]),
                (64, &b"\n"[..]),
            ] {
                let mut wrapped = Vec::with_capacity(ws_enc.len() + 256);
                for chunk in ws_enc.chunks(line_len) {
                    wrapped.extend_from_slice(chunk);
                    wrapped.extend_from_slice(eol);
                }
                let got = ws_codec.decode_to_vec(&wrapped).unwrap();
                assert_eq!(got, ws_raw, "tier={tier:?} wrapped {line_len} {strict:?}");
            }
            let mut irregular = Vec::with_capacity(ws_enc.len() + 512);
            for (i, &b) in ws_enc.iter().enumerate() {
                if i % 13 == 0 {
                    irregular.push(b' ');
                }
                if i % 29 == 0 {
                    irregular.extend_from_slice(b"\t\r\n");
                }
                irregular.push(b);
            }
            assert_eq!(
                ws_codec.decode_to_vec(&irregular).unwrap(),
                ws_raw,
                "tier={tier:?} irregular ws {strict:?}"
            );
            for &chunk_sz in &[1usize, 3, 63, 64, 65, 127, 277] {
                let mut dec = crate::Decoder::new(ws_codec);
                let mut stream_out = Vec::new();
                for chunk in irregular.chunks(chunk_sz) {
                    dec.feed(chunk, &mut stream_out).unwrap();
                }
                dec.finish(&mut stream_out).unwrap();
                assert_eq!(
                    stream_out, ws_raw,
                    "tier={tier:?} Decoder chunk={chunk_sz} {strict:?}"
                );
            }
            // Cross-chunk split padding & boundary error parity against Scalar
            if padding {
                for &bad_pos in &[62usize, 63, 64, 65, 511, 512, irregular.len() - 2] {
                    if matches!(irregular[bad_pos], b' ' | b'\t' | b'\r' | b'\n' | b'=') {
                        continue;
                    }
                    let mut bad_ws = irregular.clone();
                    bad_ws[bad_pos] = b'!';
                    let run_stream = |tier_cap: X86Simd| -> Result<(), crate::Error> {
                        FORCE_MAX_SIMD.with(|c| c.set(tier_cap as u8));
                        let mut dec = crate::Decoder::new(ws_codec);
                        let mut out = Vec::new();
                        for chunk in bad_ws.chunks(65) {
                            dec.feed(chunk, &mut out)?;
                        }
                        dec.finish(&mut out)
                    };
                    let expected_err = run_stream(X86Simd::Scalar);
                    let got_err = run_stream(tier);
                    assert_eq!(
                        got_err, expected_err,
                        "tier={tier:?} Decoder err mismatch bad_pos={bad_pos}"
                    );
                }
            }

            // Error parity against Scalar at multiple offsets & error classes
            let base = reference.encode(&master_raw[..4096]).into_bytes();
            let bad_bytes: &[u8] = match alphabet {
                Alphabet::Standard => &[0x00, b'!', b'-', b'_', b'=', 0x7f, 0x80, 0xff],
                Alphabet::UrlSafe => &[0x00, b'!', b'+', b'/', b'=', 0x7f, 0x80, 0xff],
            };
            for &pos in &[0usize, 17, 63, 64, 255, 512, 4095, base.len() - 5] {
                for &bad_b in bad_bytes {
                    let mut corrupted = base.clone();
                    corrupted[pos] = bad_b;
                    FORCE_MAX_SIMD.with(|c| c.set(X86Simd::Scalar as u8));
                    let exp_val = strict.validate(&corrupted);
                    let exp_dec = strict.decode_to_vec(&corrupted);
                    FORCE_MAX_SIMD.with(|c| c.set(tier as u8));
                    assert_eq!(
                        strict.validate(&corrupted),
                        exp_val,
                        "tier={tier:?} validate err mismatch pos={pos} byte={bad_b:#x}"
                    );
                    assert_eq!(
                        strict.decode_to_vec(&corrupted),
                        exp_dec,
                        "tier={tier:?} decode err mismatch pos={pos} byte={bad_b:#x}"
                    );
                }
            }

            // Malformed `len % 4 == 1` inputs with invalid byte must match Scalar on every tier.
            for &bad_len in &[5usize, 33, 65, 513] {
                let mut malformed = vec![b'A'; bad_len];
                malformed[1] = b'!';
                FORCE_MAX_SIMD.with(|c| c.set(X86Simd::Scalar as u8));
                let exp_dec = strict.decode_to_vec(&malformed);
                FORCE_MAX_SIMD.with(|c| c.set(tier as u8));
                assert_eq!(
                    strict.decode_to_vec(&malformed),
                    exp_dec,
                    "tier={tier:?} len%4==1 err mismatch len={bad_len}"
                );
            }
        }
    }
}
