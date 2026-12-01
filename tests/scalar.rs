use base64::Engine;
use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD};
use yolow64::{Alphabet, Codec, Error};

#[test]
fn differential_and_roundtrip() {
    let mut state = 0x8251_8719_a11c_e52du64;
    let sizes = [
        0, 1, 2, 3, 4, 7, 63, 64, 65, 255, 1024, 4096, 65536, 1048576,
    ];
    for size in sizes {
        let mut input = vec![0; size];
        for b in &mut input {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *b = state as u8;
        }
        for (alphabet, padding, reference) in [
            (Alphabet::Standard, true, &STANDARD),
            (Alphabet::Standard, false, &STANDARD_NO_PAD),
            (Alphabet::UrlSafe, true, &URL_SAFE),
            (Alphabet::UrlSafe, false, &URL_SAFE_NO_PAD),
        ] {
            let codec = Codec {
                alphabet,
                padding,
                ignore_whitespace: false,
            };
            let encoded = codec.encode_to_string(&input).unwrap();
            assert_eq!(encoded, reference.encode(&input));
            assert_eq!(codec.validate(encoded.as_bytes()), Ok(size));
            assert_eq!(codec.decode_to_vec(encoded.as_bytes()).unwrap(), input);
        }
    }
}

#[test]
fn encode_large_constant_length_and_unroll_boundaries() {
    // Exercise the previously broken constant-length AVX2 tail as well as
    // the transition between the four- and eight-block loops.
    let input: Vec<u8> = (0..(1 << 20)).map(|i| (i * 73 + 19) as u8).collect();
    let fixed = yolow64::STANDARD.encode_to_string(&input).unwrap();
    assert_eq!(fixed, STANDARD.encode(&input));
    for size in (131_072 - 24)..=(131_072 + 24) {
        for (codec, reference) in [
            (yolow64::STANDARD, &STANDARD),
            (
                Codec {
                    alphabet: Alphabet::UrlSafe,
                    padding: false,
                    ignore_whitespace: false,
                },
                &URL_SAFE_NO_PAD,
            ),
        ] {
            let expected = reference.encode(&input[..size]);
            let mut output = vec![0xa5; expected.len() + 16];
            let written = codec
                .encode(&input[..size], &mut output[..expected.len()])
                .unwrap();
            assert_eq!(&output[..written], expected.as_bytes(), "size {size}");
            assert!(output[written..].iter().all(|&b| b == 0xa5));
        }
    }
}

#[test]
fn random_lengths_and_all_small_boundaries() {
    let mut state = 0x31ba_ab19_c0de_7351u64;
    let mut bytes = vec![0; 1 << 20];
    for byte in &mut bytes {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *byte = state as u8;
    }
    for size in (0..4096).chain((0..128).map(|i| ((i * 8111 + 19) % (1 << 20)) as usize)) {
        for (alphabet, padding, reference) in [
            (Alphabet::Standard, true, &STANDARD),
            (Alphabet::Standard, false, &STANDARD_NO_PAD),
            (Alphabet::UrlSafe, true, &URL_SAFE),
            (Alphabet::UrlSafe, false, &URL_SAFE_NO_PAD),
        ] {
            let codec = Codec {
                alphabet,
                padding,
                ignore_whitespace: false,
            };
            let encoded = codec.encode_to_string(&bytes[..size]).unwrap();
            assert_eq!(encoded, reference.encode(&bytes[..size]));
            assert_eq!(
                codec.decode_to_vec(encoded.as_bytes()).unwrap(),
                &bytes[..size]
            );
        }
    }
}

#[test]
fn invalid_byte_offsets_survive_simd_tails() {
    for size in [
        1, 2, 3, 8, 12, 16, 23, 24, 25, 31, 32, 33, 47, 48, 49, 64, 95, 96, 97, 127, 128, 191, 192,
        255, 256, 383, 384, 511, 512, 767, 768, 1023, 1024, 1535, 1536, 2047, 2048, 3071, 3072,
        4096, 8192, 16384,
    ] {
        let input: Vec<u8> = (0..size).map(|i| (i * 29 + 7) as u8).collect();
        let encoded = STANDARD.encode(&input).into_bytes();
        for position in (0..encoded.len()).step_by(7) {
            if encoded[position] == b'=' {
                continue;
            }
            let mut changed = encoded.clone();
            changed[position] = b'!';
            let mut output = vec![0u8; size + 8];
            let err = yolow64::STANDARD.decode(&changed, &mut output).unwrap_err();
            assert_eq!(
                err,
                Error::InvalidByte {
                    byte: b'!',
                    offset: position,
                },
                "size={size} position={position}"
            );
        }
    }
}

#[test]
fn whitespace_padding_and_invalid_inputs() {
    let codec = Codec {
        ignore_whitespace: true,
        ..yolow64::STANDARD
    };
    assert_eq!(codec.decode_to_vec(b" aG\tVs\nbG8= ").unwrap(), b"hello");
    assert!(codec.decode_to_vec(b"aG!sbG8=").is_err());
    assert!(codec.decode_to_vec(b"aGk").is_err());
    assert!(codec.decode_to_vec(b"aGk===").is_err());
    assert!(codec.decode_to_vec(b"aGl=").is_err());
    assert!(matches!(
        codec.decode(b"aGk=", &mut [0]),
        Err(Error::OutputTooSmall)
    ));
    assert_eq!(
        yolow64::encode_data_url("image/png", b"hi").unwrap(),
        "data:image/png;base64,aGk="
    );
}

#[test]
fn streaming_all_split_positions() {
    for (alphabet, padding) in [
        (Alphabet::Standard, true),
        (Alphabet::Standard, false),
        (Alphabet::UrlSafe, true),
        (Alphabet::UrlSafe, false),
    ] {
        let codec = Codec {
            alphabet,
            padding,
            ignore_whitespace: true,
        };
        for length in 0..128 {
            let data: Vec<u8> = (0..length).map(|i| (i * 37) as u8).collect();
            let encoded = codec.encode_to_string(&data).unwrap();
            for split in 0..=encoded.len() {
                let mut decoder = yolow64::Decoder::new(codec);
                let mut out = Vec::new();
                decoder
                    .feed(&encoded.as_bytes()[..split], &mut out)
                    .unwrap();
                decoder.feed(b" \r\n", &mut out).unwrap();
                decoder
                    .feed(&encoded.as_bytes()[split..], &mut out)
                    .unwrap();
                decoder.finish(&mut out).unwrap();
                assert_eq!(out, data);
            }
        }
    }
}

#[test]
fn mutations_match_reference_acceptance_and_output() {
    let mut state = 0xd35f_5c91_0138_4a62u64;
    for size in 0..512 {
        let mut input = vec![0u8; size];
        for b in &mut input {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *b = state as u8;
        }
        let original = STANDARD.encode(&input).into_bytes();
        for i in 0..original.len().min(64) {
            for replacement in [0, b'!', b'=', b'/', b'A', 255] {
                let mut changed = original.clone();
                changed[i] = replacement;
                let expected = STANDARD.decode(&changed);
                let actual = yolow64::STANDARD.decode_to_vec(&changed);
                assert_eq!(actual.is_ok(), expected.is_ok(), "{changed:?}");
                if let (Ok(actual), Ok(expected)) = (actual, expected) {
                    assert_eq!(actual, expected);
                }
            }
        }
    }
}

#[test]
fn vector_boundaries_reject_every_non_alphabet_byte() {
    for size in [47, 48, 49, 71, 72, 73, 95, 96, 97, 192] {
        let input: Vec<u8> = (0..size).map(|i| (i * 41 + 23) as u8).collect();
        let original = STANDARD.encode(&input).into_bytes();
        for position in 0..original.len() {
            for byte in 0u8..=255 {
                let mut changed = original.clone();
                changed[position] = byte;
                let expected = STANDARD.decode(&changed);
                let mut out = vec![0; changed.len()];
                let actual = yolow64::STANDARD.decode(&changed, &mut out);
                assert_eq!(
                    actual.is_ok(),
                    expected.is_ok(),
                    "size={size} position={position} byte={byte}"
                );
                if let (Ok(len), Ok(expected)) = (actual, expected) {
                    assert_eq!(&out[..len], expected);
                }
            }
        }
    }
}

#[test]
fn whitespace_at_every_position_of_large_inputs() {
    let codec = Codec {
        ignore_whitespace: true,
        ..yolow64::STANDARD
    };
    for size in [48, 49, 95, 96, 97, 255] {
        let input: Vec<u8> = (0..size).map(|i| (i * 53) as u8).collect();
        let encoded = STANDARD.encode(&input).into_bytes();
        for position in 0..=encoded.len() {
            let mut modified = encoded.clone();
            modified.splice(position..position, *b" \r\n\t");
            assert_eq!(codec.decode_to_vec(&modified).unwrap(), input);
            let mut output = vec![0u8; size];
            assert_eq!(codec.decode(&modified, &mut output), Ok(size));
            assert_eq!(output, input);
        }
    }
}

#[test]
fn whitespace_across_staging_boundaries() {
    let codec = Codec {
        ignore_whitespace: true,
        ..yolow64::STANDARD
    };
    for size in [3068, 3069, 3070, 3071, 3072, 3073, 8192, 16384, 1048576] {
        let input: Vec<u8> = (0..size).map(|i| (i * 37 + 13) as u8).collect();
        let encoded = STANDARD.encode(&input);
        let mut wire = Vec::new();
        for chunk in encoded.as_bytes().chunks(76) {
            wire.extend_from_slice(chunk);
            wire.extend_from_slice(b"\r\n");
        }
        let mut decoded = vec![0; size];
        assert_eq!(codec.decode(&wire, &mut decoded), Ok(size));
        assert_eq!(decoded, input);
        for position in [0, wire.len() / 2, wire.len() - 1] {
            let mut bad = wire.clone();
            bad[position] = b'!';
            assert!(codec.decode(&bad, &mut decoded).is_err());
        }
        if size != 0 {
            assert!(matches!(
                codec.decode(&wire, &mut decoded[..size - 1]),
                Err(Error::OutputTooSmall)
            ));
        }
    }
}

#[test]
fn whitespace_simd_errors_and_dense_boundaries() {
    for (alphabet, padding, reference) in [
        (Alphabet::Standard, true, &STANDARD),
        (Alphabet::Standard, false, &STANDARD_NO_PAD),
        (Alphabet::UrlSafe, true, &URL_SAFE),
        (Alphabet::UrlSafe, false, &URL_SAFE_NO_PAD),
    ] {
        let codec = Codec {
            alphabet,
            padding,
            ignore_whitespace: true,
        };
        let input: Vec<u8> = (0..8193).map(|i| (i * 61 + 7) as u8).collect();
        let encoded = reference.encode(&input);
        let mut wire = Vec::new();
        for (i, &byte) in encoded.as_bytes().iter().enumerate() {
            if i % 3 == 0 {
                wire.extend_from_slice(b" \t\r\n");
            }
            wire.push(byte);
        }
        let mut output = vec![0; input.len()];
        assert_eq!(codec.decode(&wire, &mut output), Ok(input.len()));
        assert_eq!(output, input);
        assert_eq!(
            codec.decode(&wire, &mut output[..input.len() - 1]),
            Err(Error::OutputTooSmall)
        );
        for position in [0, 31, 32, 255, 256, 4094, 4095, 4096, wire.len() - 1] {
            let mut invalid = wire.clone();
            invalid[position] = b'!';
            assert_eq!(
                codec.decode(&invalid, &mut output),
                Err(Error::InvalidByte {
                    byte: b'!',
                    offset: position
                })
            );
        }
    }
}

#[test]
fn whitespace_short_and_vector_thresholds() {
    let codec = Codec {
        ignore_whitespace: true,
        ..yolow64::STANDARD
    };
    let input: Vec<u8> = (0..1024).map(|i| (i * 31 + 9) as u8).collect();
    for size in [
        0, 1, 16, 23, 24, 44, 45, 46, 47, 48, 49, 189, 190, 191, 192, 380, 381, 382, 383, 384, 385,
    ] {
        let encoded = STANDARD.encode(&input[..size]);
        for whitespace in [&b""[..], &b"\r\n"[..], &b" \t\r\n"[..]] {
            let mut wire = encoded.as_bytes().to_vec();
            wire.extend_from_slice(whitespace);
            assert_eq!(codec.decode_to_vec(&wire).unwrap(), &input[..size]);
            if !wire.is_empty() {
                let offset = wire.len() / 2;
                wire[offset] = 0x0b; // Vertical tab is not accepted whitespace.
                assert_eq!(
                    codec.decode_to_vec(&wire).map(|_| ()),
                    codec.validate(&wire).map(|_| ())
                );
            }
        }
    }
}

#[test]
fn standard_error_text_matches_existing_crate() {
    for a in 0u8..=255 {
        for b in 0u8..=255 {
            for sample in [
                &[a][..],
                &[a, b][..],
                &[a, b, b'='][..],
                &[b'A', a, b, b'='][..],
            ] {
                let expected = STANDARD.decode(sample).map_err(|e| e.to_string());
                let actual = yolow64::decode_standard_compat(sample);
                assert_eq!(actual, expected, "input={sample:?}");
            }
        }
    }
    let mut state = 42u64;
    for size in 0..256 {
        let data: Vec<u8> = (0..size).map(|i| (i * 73) as u8).collect();
        let original = STANDARD.encode(data).into_bytes();
        for _ in 0..100 {
            let mut changed = original.clone();
            if !changed.is_empty() {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let index = state as usize % changed.len();
                changed[index] = (state >> 24) as u8;
            }
            assert_eq!(
                yolow64::decode_standard_compat(&changed),
                STANDARD.decode(&changed).map_err(|e| e.to_string()),
                "input={changed:?}"
            );
        }
    }
}

#[test]
fn encode_to_writer_matches_encode() {
    let sizes = [
        0usize,
        1,
        2,
        3,
        47 * 1024,
        48 * 1024 - 1,
        48 * 1024,
        48 * 1024 + 1,
        48 * 1024 + 2,
        1024 * 1024,
        1024 * 1024 + 2,
    ];
    for (alphabet, padding) in [
        (Alphabet::Standard, true),
        (Alphabet::Standard, false),
        (Alphabet::UrlSafe, true),
        (Alphabet::UrlSafe, false),
    ] {
        let codec = Codec {
            alphabet,
            padding,
            ignore_whitespace: false,
        };
        for &size in &sizes {
            let input: Vec<u8> = (0..size).map(|i| (i * 73 + 19) as u8).collect();
            let expected_len = codec.encoded_len(size).unwrap();
            let mut expected = vec![0u8; expected_len];
            let n = codec.encode(&input, &mut expected).unwrap();
            assert_eq!(n, expected_len);

            let mut written = Vec::new();
            codec.encode_to_writer(&input, &mut written).unwrap();
            assert_eq!(written, expected, "size={size}");
        }
    }
}

#[test]
fn exact_output_buffers_are_not_overwritten() {
    for size in [
        1usize, 2, 3, 8, 12, 16, 24, 32, 44, 48, 64, 96, 128, 1024, 8192, 16384,
    ] {
        let input: Vec<u8> = (0..size).map(|i| (i * 73 + 19) as u8).collect();
        for (alphabet, padding, reference) in [
            (Alphabet::Standard, true, &STANDARD),
            (Alphabet::Standard, false, &STANDARD_NO_PAD),
            (Alphabet::UrlSafe, true, &URL_SAFE),
            (Alphabet::UrlSafe, false, &URL_SAFE_NO_PAD),
        ] {
            let codec = Codec {
                alphabet,
                padding,
                ignore_whitespace: false,
            };
            let encoded = reference.encode(&input);
            let mut output = vec![0xa5u8; size + 16];
            let written = codec
                .decode(encoded.as_bytes(), &mut output[..size])
                .unwrap();
            assert_eq!(written, size);
            assert_eq!(&output[..size], &input[..]);
            assert!(
                output[size..].iter().all(|&byte| byte == 0xa5),
                "write past exact output for {alphabet:?} padding={padding} size={size}"
            );
        }
    }
}

#[test]
fn nonzero_trailing_bits_are_rejected() {
    for (alphabet, reference) in [
        (Alphabet::Standard, &STANDARD),
        (Alphabet::UrlSafe, &URL_SAFE),
    ] {
        let codec = Codec {
            alphabet,
            padding: true,
            ignore_whitespace: false,
        };
        for &payload in &[1usize, 2, 8, 16, 32, 64, 128, 8192, 16384] {
            let input = vec![0u8; payload];
            let encoded = reference.encode(&input);
            let mut bad = encoded.as_bytes().to_vec();
            let last = bad.iter().rposition(|&byte| byte != b'=').unwrap();
            bad[last] = if bad[last] == b'B' { b'C' } else { b'B' };
            assert!(
                reference.decode(&bad).is_err(),
                "reference accepted nonzero trailing bits: {alphabet:?} {payload}"
            );
            let mut output = vec![0u8; payload];
            assert!(
                codec.decode(&bad, &mut output).is_err(),
                "codec accepted nonzero trailing bits: {alphabet:?} {payload}"
            );
        }
    }
}

#[test]
fn streaming_encode_exact_output_canary() {
    for size in [4096usize, 65536, 1024 * 1024] {
        let input: Vec<u8> = (0..size).map(|i| (i * 73 + 19) as u8).collect();
        for (alphabet, padding, reference) in [
            (Alphabet::Standard, true, &STANDARD),
            (Alphabet::Standard, false, &STANDARD_NO_PAD),
            (Alphabet::UrlSafe, true, &URL_SAFE),
            (Alphabet::UrlSafe, false, &URL_SAFE_NO_PAD),
        ] {
            let codec = Codec {
                alphabet,
                padding,
                ignore_whitespace: false,
            };
            let encoded_len = codec.encoded_len(size).unwrap();
            let mut storage = vec![0xa5u8; encoded_len + 128];
            let start = (64 - storage.as_ptr() as usize % 64) % 64;
            let written = codec
                .encode_streaming(&input, &mut storage[start..start + encoded_len])
                .unwrap();
            assert_eq!(written, encoded_len);
            assert_eq!(
                &storage[start..start + encoded_len],
                reference.encode(&input).as_bytes()
            );
            assert!(
                storage[..start].iter().all(|&byte| byte == 0xa5),
                "write before aligned output: {alphabet:?} padding={padding} size={size}"
            );
            assert!(
                storage[start + encoded_len..]
                    .iter()
                    .all(|&byte| byte == 0xa5),
                "write past exact streaming output: {alphabet:?} padding={padding} size={size}"
            );
        }
    }
}

#[test]
fn streaming_rejects_trailing_bytes_after_split_padding() {
    for alphabet in [Alphabet::Standard, Alphabet::UrlSafe] {
        for ignore_whitespace in [false, true] {
            let codec = Codec {
                alphabet,
                padding: true,
                ignore_whitespace,
            };

            // Split a two-pad quartet across chunks (`TQ=` + `=AAAA` and `TQ` + `==AAAA`),
            // as well as a one-pad quartet (`TWE` + `=AAAA`).
            for (first, second) in [
                (&b"TQ="[..], &b"=AAAA"[..]),
                (&b"TQ"[..], &b"==AAAA"[..]),
                (&b"TWE"[..], &b"=AAAA"[..]),
                (&b"TQ="[..], &b"=="[..]),
            ] {
                let mut decoder = yolow64::Decoder::new(codec);
                let mut out = Vec::new();
                decoder.feed(first, &mut out).unwrap();
                assert_eq!(
                    decoder.feed(second, &mut out),
                    Err(Error::InvalidPadding),
                    "accepted trailing bytes after padding for {codec:?}: {first:?} + {second:?}"
                );
            }

            if ignore_whitespace {
                let mut decoder = yolow64::Decoder::new(codec);
                let mut out = Vec::new();
                decoder.feed(b"TQ=", &mut out).unwrap();
                decoder.feed(b"= \t\r\n", &mut out).unwrap();
                decoder.finish(&mut out).unwrap();
                assert_eq!(out, b"M");

                let mut decoder = yolow64::Decoder::new(codec);
                let mut out = Vec::new();
                decoder.feed(b"TQ=", &mut out).unwrap();
                assert_eq!(
                    decoder.feed(b"= \t\r\nAAAA", &mut out),
                    Err(Error::InvalidPadding)
                );
            } else {
                let mut decoder = yolow64::Decoder::new(codec);
                let mut out = Vec::new();
                decoder.feed(b"TQ=", &mut out).unwrap();
                assert_eq!(decoder.feed(b"= ", &mut out), Err(Error::InvalidPadding));
            }
        }
    }
}

#[test]
fn validate_avx2_rejects_all_invalid_bytes_and_edge_cases() {
    for alphabet in [Alphabet::Standard, Alphabet::UrlSafe] {
        for padding in [true, false] {
            let codec = Codec {
                alphabet,
                padding,
                ignore_whitespace: false,
            };
            let is_valid = |b: u8| match alphabet {
                Alphabet::Standard => b.is_ascii_alphanumeric() || b == b'+' || b == b'/',
                Alphabet::UrlSafe => b.is_ascii_alphanumeric() || b == b'-' || b == b'_',
            };
            for len in [24usize, 96, 97, 98, 128, 300, 4096] {
                let raw: Vec<u8> = (0..len).map(|i| (i * 53 + 7) as u8).collect();
                let enc = codec.encode_to_string(&raw).unwrap().into_bytes();
                assert_eq!(codec.validate(&enc), Ok(len));
            }
            // Exhaustive 0..=255 byte rejection across all 32 lanes inside a
            // 160-byte (5-block) input, covering both asm and tail paths.
            let base = vec![b'A'; 160];
            for pos in [0usize, 1, 15, 16, 31, 32, 63, 95, 127, 128, 159] {
                for byte in 0..=255u8 {
                    let mut buf = base.clone();
                    buf[pos] = byte;
                    let got = codec.validate(&buf);
                    if is_valid(byte) {
                        assert_eq!(got, Ok(120), "valid byte {byte} at {pos}");
                    } else if byte == b'=' && padding && pos == 159 {
                        assert_eq!(got, Ok(119), "valid trailing pad at {pos}");
                    } else if byte == b'=' {
                        assert_eq!(got, Err(Error::InvalidPadding), "pad at {pos}");
                    } else {
                        assert_eq!(
                            got,
                            Err(Error::InvalidByte { byte, offset: pos }),
                            "invalid byte {byte} at {pos} ({codec:?})"
                        );
                    }
                }
            }
            // Non-zero trailing bits in last block after a 128-byte AVX2 head.
            let mut bad_tail = vec![b'A'; 128];
            if padding {
                bad_tail.extend_from_slice(b"AB==");
            } else {
                bad_tail.extend_from_slice(b"AB");
            }
            assert_eq!(codec.validate(&bad_tail), Err(Error::InvalidPadding));
        }
    }
}

#[test]
fn decode_streaming_exact_output_canary_and_unaligned() {
    for alphabet in [Alphabet::Standard, Alphabet::UrlSafe] {
        for padding in [true, false] {
            let codec = Codec {
                alphabet,
                padding,
                ignore_whitespace: false,
            };
            for len in [
                0usize, 1, 8, 16, 64, 96, 128, 300, 1000, 4096, 4097, 8192, 65536,
            ] {
                let raw: Vec<u8> = (0..len).map(|i| (i * 41 + 3) as u8).collect();
                let enc = codec.encode_to_string(&raw).unwrap().into_bytes();
                for align_offset in [0usize, 1, 7, 15, 16] {
                    let mut backing = vec![0xa5u8; align_offset + len + 32];
                    let out = &mut backing[align_offset..align_offset + len];
                    let n = codec.decode_streaming(&enc, out).unwrap();
                    assert_eq!(n, len);
                    assert_eq!(out, raw.as_slice());
                    assert!(backing[..align_offset].iter().all(|&b| b == 0xa5));
                    assert!(backing[align_offset + len..].iter().all(|&b| b == 0xa5));
                }
                if enc.len() >= 128 {
                    let mut bad = enc.clone();
                    let pos = enc.len() - 64;
                    bad[pos] = b'!';
                    let mut out = vec![0u8; len + 16];
                    assert_eq!(
                        codec.decode_streaming(&bad, &mut out),
                        Err(Error::InvalidByte {
                            byte: b'!',
                            offset: pos
                        })
                    );
                }
            }
        }
    }
}

#[test]
fn mime76_and_pem64_crlf_lf_exact_canaries_and_errors() {
    for alphabet in [Alphabet::Standard, Alphabet::UrlSafe] {
        let codec = Codec {
            alphabet,
            padding: true,
            ignore_whitespace: true,
        };
        for (line_len, nl) in [
            (76usize, &b"\r\n"[..]),
            (76, &b"\n"[..]),
            (64, &b"\r\n"[..]),
            (64, &b"\n"[..]),
        ] {
            for raw_len in [48usize, 57, 96, 114, 171, 300, 4096, 16384] {
                let raw: Vec<u8> = (0..raw_len).map(|i| (i * 67 + 13) as u8).collect();
                let enc = Codec {
                    ignore_whitespace: false,
                    ..codec
                }
                .encode_to_string(&raw)
                .unwrap()
                .into_bytes();
                let mut wire = Vec::new();
                for chunk in enc.chunks(line_len) {
                    wire.extend_from_slice(chunk);
                    wire.extend_from_slice(nl);
                }
                // Exact-output canary check.
                let mut backing = vec![0x5au8; 16 + raw_len + 16];
                let out = &mut backing[16..16 + raw_len];
                let n = codec.decode(&wire, out).unwrap();
                assert_eq!(n, raw_len);
                assert_eq!(out, raw.as_slice());
                assert!(backing[..16].iter().all(|&b| b == 0x5a));
                assert!(backing[16 + raw_len..].iter().all(|&b| b == 0x5a));

                // Error offset preservation inside line 0, line 1, and tail.
                if raw_len >= 300 {
                    for pos in [0usize, 31, line_len - 1, line_len + nl.len() + 5] {
                        let mut bad = wire.clone();
                        bad[pos] = b'!';
                        let mut scratch = vec![0u8; raw_len + 16];
                        assert_eq!(
                            codec.decode(&bad, &mut scratch),
                            Err(Error::InvalidByte {
                                byte: b'!',
                                offset: pos
                            }),
                            "line_len={line_len} nl={nl:?} pos={pos} alphabet={alphabet:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn streaming_decoder_whitespace_bulk_and_exact_error_offsets() {
    for alphabet in [Alphabet::Standard, Alphabet::UrlSafe] {
        let codec = Codec {
            alphabet,
            padding: true,
            ignore_whitespace: true,
        };
        let raw: Vec<u8> = (0..20_000).map(|i| (i * 89 + 17) as u8).collect();
        let enc = Codec {
            ignore_whitespace: false,
            ..codec
        }
        .encode_to_string(&raw)
        .unwrap()
        .into_bytes();
        let mut wire = Vec::new();
        for (idx, chunk) in enc.chunks(76).enumerate() {
            if idx % 5 == 0 {
                wire.extend_from_slice(b"  \t");
            }
            wire.extend_from_slice(chunk);
            wire.extend_from_slice(if idx % 2 == 0 { b"\r\n" } else { b"\n" });
        }

        // Valid multi-chunk streaming across non-aligned chunk sizes.
        for chunk_size in [33usize, 100, 1024, 4096, 9000] {
            let mut dec = yolow64::Decoder::new(codec);
            let mut out = Vec::new();
            for chunk in wire.chunks(chunk_size) {
                dec.feed(chunk, &mut out).unwrap();
            }
            dec.finish(&mut out).unwrap();
            assert_eq!(out, raw, "chunk_size={chunk_size} alphabet={alphabet:?}");
        }

        // Exact cross-chunk error offset preservation (including positions near
        // 4 KiB staging boundaries and leftover 1..3 byte tails).
        for bad_pos in [
            0usize,
            5,
            75,
            4090,
            4093,
            4094,
            4095,
            4096,
            4097,
            8191,
            wire.len() - 10,
        ] {
            if matches!(wire[bad_pos], b' ' | b'\t' | b'\r' | b'\n' | b'=') {
                continue;
            }
            let mut bad = wire.clone();
            bad[bad_pos] = b'!';
            let mut dec = yolow64::Decoder::new(codec);
            let mut out = Vec::new();
            let mut got = Ok(());
            for chunk in bad.chunks(4096) {
                if let Err(err) = dec.feed(chunk, &mut out) {
                    got = Err(err);
                    break;
                }
            }
            assert_eq!(
                got,
                Err(Error::InvalidByte {
                    byte: b'!',
                    offset: bad_pos
                }),
                "bad_pos={bad_pos} alphabet={alphabet:?}"
            );
        }
    }
}

#[test]
fn short_encode_and_decode_exact_canaries_all_fast_sizes() {
    for alphabet in [Alphabet::Standard, Alphabet::UrlSafe] {
        for padding in [true, false] {
            let codec = Codec {
                alphabet,
                padding,
                ignore_whitespace: false,
            };
            for len in [8usize, 12, 16, 24, 32, 48, 64, 96, 128] {
                let raw: Vec<u8> = (0..len).map(|i| (i * 131 + 29) as u8).collect();
                let enc_len = codec.encoded_len(len).unwrap();
                let mut enc_buf = vec![0x77u8; 16 + enc_len + 16];
                let n = codec.encode(&raw, &mut enc_buf[16..16 + enc_len]).unwrap();
                assert_eq!(n, enc_len);
                assert!(enc_buf[..16].iter().all(|&b| b == 0x77));
                assert!(enc_buf[16 + enc_len..].iter().all(|&b| b == 0x77));

                let encoded = &enc_buf[16..16 + enc_len];
                let mut dec_buf = vec![0x88u8; 16 + len + 16];
                let m = codec.decode(encoded, &mut dec_buf[16..16 + len]).unwrap();
                assert_eq!(m, len);
                assert_eq!(&dec_buf[16..16 + len], raw.as_slice());
                assert!(dec_buf[..16].iter().all(|&b| b == 0x88));
                assert!(dec_buf[16 + len..].iter().all(|&b| b == 0x88));

                // Inject an invalid byte at EVERY single non-padding offset.
                let mut scratch = vec![0u8; len + 8];
                for pos in 0..enc_len {
                    if encoded[pos] == b'=' {
                        continue;
                    }
                    let mut bad = encoded.to_vec();
                    bad[pos] = b'!';
                    assert_eq!(
                        codec.decode(&bad, &mut scratch),
                        Err(Error::InvalidByte {
                            byte: b'!',
                            offset: pos
                        }),
                        "len={len} pos={pos} codec={codec:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn mime76_and_pem64_malformed_eol_and_edge_cases() {
    for alphabet in [Alphabet::Standard, Alphabet::UrlSafe] {
        let codec = Codec {
            alphabet,
            padding: true,
            ignore_whitespace: true,
        };
        // Malformed `\rX` on line 1 (CR followed by non-LF valid char -> invalid length).
        let mut bad_cr = Vec::new();
        bad_cr.extend_from_slice(&[b'A'; 76]);
        bad_cr.extend_from_slice(b"\r\n");
        bad_cr.extend_from_slice(&[b'A'; 76]);
        bad_cr.extend_from_slice(b"\rX");
        let mut out = vec![0u8; 256];
        assert_eq!(codec.decode(&bad_cr, &mut out), Err(Error::InvalidLength));

        // Padding inside line 0 followed by another line must be rejected.
        let mut early_pad = Vec::new();
        early_pad.extend_from_slice(&[b'A'; 74]);
        early_pad.extend_from_slice(b"==\r\n");
        early_pad.extend_from_slice(&[b'A'; 76]);
        early_pad.extend_from_slice(b"\r\n");
        assert_eq!(
            codec.decode(&early_pad, &mut out),
            Err(Error::InvalidPadding)
        );

        // Single line ending with padding + CRLF and nothing after.
        let mut single_pad = Vec::new();
        single_pad.extend_from_slice(&[b'A'; 74]);
        single_pad.extend_from_slice(b"==\r\n");
        assert_eq!(codec.decode(&single_pad, &mut out), Ok(55));

        // Mixed CRLF (line 0) + LF (line 1) + trailing whitespace only.
        let mut mixed = Vec::new();
        mixed.extend_from_slice(&[b'A'; 76]);
        mixed.extend_from_slice(b"\r\n");
        mixed.extend_from_slice(&[b'A'; 76]);
        mixed.extend_from_slice(b"\n   \t\r\n");
        assert_eq!(codec.decode(&mixed, &mut out[..114]), Ok(114));
        assert_eq!(
            codec.decode(&mixed, &mut out[..113]),
            Err(Error::OutputTooSmall)
        );
    }
}

#[test]
fn streaming_decoder_extreme_whitespace_and_split_padding() {
    for alphabet in [Alphabet::Standard, Alphabet::UrlSafe] {
        let codec = Codec {
            alphabet,
            padding: true,
            ignore_whitespace: true,
        };
        // >4 KiB of pure whitespace between split padded bytes (`TQ` + 5000 spaces + `==`).
        let spaces = vec![b' '; 5000];
        let mut dec = yolow64::Decoder::new(codec);
        let mut out = Vec::new();
        dec.feed(b"TQ", &mut out).unwrap();
        dec.feed(&spaces, &mut out).unwrap();
        dec.feed(b"=", &mut out).unwrap();
        dec.feed(&spaces, &mut out).unwrap();
        dec.feed(b"=", &mut out).unwrap();
        dec.feed(&spaces, &mut out).unwrap();
        dec.finish(&mut out).unwrap();
        assert_eq!(out, b"M");

        // Invalid byte after >4 KiB pure whitespace following split padding.
        let mut dec = yolow64::Decoder::new(codec);
        let mut out = Vec::new();
        dec.feed(b"TQ==", &mut out).unwrap();
        dec.feed(&spaces, &mut out).unwrap();
        assert_eq!(dec.feed(b"A", &mut out), Err(Error::InvalidPadding));

        // Invalid byte placed right at the 4 KiB staging boundary with saved_used = 1, 2, 3.
        for prefix_len in [1usize, 2, 3] {
            let mut wire = vec![b'A'; 4096 + 64];
            wire[0] = b' '; // force whitespace fast path
            let bad_pos = 4096 - prefix_len;
            wire[bad_pos] = b'!';
            let mut dec = yolow64::Decoder::new(codec);
            let mut out = Vec::new();
            let err = dec.feed(&wire, &mut out).unwrap_err();
            assert_eq!(
                err,
                Error::InvalidByte {
                    byte: b'!',
                    offset: bad_pos
                },
                "prefix_len={prefix_len} {alphabet:?}"
            );
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn guard_page_no_oob_reads_or_writes() {
    use std::ffi::c_void;

    const PROT_NONE: i32 = 0;
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANONYMOUS: i32 = 0x20;
    const SC_PAGESIZE: i32 = 30;

    unsafe extern "C" {
        fn sysconf(name: i32) -> isize;
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, length: usize) -> i32;
    }

    struct GuardedBuf {
        base: *mut u8,
        total: usize,
        usable_start: usize,
        usable_len: usize,
    }

    impl GuardedBuf {
        fn new(min_usable: usize) -> Self {
            let page = unsafe { sysconf(SC_PAGESIZE) } as usize;
            let usable_len = min_usable.max(1).div_ceil(page) * page;
            let total = usable_len + 2 * page;
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    total,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            assert_ne!(ptr as isize, -1, "mmap failed");
            assert_eq!(unsafe { mprotect(ptr, page, PROT_NONE) }, 0);
            assert_eq!(
                unsafe {
                    mprotect(
                        ptr.cast::<u8>().add(page + usable_len).cast(),
                        page,
                        PROT_NONE,
                    )
                },
                0
            );
            Self {
                base: ptr.cast::<u8>(),
                total,
                usable_start: page,
                usable_len,
            }
        }

        /// Slice ending strictly at the trailing `PROT_NONE` guard page.
        fn end_aligned_mut(&mut self, len: usize) -> &mut [u8] {
            assert!(len <= self.usable_len);
            let off = self.usable_start + self.usable_len - len;
            unsafe { std::slice::from_raw_parts_mut(self.base.add(off), len) }
        }

        /// Slice starting strictly at the leading `PROT_NONE` guard page.
        fn start_aligned_mut(&mut self, len: usize) -> &mut [u8] {
            assert!(len <= self.usable_len);
            unsafe { std::slice::from_raw_parts_mut(self.base.add(self.usable_start), len) }
        }
    }

    impl Drop for GuardedBuf {
        fn drop(&mut self) {
            unsafe {
                munmap(self.base.cast(), self.total);
            }
        }
    }

    let mut in_guard = GuardedBuf::new(9 * 1024 * 1024);
    let mut out_guard = GuardedBuf::new(9 * 1024 * 1024);

    // Exhaustive small sizes plus every AVX2 / AVX-512 VBMI regime crossover
    // (8/9, 112/113, 853/854, 3413/3414, 32768/32769 decode groups and
    // 20 KiB / 160 KiB / 640 KiB / 6 MiB encode thresholds) + pad_mode 0/1/2.
    let sizes: Vec<usize> = (0..=260)
        .chain([
            511, 512, 513, 575, 576, 577, 767, 768, 769, 1535, 1536, 1537, 2047, 2048, 2049, 2303,
            2304, 2305, 2495, 2496, 2497, 4095, 4096, 4097, 4100, 4119, 4120, 8192, 20_479, 20_480,
            20_481, 20_527, 20_528, 21_503, 21_504, 21_505, 21_696, 36864, 37056, 49151, 49152,
            49153, 49344, 163_775, 163_776, 163_839, 163_840, 163_841, 163_968, 393_215, 393_216,
            393_217, 393_408, 524_288, 524_289, 655_295, 655_296, 655_360, 655_361, 655_488,
            655_552, 1_572_864, 1_572_865, 1_573_056,
        ])
        .collect();

    for alphabet in [Alphabet::Standard, Alphabet::UrlSafe] {
        for padding in [true, false] {
            let codec = Codec {
                alphabet,
                padding,
                ignore_whitespace: false,
            };
            for &len in &sizes {
                let raw: Vec<u8> = (0..len).map(|i| (i * 59 + 11) as u8).collect();
                let enc_len = codec.encoded_len(len).unwrap();

                // Input flush against trailing guard page; output flush against trailing guard page.
                let in_slice = in_guard.end_aligned_mut(len);
                in_slice.copy_from_slice(&raw);
                let out_slice = out_guard.end_aligned_mut(enc_len);
                assert_eq!(codec.encode(in_slice, out_slice), Ok(enc_len));
                let expected_enc = out_slice.to_vec();

                // Unchecked encode flush against trailing guard page.
                let out_u_enc = out_guard.end_aligned_mut(enc_len);
                assert_eq!(
                    unsafe { codec.encode_unchecked(in_slice, out_u_enc.as_mut_ptr()) },
                    enc_len
                );
                assert_eq!(out_u_enc, expected_enc.as_slice());

                // Also test start-aligned (16B aligned, flush against leading guard page)
                // and streaming encode/decode.
                let start_in = in_guard.start_aligned_mut(len);
                start_in.copy_from_slice(&raw);
                let start_out = out_guard.start_aligned_mut(enc_len);
                assert_eq!(codec.encode_streaming(start_in, start_out), Ok(enc_len));
                assert_eq!(start_out, expected_enc.as_slice());

                // Decode + validate with encoded input flush against trailing guard page
                // and decoded output flush against trailing guard page.
                let enc_in = in_guard.end_aligned_mut(enc_len);
                enc_in.copy_from_slice(&expected_enc);
                assert_eq!(codec.validate(enc_in), Ok(len));
                let dec_out = out_guard.end_aligned_mut(len);
                assert_eq!(codec.decode(enc_in, dec_out), Ok(len));
                assert_eq!(dec_out, raw.as_slice());

                // Streaming decode with start-aligned 16B output and end-aligned output.
                let dec_stream_start = out_guard.start_aligned_mut(len);
                assert_eq!(codec.decode_streaming(enc_in, dec_stream_start), Ok(len));
                assert_eq!(dec_stream_start, raw.as_slice());
                let dec_stream_end = out_guard.end_aligned_mut(len);
                assert_eq!(codec.decode_streaming(enc_in, dec_stream_end), Ok(len));
                assert_eq!(dec_stream_end, raw.as_slice());

                // Unchecked decode flush against trailing guard page.
                let out_u_dec = out_guard.end_aligned_mut(len);
                assert_eq!(
                    unsafe { codec.decode_unchecked(enc_in, out_u_dec.as_mut_ptr()) },
                    Ok(len)
                );
                assert_eq!(out_u_dec, raw.as_slice());
            }
        }

        // 6 MiB encode / 32768-group decode crossover flush against trailing guard page.
        let big_codec = Codec {
            alphabet,
            padding: alphabet == Alphabet::Standard,
            ignore_whitespace: false,
        };
        for &len in &[6_291_455usize, 6_291_456, 6_291_457, 6_291_648] {
            let raw: Vec<u8> = (0..len).map(|i| (i * 59 + 11) as u8).collect();
            let enc_len = big_codec.encoded_len(len).unwrap();
            let in_slice = in_guard.end_aligned_mut(len);
            in_slice.copy_from_slice(&raw);
            let out_slice = out_guard.end_aligned_mut(enc_len);
            assert_eq!(big_codec.encode(in_slice, out_slice), Ok(enc_len));
            let enc_in = in_guard.end_aligned_mut(enc_len);
            enc_in.copy_from_slice(out_slice);
            let dec_out = out_guard.end_aligned_mut(len);
            assert_eq!(big_codec.decode(enc_in, dec_out), Ok(len));
            assert_eq!(dec_out, raw.as_slice());
        }

        // MIME-76 & PEM-64 CRLF/LF guard-page check (including > 256-line prefetch loop).
        let ws_codec = Codec {
            alphabet,
            padding: true,
            ignore_whitespace: true,
        };
        let strict = Codec {
            ignore_whitespace: false,
            ..ws_codec
        };
        for (line_len, nl) in [
            (76usize, &b"\r\n"[..]),
            (76, &b"\n"[..]),
            (64, &b"\r\n"[..]),
            (64, &b"\n"[..]),
        ] {
            for raw_len in [48usize, 57, 96, 114, 171, 300, 4096, 20_000] {
                let raw: Vec<u8> = (0..raw_len).map(|i| (i * 31 + 5) as u8).collect();
                let enc = strict.encode_to_string(&raw).unwrap().into_bytes();
                let mut wire = Vec::new();
                for chunk in enc.chunks(line_len) {
                    wire.extend_from_slice(chunk);
                    wire.extend_from_slice(nl);
                }
                let in_slice = in_guard.end_aligned_mut(wire.len());
                in_slice.copy_from_slice(&wire);
                let out_slice = out_guard.end_aligned_mut(raw_len);
                assert_eq!(ws_codec.decode(in_slice, out_slice), Ok(raw_len));
                assert_eq!(out_slice, raw.as_slice());
            }
        }
    }
}

#[test]
fn uninit_unchecked_and_raw_apis_match_safe_apis() {
    use std::mem::MaybeUninit;

    // Zero-length inputs must never dereference raw pointers (including null).
    for codec in [
        yolow64::STANDARD,
        Codec {
            alphabet: Alphabet::UrlSafe,
            ..yolow64::STANDARD
        },
        Codec {
            padding: false,
            ..yolow64::STANDARD
        },
        Codec {
            ignore_whitespace: true,
            ..yolow64::STANDARD
        },
    ] {
        assert_eq!(codec.encode_into_uninit(&[], &mut []), Ok(0));
        assert_eq!(codec.decode_into_uninit(&[], &mut []), Ok(0));
        unsafe {
            assert_eq!(codec.encode_unchecked(&[], std::ptr::null_mut()), 0);
            assert_eq!(
                codec.encode_raw(std::ptr::null(), 0, std::ptr::null_mut()),
                0
            );
            assert_eq!(codec.decode_unchecked(&[], std::ptr::null_mut()), Ok(0));
            assert_eq!(
                codec.decode_raw(std::ptr::null(), 0, std::ptr::null_mut()),
                Ok(0)
            );
        }
    }

    // All short lengths 1..=180 plus medium/bulk thresholds with leading/trailing canaries.
    let sizes: Vec<usize> = (1..=180)
        .chain([255, 256, 384, 512, 768, 1024, 4096, 8192, 65536])
        .collect();
    let max_len = *sizes.last().unwrap();
    let data: Vec<u8> = (0..max_len).map(|i| (i * 73 + 17) as u8).collect();

    for (alphabet, padding, reference) in [
        (Alphabet::Standard, true, &STANDARD),
        (Alphabet::Standard, false, &STANDARD_NO_PAD),
        (Alphabet::UrlSafe, true, &URL_SAFE),
        (Alphabet::UrlSafe, false, &URL_SAFE_NO_PAD),
    ] {
        let codec = Codec {
            alphabet,
            padding,
            ignore_whitespace: false,
        };
        for &len in &sizes {
            let input = &data[..len];
            let expected = reference.encode(input).into_bytes();
            let enc_len = expected.len();

            // 1. encode_into_uninit
            let mut enc_buf = vec![MaybeUninit::new(0xa5u8); enc_len + 32];
            assert_eq!(
                codec.encode_into_uninit(input, &mut enc_buf[16..16 + enc_len]),
                Ok(enc_len)
            );
            let raw_enc =
                unsafe { std::slice::from_raw_parts(enc_buf.as_ptr().cast::<u8>(), enc_buf.len()) };
            assert_eq!(&raw_enc[16..16 + enc_len], expected.as_slice());
            assert!(raw_enc[..16].iter().all(|&b| b == 0xa5));
            assert!(raw_enc[16 + enc_len..].iter().all(|&b| b == 0xa5));
            if enc_len > 0 {
                assert_eq!(
                    codec.encode_into_uninit(input, &mut enc_buf[16..16 + enc_len - 1]),
                    Err(Error::OutputTooSmall)
                );
            }

            // 2. encode_unchecked + encode_raw
            let mut unchecked_buf = vec![0x5au8; enc_len + 32];
            let w1 = unsafe { codec.encode_unchecked(input, unchecked_buf[16..].as_mut_ptr()) };
            assert_eq!(w1, enc_len);
            assert_eq!(&unchecked_buf[16..16 + enc_len], expected.as_slice());
            assert!(unchecked_buf[..16].iter().all(|&b| b == 0x5a));
            assert!(unchecked_buf[16 + enc_len..].iter().all(|&b| b == 0x5a));

            let mut raw_buf = vec![0x3cu8; enc_len + 32];
            let w2 = unsafe {
                codec.encode_raw(input.as_ptr(), input.len(), raw_buf[16..].as_mut_ptr())
            };
            assert_eq!(w2, enc_len);
            assert_eq!(&raw_buf[16..16 + enc_len], expected.as_slice());
            assert!(raw_buf[..16].iter().all(|&b| b == 0x3c));
            assert!(raw_buf[16 + enc_len..].iter().all(|&b| b == 0x3c));

            // 3. decode_into_uninit
            let mut dec_buf = vec![MaybeUninit::new(0xa5u8); len + 32];
            assert_eq!(
                codec.decode_into_uninit(&expected, &mut dec_buf[16..16 + len]),
                Ok(len)
            );
            let raw_dec =
                unsafe { std::slice::from_raw_parts(dec_buf.as_ptr().cast::<u8>(), dec_buf.len()) };
            assert_eq!(&raw_dec[16..16 + len], input);
            assert!(raw_dec[..16].iter().all(|&b| b == 0xa5));
            assert!(raw_dec[16 + len..].iter().all(|&b| b == 0xa5));
            assert_eq!(
                codec.decode_into_uninit(&expected, &mut dec_buf[16..16 + len - 1]),
                Err(Error::OutputTooSmall)
            );

            // 4. decode_unchecked + decode_raw
            let mut dec_u = vec![0x5au8; len + 32];
            let r1 = unsafe { codec.decode_unchecked(&expected, dec_u[16..].as_mut_ptr()) };
            assert_eq!(r1, Ok(len));
            assert_eq!(&dec_u[16..16 + len], input);
            assert!(dec_u[..16].iter().all(|&b| b == 0x5a));
            assert!(dec_u[16 + len..].iter().all(|&b| b == 0x5a));

            let mut dec_r = vec![0x3cu8; len + 32];
            let r2 = unsafe {
                codec.decode_raw(expected.as_ptr(), expected.len(), dec_r[16..].as_mut_ptr())
            };
            assert_eq!(r2, Ok(len));
            assert_eq!(&dec_r[16..16 + len], input);
            assert!(dec_r[..16].iter().all(|&b| b == 0x3c));
            assert!(dec_r[16 + len..].iter().all(|&b| b == 0x3c));
        }

        // Strict validation parity on error inputs across short/bulk paths.
        for &len in &[8usize, 12, 16, 24, 32, 48, 64, 96, 128, 256, 1024] {
            let enc = reference.encode(&data[..len]).into_bytes();
            let mut bad = enc.clone();
            let bad_pos = enc.len() / 2;
            bad[bad_pos] = b'!';
            let mut safe_out = vec![0u8; len + 8];
            let safe_err = codec.decode(&bad, &mut safe_out);
            let mut u_out = vec![0u8; bad.len() / 4 * 3 + 4];
            let unch_err = unsafe { codec.decode_unchecked(&bad, u_out.as_mut_ptr()) };
            let raw_err = unsafe { codec.decode_raw(bad.as_ptr(), bad.len(), u_out.as_mut_ptr()) };
            assert_eq!(
                unch_err, safe_err,
                "decode_unchecked error mismatch len={len}"
            );
            assert_eq!(raw_err, safe_err, "decode_raw error mismatch len={len}");
            assert_eq!(
                unch_err,
                Err(Error::InvalidByte {
                    byte: b'!',
                    offset: bad_pos
                })
            );
        }
    }

    // Whitespace mode with pure whitespace and mixed MIME lines via decode_unchecked/decode_raw.
    let ws = Codec {
        ignore_whitespace: true,
        ..yolow64::STANDARD
    };
    unsafe {
        assert_eq!(
            ws.decode_unchecked(b"  \r\n\t ", std::ptr::null_mut()),
            Ok(0)
        );
        let mut out = [0u8; 16];
        assert_eq!(
            ws.decode_raw(b" aG\tVs\nbG8= ".as_ptr(), 11, out.as_mut_ptr()),
            Ok(5)
        );
        assert_eq!(&out[..5], b"hello");
    }
}

#[test]
fn streaming_all_64_byte_alignments_peeling_and_errors() {
    // Exhaustively verifies gcd(4, 32/64) = 4 encode NT peeling and Bézout
    // gcd(3, 32/64) = 1 decode NT peeling across EVERY offset 0..64.
    let lengths = [4096usize, 4097, 4098, 4099, 8192, 16384];
    let max_len = *lengths.last().unwrap();
    let raw_all: Vec<u8> = (0..max_len).map(|i| (i * 47 + 13) as u8).collect();

    for (alphabet, padding, reference) in [
        (Alphabet::Standard, true, &STANDARD),
        (Alphabet::UrlSafe, true, &URL_SAFE),
        (Alphabet::Standard, false, &STANDARD_NO_PAD),
    ] {
        let codec = Codec {
            alphabet,
            padding,
            ignore_whitespace: false,
        };
        for &len in &lengths {
            let input = &raw_all[..len];
            let expected = reference.encode(input).into_bytes();
            let enc_len = expected.len();

            for align in 0usize..64 {
                // Encode streaming with exact canaries at every offset mod 64.
                let mut ebuf = vec![0xa5u8; enc_len + 192];
                let ebase = (64 - (ebuf.as_ptr() as usize % 64)) % 64 + align;
                assert_eq!(
                    codec.encode_streaming(input, &mut ebuf[ebase..ebase + enc_len]),
                    Ok(enc_len)
                );
                assert_eq!(
                    &ebuf[ebase..ebase + enc_len],
                    expected.as_slice(),
                    "encode_streaming len={len} align={align}"
                );
                assert!(ebuf[..ebase].iter().all(|&b| b == 0xa5));
                assert!(ebuf[ebase + enc_len..].iter().all(|&b| b == 0xa5));

                // Decode streaming with exact canaries at every offset mod 64.
                let mut dbuf = vec![0x5au8; len + 192];
                let dbase = (64 - (dbuf.as_ptr() as usize % 64)) % 64 + align;
                assert_eq!(
                    codec.decode_streaming(&expected, &mut dbuf[dbase..dbase + len]),
                    Ok(len)
                );
                assert_eq!(
                    &dbuf[dbase..dbase + len],
                    input,
                    "decode_streaming len={len} align={align}"
                );
                assert!(dbuf[..dbase].iter().all(|&b| b == 0x5a));
                assert!(dbuf[dbase + len..].iter().all(|&b| b == 0x5a));
            }

            // Invalid-byte detection in peel prefix, NT loop body, and post-NT tail.
            let mut dbuf = vec![0u8; len + 128];
            let dbase = (64 - (dbuf.as_ptr() as usize % 64)) % 64 + 13; // arbitrary non-aligned mod 64
            for &pos in &[0usize, 1, 7, 17, 63, 64, 255, enc_len / 2, enc_len - 5] {
                if expected[pos] == b'=' {
                    continue;
                }
                let mut bad = expected.clone();
                bad[pos] = b'!';
                assert_eq!(
                    codec.decode_streaming(&bad, &mut dbuf[dbase..dbase + len]),
                    Err(Error::InvalidByte {
                        byte: b'!',
                        offset: pos
                    }),
                    "decode_streaming error len={len} pos={pos}"
                );
            }
        }
    }
}

#[test]
fn malformed_len_mod4_eq_1_error_parity_across_all_apis() {
    use std::mem::MaybeUninit;

    for alphabet in [Alphabet::Standard, Alphabet::UrlSafe] {
        for padding in [true, false] {
            let codec = Codec {
                alphabet,
                padding,
                ignore_whitespace: false,
            };
            for len in [1usize, 5, 9, 13, 17, 33, 49, 65, 129, 257, 513] {
                let mut valid_chars = vec![b'A'; len];
                let mut with_bad = valid_chars.clone();
                let bad_pos = (len / 2).min(len - 1);
                with_bad[bad_pos] = b'!';
                let mut with_pad = valid_chars.clone();
                with_pad[0] = b'=';
                let _ = &mut valid_chars;

                for sample in [&valid_chars, &with_bad, &with_pad] {
                    let expected = codec.validate(sample);
                    assert!(expected.is_err(), "len={len} must fail");
                    let mut out = vec![0u8; len + 16];
                    assert_eq!(
                        codec.decode(sample, &mut out),
                        expected,
                        "decode mismatch len={len} {codec:?}"
                    );
                    let mut out_uninit = vec![MaybeUninit::<u8>::uninit(); len + 16];
                    assert_eq!(
                        codec.decode_into_uninit(sample, &mut out_uninit),
                        expected,
                        "decode_into_uninit mismatch len={len} {codec:?}"
                    );
                    assert_eq!(
                        unsafe { codec.decode_unchecked(sample, out.as_mut_ptr()) },
                        expected,
                        "decode_unchecked mismatch len={len} {codec:?}"
                    );
                    assert_eq!(
                        unsafe {
                            codec.decode_raw(sample.as_ptr(), sample.len(), out.as_mut_ptr())
                        },
                        expected,
                        "decode_raw mismatch len={len} {codec:?}"
                    );
                }
            }
        }
    }
}
