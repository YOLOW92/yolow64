use super::decode_asm::{
    STD_PARAMS, URL_PARAMS, yolow64_decode_mime76_std, yolow64_decode_mime76_url,
    yolow64_decode_pem64_std, yolow64_decode_pem64_url, yolow64_decode_std4,
    yolow64_decode_std4_exact, yolow64_decode_std4_nt, yolow64_decode_url4,
    yolow64_decode_url4_exact, yolow64_decode_url4_nt, yolow64_validate4,
};
use super::decode_short::{decode44, decode88};
use crate::Alphabet;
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

/// Single-pass zero-copy AVX2 line decoder for MIME-76 (76 chars + CRLF/LF)
/// and PEM-64 (64 chars + CRLF/LF). Returns `Some((consumed_input, written_output))`
/// when at least one complete line was decoded validly, or `None` to fall back
/// to general SIMD whitespace filtering.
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
/// Returns `true` iff every byte in `input[..input.len() / 32 * 32]` belongs
/// to `alphabet`.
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

#[inline]
pub(super) unsafe fn decode_bulk4(
    src: *const u8,
    dst: *mut u8,
    groups: usize,
    alphabet: Alphabet,
    has_slack: bool,
    streaming: bool,
) -> usize {
    let head_out = groups * 96;
    let use_nt = groups >= 32
        && (dst as usize).is_multiple_of(16)
        && (streaming || head_out >= crate::cpu::stream_floor());
    unsafe {
        match (alphabet, use_nt, has_slack) {
            (Alphabet::Standard, true, _) => yolow64_decode_std4_nt(src, dst, groups, &STD_PARAMS),
            (Alphabet::Standard, false, true) => yolow64_decode_std4(src, dst, groups, &STD_PARAMS),
            (Alphabet::Standard, false, false) => {
                yolow64_decode_std4_exact(src, dst, groups, &STD_PARAMS)
            }
            (Alphabet::UrlSafe, true, _) => yolow64_decode_url4_nt(src, dst, groups, &URL_PARAMS),
            (Alphabet::UrlSafe, false, true) => yolow64_decode_url4(src, dst, groups, &URL_PARAMS),
            (Alphabet::UrlSafe, false, false) => {
                yolow64_decode_url4_exact(src, dst, groups, &URL_PARAMS)
            }
        }
    }
}

/// Decode `groups * 128 + 44` padded base64 characters (`groups >= 1`) to
/// `groups * 96 + 32` bytes in one call.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode_hash4_tail44(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
    streaming: bool,
) -> Result<usize, crate::Error> {
    let groups = input.len() / 128;
    let head_in = groups * 128;
    let head_out = groups * 96;
    let total_out = head_out + 32;
    if output.len() < total_out {
        return Err(crate::Error::OutputTooSmall);
    }
    let status = decode_bulk4(
        input.as_ptr(),
        output.as_mut_ptr().cast(),
        groups,
        alphabet,
        true,
        streaming,
    );
    if status != usize::MAX {
        let offset = first_invalid(&input[..head_in], alphabet);
        let byte = input[offset];
        return Err(if byte == b'=' {
            crate::Error::InvalidPadding
        } else {
            crate::Error::InvalidByte { byte, offset }
        });
    }
    decode44(
        &input[head_in..],
        &mut output[head_out..total_out],
        alphabet,
    )
    .map_err(|err| match err {
        crate::Error::InvalidByte { byte, offset } => crate::Error::InvalidByte {
            byte,
            offset: head_in + offset,
        },
        other => other,
    })?;
    Ok(total_out)
}

/// Decode `groups * 128 + 88` padded base64 characters (`groups >= 1`) to
/// `groups * 96 + 64` bytes in one call.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode_hash4_tail88(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    alphabet: Alphabet,
    streaming: bool,
) -> Result<usize, crate::Error> {
    let groups = input.len() / 128;
    let head_in = groups * 128;
    let head_out = groups * 96;
    let total_out = head_out + 64;
    if output.len() < total_out {
        return Err(crate::Error::OutputTooSmall);
    }
    let status = decode_bulk4(
        input.as_ptr(),
        output.as_mut_ptr().cast(),
        groups,
        alphabet,
        true,
        streaming,
    );
    if status != usize::MAX {
        let offset = first_invalid(&input[..head_in], alphabet);
        let byte = input[offset];
        return Err(if byte == b'=' {
            crate::Error::InvalidPadding
        } else {
            crate::Error::InvalidByte { byte, offset }
        });
    }
    decode88(
        &input[head_in..],
        &mut output[head_out..total_out],
        alphabet,
    )
    .map_err(|err| match err {
        crate::Error::InvalidByte { byte, offset } => crate::Error::InvalidByte {
            byte,
            offset: head_in + offset,
        },
        other => other,
    })?;
    Ok(total_out)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode_any_tail<const URL: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    start_block: usize,
) -> Result<usize, usize> {
    let low_table = if URL {
        &URL_MEMBERSHIP
    } else {
        &STANDARD_MEMBERSHIP
    };
    let roll = if URL {
        &ROLL_URL_SPLIT
    } else {
        &ROLL_STD_MINUB
    };
    // SAFETY: these arrays contain 16 bytes, exactly the size of the loads.
    let low_lut =
        unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(low_table.as_ptr().cast())) };
    let roll_lut = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(roll.as_ptr().cast())) };
    let high_lut =
        unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(HIGH_LUT_DM.as_ptr().cast())) };
    let mask15 = _mm256_set1_epi8(15);
    let extra = _mm256_set1_epi8(if URL { 94 } else { 63 });
    let pair_mul = _mm256_set1_epi16(0x0140);
    let quad_mul = _mm256_set1_epi32(0x0001_1000);
    let shuffle = _mm256_setr_epi8(
        2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1, 2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13,
        12, -1, -1, -1, -1,
    );

    macro_rules! translate_at {
        ($offset:expr) => {{
            // SAFETY: the caller guarantees the 32-byte window is in-bounds.
            let bytes = unsafe { _mm256_loadu_si256(input.as_ptr().add($offset).cast()) };
            let high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask15);
            let bad = _mm256_andnot_si256(
                _mm256_shuffle_epi8(low_lut, bytes),
                _mm256_shuffle_epi8(high_lut, high),
            );
            let values = if URL {
                let index = _mm256_sub_epi8(high, _mm256_cmpgt_epi8(bytes, extra));
                _mm256_add_epi8(bytes, _mm256_shuffle_epi8(roll_lut, index))
            } else {
                let raw = _mm256_add_epi8(bytes, _mm256_shuffle_epi8(roll_lut, high));
                _mm256_min_epu8(raw, extra)
            };
            (values, bad)
        }};
    }
    macro_rules! store_at_exact {
        ($values:expr, $offset:expr) => {{
            let pairs = _mm256_maddubs_epi16($values, pair_mul);
            let groups = _mm256_madd_epi16(pairs, quad_mul);
            let packed = _mm256_shuffle_epi8(groups, shuffle);
            let hi = _mm256_extracti128_si256::<1>(packed);
            // SAFETY: writes strictly 24 bytes at `$offset..$offset+24`.
            unsafe {
                let dst = output.as_mut_ptr().add($offset);
                _mm_storeu_si128(dst.cast(), _mm256_castsi256_si128(packed));
                _mm_storel_epi64(dst.add(12).cast(), hi);
                (dst.add(20) as *mut i32).write_unaligned(_mm_extract_epi32::<2>(hi));
            }
        }};
    }
    macro_rules! store_at_next {
        ($values:expr, $offset:expr) => {{
            let pairs = _mm256_maddubs_epi16($values, pair_mul);
            let groups = _mm256_madd_epi16(pairs, quad_mul);
            let packed = _mm256_shuffle_epi8(groups, shuffle);
            // SAFETY: four extra bytes spill into the next block's output,
            // which is overwritten by a later full block or the overlap block.
            unsafe {
                let dst = output.as_mut_ptr().add($offset);
                _mm_storeu_si128(dst.cast(), _mm256_castsi256_si128(packed));
                _mm_storeu_si128(dst.add(12).cast(), _mm256_extracti128_si256::<1>(packed));
            }
        }};
    }

    let blocks = input.len() / 32;
    let rem = input.len() % 32;
    let mut block = start_block;
    while block < blocks {
        let (values, bad) = translate_at!(block * 32);
        if _mm256_testz_si256(bad, bad) == 0 {
            return Err(block * 32 + unsafe { first_bad_lane256(bad) });
        }
        if block + 1 < blocks || rem >= 8 {
            store_at_next!(values, block * 24);
        } else {
            store_at_exact!(values, block * 24);
        }
        block += 1;
    }
    if rem != 0 {
        let start = input.len() - 32;
        let (values, bad) = translate_at!(start);
        if _mm256_testz_si256(bad, bad) == 0 {
            return Err(start + unsafe { first_bad_lane256(bad) });
        }
        store_at_exact!(values, start / 4 * 3);
    }
    Ok(input.len() / 4 * 3)
}

/// Decode a whitespace-free prefix whose length is a multiple of four and at
/// least 32. Uses the 4-block assembly loop for the `128`-byte-aligned head
/// and De Morgan AVX2 plus an optional overlapping block for the remainder.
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
    let start_block = if input.len() >= 128 {
        let groups = input.len() / 128;
        let head_in = groups * 128;
        let head_out = groups * 96;
        let has_slack = output.len() >= head_out + 4;
        // SAFETY: AVX2 is available, `head_in <= input.len()`, and `head_out`
        // (+ 4 if `has_slack`) fits inside `output`.
        let status = unsafe {
            decode_bulk4(
                input.as_ptr(),
                output.as_mut_ptr().cast(),
                groups,
                alphabet,
                has_slack,
                streaming,
            )
        };
        if status != usize::MAX {
            return Err(first_invalid(&input[..head_in], alphabet));
        }
        if head_in == input.len() {
            return Ok(head_out);
        }
        groups * 4
    } else {
        0usize
    };
    match alphabet {
        Alphabet::Standard => unsafe { decode_any_tail::<false>(input, output, start_block) },
        Alphabet::UrlSafe => unsafe { decode_any_tail::<true>(input, output, start_block) },
    }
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

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode_blocks_tail<const URL: bool>(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
    mut block: usize,
    blocks: usize,
) -> Result<usize, usize> {
    let low_table = if URL {
        &URL_MEMBERSHIP
    } else {
        &STANDARD_MEMBERSHIP
    };
    let roll = if URL {
        &ROLL_URL_SPLIT
    } else {
        &ROLL_STD_MINUB
    };
    // SAFETY: these arrays contain 16 bytes, exactly the size of the loads.
    let low_lut =
        unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(low_table.as_ptr().cast())) };
    let roll_lut = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(roll.as_ptr().cast())) };
    let high_lut =
        unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(HIGH_LUT_DM.as_ptr().cast())) };
    let mask15 = _mm256_set1_epi8(15);
    let extra = _mm256_set1_epi8(if URL { 94 } else { 63 });
    let pair_mul = _mm256_set1_epi16(0x0140);
    let quad_mul = _mm256_set1_epi32(0x0001_1000);
    let shuffle = _mm256_setr_epi8(
        2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1, 2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13,
        12, -1, -1, -1, -1,
    );

    macro_rules! translate {
        ($block:expr) => {{
            // SAFETY: the caller ensures `$block` is a complete 32-byte block.
            let bytes = unsafe { _mm256_loadu_si256(input.as_ptr().add($block * 32).cast()) };
            let high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask15);
            let bad = _mm256_andnot_si256(
                _mm256_shuffle_epi8(low_lut, bytes),
                _mm256_shuffle_epi8(high_lut, high),
            );
            let values = if URL {
                let index = _mm256_sub_epi8(high, _mm256_cmpgt_epi8(bytes, extra));
                _mm256_add_epi8(bytes, _mm256_shuffle_epi8(roll_lut, index))
            } else {
                let raw = _mm256_add_epi8(bytes, _mm256_shuffle_epi8(roll_lut, high));
                _mm256_min_epu8(raw, extra)
            };
            (values, bad)
        }};
    }
    macro_rules! pack_store {
        ($values:expr, $block:expr, $next:expr) => {{
            let pairs = _mm256_maddubs_epi16($values, pair_mul);
            let groups = _mm256_madd_epi16(pairs, quad_mul);
            let packed = _mm256_shuffle_epi8(groups, shuffle);
            let out = $block * 24;
            if $next {
                // SAFETY: the next output block exists, so both stores fit.
                unsafe {
                    let dst = output.as_mut_ptr().add(out);
                    _mm_storeu_si128(dst.cast(), _mm256_castsi256_si128(packed));
                    _mm_storeu_si128(dst.add(12).cast(), _mm256_extracti128_si256::<1>(packed));
                }
            } else {
                let hi = _mm256_extracti128_si256::<1>(packed);
                // SAFETY: writes strictly 24 bytes at `out..out+24`.
                unsafe {
                    let dst = output.as_mut_ptr().add(out);
                    _mm_storeu_si128(dst.cast(), _mm256_castsi256_si128(packed));
                    _mm_storel_epi64(dst.add(12).cast(), hi);
                    (dst.add(20) as *mut i32).write_unaligned(_mm_extract_epi32::<2>(hi));
                }
            }
        }};
    }
    macro_rules! check_errors {
        ($e0:expr, $e1:expr, $block:expr) => {{
            let errors = _mm256_or_si256($e0, $e1);
            if _mm256_testz_si256(errors, errors) == 0 {
                if _mm256_testz_si256($e0, $e0) == 0 {
                    return Err($block * 32 + unsafe { first_bad_lane256($e0) });
                }
                return Err(($block + 1) * 32 + unsafe { first_bad_lane256($e1) });
            }
        }};
    }

    if blocks - block >= 2 {
        let (mut p0, e0) = translate!(block);
        let (mut p1, e1) = translate!(block + 1);
        check_errors!(e0, e1, block);
        macro_rules! pair_step {
            ($block:expr) => {{
                let (v0, e0) = translate!($block);
                let (v1, e1) = translate!($block + 1);
                check_errors!(e0, e1, $block);
                pack_store!(p0, $block - 2, true);
                pack_store!(p1, $block - 1, true);
                p0 = v0;
                p1 = v1;
            }};
        }
        block += 2;
        let prefetch_end = input.len().saturating_sub(2080) / 32;
        while block < prefetch_end && blocks - block >= 2 {
            // SAFETY: `block < prefetch_end` proves the prefetch line is in bounds.
            unsafe {
                _mm_prefetch(input.as_ptr().add(block * 32 + 2048).cast(), _MM_HINT_T0);
            }
            pair_step!(block);
            block += 2;
        }
        while blocks - block >= 2 {
            pair_step!(block);
            block += 2;
        }
        pack_store!(p0, block - 2, true);
        pack_store!(p1, block - 1, block < blocks);
    }
    for block in block..blocks {
        let (values, bad) = translate!(block);
        if _mm256_testz_si256(bad, bad) == 0 {
            return Err(block * 32 + unsafe { first_bad_lane256(bad) });
        }
        pack_store!(values, block, false);
    }
    Ok(blocks * 32)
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
    let blocks = input.len() / 32;
    // Dispatch the 4-block assembly loop BEFORE materializing any Rust-side
    // vector constants so exact multiples of 128 bytes skip dead setup.
    let block = if blocks >= 4 {
        let groups = blocks / 4;
        let has_slack = groups * 4 < blocks || output.len() >= groups * 96 + 4;
        // SAFETY: AVX2 is guaranteed; `groups * 128` input bytes and
        // `groups * 96` output bytes are in bounds (plus 4 bytes if `has_slack`).
        let status = unsafe {
            decode_bulk4(
                input.as_ptr(),
                output.as_mut_ptr().cast(),
                groups,
                alphabet,
                has_slack,
                streaming,
            )
        };
        if status == usize::MAX - 1 {
            return Err(first_invalid(input, alphabet));
        }
        if status != usize::MAX {
            return Err(status);
        }
        let done = groups * 4;
        if done == blocks {
            return Ok(blocks * 32);
        }
        done
    } else {
        0usize
    };
    match alphabet {
        Alphabet::Standard => unsafe { decode_blocks_tail::<false>(input, output, block, blocks) },
        Alphabet::UrlSafe => unsafe { decode_blocks_tail::<true>(input, output, block, blocks) },
    }
}
