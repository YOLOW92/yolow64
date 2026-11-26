//! AVX2 whitespace detection and filtering kernels.
//!
//! Uses Langdale & Lemire's `simdjson` (VLDB 2019) single-`vpshufb` nibble LUT
//! to classify ASCII space (`0x20`), tab (`0x09`), LF (`0x0A`), and CR (`0x0D`)
//! in 2 vector instructions (`vpshufb` + `vpcmpeqb`) instead of 7 (`4×cmpeq + 3×or`),
//! paired with branchless 8-byte `pshufb` compaction.

use std::arch::x86_64::*;
use std::mem::MaybeUninit;

const fn compaction_table() -> [[u8; 8]; 256] {
    let mut table = [[0u8; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut out = 0usize;
        let mut i = 0usize;
        while i < 8 {
            if mask & (1 << i) == 0 {
                table[mask][out] = i as u8;
                out += 1;
            }
            i += 1;
        }
        while out < 8 {
            table[mask][out] = 0x80;
            out += 1;
        }
        mask += 1;
    }
    table
}

const fn compaction_counts() -> [u8; 256] {
    let mut table = [0u8; 256];
    let mut mask = 0usize;
    while mask < 256 {
        table[mask] = 8 - (mask as u8).count_ones() as u8;
        mask += 1;
    }
    table
}

static COMPACTION: [[u8; 8]; 256] = compaction_table();
static COMPACTION_COUNT: [u8; 256] = compaction_counts();

/// Build the 256-bit nibble classification table for `{' ', '\t', '\n', '\r'}`.
/// For every byte `b in 0..=255`, `vpshufb(ws_lut, b) == b` iff `b` is one of
/// those four ASCII whitespace bytes.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn ws_lut() -> __m256i {
    _mm256_setr_epi8(
        0x20, 0, 0, 0, 0, 0, 0, 0, 0, 0x09, 0x0a, 0, 0, 0x0d, 0, 0, //
        0x20, 0, 0, 0, 0, 0, 0, 0, 0, 0x09, 0x0a, 0, 0, 0x0d, 0, 0,
    )
}

/// Returns the first `=` byte, and (when `whitespace` is true) the first
/// ASCII space, tab, CR or LF. Used by the streaming decoder to decide whether
/// a chunk can take the bulk path without a scalar pre-scan.
///
/// # Safety
/// AVX2 must be available.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn first_special(input: &[u8], whitespace: bool) -> Option<usize> {
    let eq = _mm256_set1_epi8(b'=' as i8);
    let mut at = 0usize;
    if !whitespace {
        while input.len() - at >= 64 {
            // SAFETY: loop condition guarantees 64 readable bytes.
            let b0 = unsafe { _mm256_loadu_si256(input.as_ptr().add(at).cast()) };
            let b1 = unsafe { _mm256_loadu_si256(input.as_ptr().add(at + 32).cast()) };
            let m0 = _mm256_cmpeq_epi8(b0, eq);
            let m1 = _mm256_cmpeq_epi8(b1, eq);
            let any = _mm256_or_si256(m0, m1);
            if _mm256_testz_si256(any, any) == 0 {
                let k0 = _mm256_movemask_epi8(m0) as u32;
                if k0 != 0 {
                    return Some(at + k0.trailing_zeros() as usize);
                }
                let k1 = _mm256_movemask_epi8(m1) as u32;
                return Some(at + 32 + k1.trailing_zeros() as usize);
            }
            at += 64;
        }
        while input.len() - at >= 32 {
            // SAFETY: loop condition guarantees 32 readable bytes.
            let bytes = unsafe { _mm256_loadu_si256(input.as_ptr().add(at).cast()) };
            let mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(bytes, eq)) as u32;
            if mask != 0 {
                return Some(at + mask.trailing_zeros() as usize);
            }
            at += 32;
        }
    } else {
        let lut = unsafe { ws_lut() };
        while input.len() - at >= 64 {
            // SAFETY: loop condition guarantees 64 readable bytes.
            let b0 = unsafe { _mm256_loadu_si256(input.as_ptr().add(at).cast()) };
            let b1 = unsafe { _mm256_loadu_si256(input.as_ptr().add(at + 32).cast()) };
            let m0 = _mm256_or_si256(
                _mm256_cmpeq_epi8(b0, eq),
                _mm256_cmpeq_epi8(b0, _mm256_shuffle_epi8(lut, b0)),
            );
            let m1 = _mm256_or_si256(
                _mm256_cmpeq_epi8(b1, eq),
                _mm256_cmpeq_epi8(b1, _mm256_shuffle_epi8(lut, b1)),
            );
            let any = _mm256_or_si256(m0, m1);
            if _mm256_testz_si256(any, any) == 0 {
                let k0 = _mm256_movemask_epi8(m0) as u32;
                if k0 != 0 {
                    return Some(at + k0.trailing_zeros() as usize);
                }
                let k1 = _mm256_movemask_epi8(m1) as u32;
                return Some(at + 32 + k1.trailing_zeros() as usize);
            }
            at += 64;
        }
        while input.len() - at >= 32 {
            // SAFETY: loop condition guarantees 32 readable bytes.
            let bytes = unsafe { _mm256_loadu_si256(input.as_ptr().add(at).cast()) };
            let matches = _mm256_or_si256(
                _mm256_cmpeq_epi8(bytes, eq),
                _mm256_cmpeq_epi8(bytes, _mm256_shuffle_epi8(lut, bytes)),
            );
            let mask = _mm256_movemask_epi8(matches) as u32;
            if mask != 0 {
                return Some(at + mask.trailing_zeros() as usize);
            }
            at += 32;
        }
    }
    for (i, &b) in input[at..].iter().enumerate() {
        if b == b'=' || (whitespace && matches!(b, b' ' | b'\t' | b'\r' | b'\n')) {
            return Some(at + i);
        }
    }
    None
}

/// Copies a prefix into `output`, omitting space, tab, CR and LF.
///
/// # Safety
/// AVX2 must be available. The returned output prefix is initialized.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn filter_whitespace(
    input: &[u8],
    output: &mut [MaybeUninit<u8>],
) -> (usize, usize) {
    // Consuming at most output.len() bytes guarantees room even if no bytes
    // are removed; input and output are disjoint safe references.
    let count = input.len().min(output.len());
    let (mut read, mut written) = (0, 0);
    let lut = unsafe { ws_lut() };
    while count - read >= 32 {
        // SAFETY: the loop ensures 32 readable input bytes remain.
        let bytes = unsafe { _mm256_loadu_si256(input.as_ptr().add(read).cast()) };
        let matches = _mm256_cmpeq_epi8(bytes, _mm256_shuffle_epi8(lut, bytes));
        let mut mask = _mm256_movemask_epi8(matches) as u32;
        if mask == 0 {
            // SAFETY: at most `read` bytes were written so far, and the
            // 32-byte destination lies within the `count`-byte output prefix.
            unsafe { _mm256_storeu_si256(output.as_mut_ptr().add(written).cast(), bytes) };
            written += 32;
        } else if output.len() - written >= 32 {
            // Branchless 8-byte compaction directly from the already-loaded
            // YMM register (no redundant input loads, no branch mispredicts).
            let lo128 = _mm256_castsi256_si128(bytes);
            let hi128 = _mm256_extracti128_si256::<1>(bytes);
            let chunks = [
                lo128,
                _mm_srli_si128::<8>(lo128),
                hi128,
                _mm_srli_si128::<8>(hi128),
            ];
            for (lane, chunk) in chunks.into_iter().enumerate() {
                let lane_mask = ((mask >> (lane * 8)) & 0xff) as usize;
                // SAFETY: `lane_mask < 256` and COMPACTION entries are 8 bytes.
                let shuffle = unsafe { _mm_loadl_epi64(COMPACTION.as_ptr().add(lane_mask).cast()) };
                let packed = _mm_shuffle_epi8(chunk, shuffle);
                // SAFETY: at least 32 bytes remain in output and each lane
                // writes 8 bytes within the 32-byte reservation.
                unsafe {
                    _mm_storel_epi64(output.as_mut_ptr().add(written).cast(), packed);
                }
                written += COMPACTION_COUNT[lane_mask] as usize;
            }
        } else {
            // Near the end of the caller's output there may not be room for
            // an eight-byte store. Fall back to exact copies.
            let mut start = 0;
            while mask != 0 {
                let end = mask.trailing_zeros() as usize;
                let len = end - start;
                // SAFETY: both ranges fit inside the current 32-byte input
                // block and the output prefix; the slices cannot overlap.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        input.as_ptr().add(read + start),
                        output.as_mut_ptr().add(written).cast::<u8>(),
                        len,
                    );
                }
                written += len;
                start = end + 1;
                mask &= mask - 1;
            }
            let len = 32 - start;
            // SAFETY: the remaining suffix is within the current block and
            // the output prefix; the slices cannot overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    input.as_ptr().add(read + start),
                    output.as_mut_ptr().add(written).cast::<u8>(),
                    len,
                );
            }
            written += len;
        }
        read += 32;
    }
    for &byte in &input[read..count] {
        if !matches!(byte, b' ' | b'\t' | b'\r' | b'\n') {
            output[written].write(byte);
            written += 1;
        }
    }
    (count, written)
}
