//! Base64 validation and decoding methods.

use std::mem::MaybeUninit;

#[cfg(target_arch = "x86_64")]
use crate::avx2;
#[cfg(target_arch = "x86_64")]
use crate::avx512;
#[cfg(target_arch = "aarch64")]
use crate::cpu::neon_available;
#[cfg(target_arch = "x86_64")]
use crate::cpu::{X86Simd, x86_simd};
#[cfg(target_arch = "aarch64")]
use crate::neon;
use crate::tables::{STANDARD_DEC_SHIFT, STANDARD_DECODE_TABLE, URL_DEC_SHIFT, URL_DECODE_TABLE};
use crate::{Alphabet, Codec, Error, maybe_uninit_slice};

impl Codec {
    #[inline]
    pub(crate) fn value(self, b: u8, offset: usize) -> Result<u8, Error> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' if self.alphabet == Alphabet::Standard => Ok(62),
            b'/' if self.alphabet == Alphabet::Standard => Ok(63),
            b'-' if self.alphabet == Alphabet::UrlSafe => Ok(62),
            b'_' if self.alphabet == Alphabet::UrlSafe => Ok(63),
            _ => Err(Error::InvalidByte { byte: b, offset }),
        }
    }

    #[inline]
    pub(crate) fn whitespace(self, b: u8) -> bool {
        self.ignore_whitespace && matches!(b, b' ' | b'\t' | b'\r' | b'\n')
    }

    #[inline]
    pub(crate) fn allocation_len(self, input: &[u8]) -> Result<usize, Error> {
        if self.ignore_whitespace {
            return self.validate(input);
        }
        // Rule 2: for an unbroken base64 string, length and final padding
        // determine the exact result size. Validation still happens during
        // decoding; this calculation never treats guessed content as valid.
        let len = input.len();
        let tail = match len % 4 {
            0 => 0,
            1 => return Err(Error::InvalidLength),
            2 => 1,
            _ => 2,
        };
        let padding = if self.padding && len.is_multiple_of(4) {
            input
                .iter()
                .rev()
                .take(2)
                .take_while(|&&b| b == b'=')
                .count()
        } else {
            0
        };
        (len / 4 * 3 + tail)
            .checked_sub(padding)
            .ok_or(Error::InvalidPadding)
    }

    /// Validate input and return its exact decoded length.
    pub fn validate(self, input: &[u8]) -> Result<usize, Error> {
        #[cfg(target_arch = "x86_64")]
        if !self.ignore_whitespace && input.len() >= 32 {
            let simd = x86_simd();
            if simd >= X86Simd::Avx2 {
                let mut end = input.len();
                let mut pads = 0usize;
                while end > 0 && pads < 2 && input[end - 1] == b'=' {
                    pads += 1;
                    end -= 1;
                }
                let shape_ok = if self.padding {
                    input.len().is_multiple_of(4)
                        && matches!((end % 4, pads), (0, 0) | (2, 2) | (3, 1))
                } else {
                    pads == 0 && end % 4 != 1
                };
                if shape_ok {
                    let (bulk, bulk_ok) = if simd >= X86Simd::Avx512Vbmi && end >= 64 {
                        let b = end / 64 * 64;
                        // SAFETY: AVX-512 VBMI detected above and `b <= end <= input.len()`.
                        (b, unsafe {
                            avx512::validate_vbmi_bulk(&input[..b], self.alphabet)
                        })
                    } else if simd == X86Simd::Avx512Bw && end >= 512 {
                        let b = end / 256 * 256;
                        // SAFETY: AVX-512 BW/VL detected above and `b <= end <= input.len()`.
                        (b, unsafe {
                            avx512::validate_bw_bulk(&input[..b], self.alphabet)
                        })
                    } else {
                        let b = end / 32 * 32;
                        // SAFETY: AVX2 detected above and `b <= end <= input.len()`.
                        (
                            b,
                            b == 0 || unsafe { avx2::validate_bulk(&input[..b], self.alphabet) },
                        )
                    };
                    if bulk_ok {
                        let table = match self.alphabet {
                            Alphabet::Standard => &STANDARD_DECODE_TABLE,
                            Alphabet::UrlSafe => &URL_DECODE_TABLE,
                        };
                        let mut ok = true;
                        let mut last = 0u8;
                        for &b in &input[bulk..end] {
                            let v = table[b as usize];
                            if v == 0xff {
                                ok = false;
                                break;
                            }
                            last = v;
                        }
                        let rem = end % 4;
                        if ok && !((rem == 2 && last & 15 != 0) || (rem == 3 && last & 3 != 0)) {
                            return Ok(end / 4 * 3
                                + match rem {
                                    2 => 1,
                                    3 => 2,
                                    _ => 0,
                                });
                        }
                    }
                    return self.validate_scalar(input);
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        if !self.ignore_whitespace && input.len() >= 16 && neon_available() {
            let mut end = input.len();
            let mut pads = 0usize;
            while end > 0 && pads < 2 && input[end - 1] == b'=' {
                pads += 1;
                end -= 1;
            }
            let shape_ok = if self.padding {
                input.len().is_multiple_of(4) && matches!((end % 4, pads), (0, 0) | (2, 2) | (3, 1))
            } else {
                pads == 0 && end % 4 != 1
            };
            if shape_ok {
                let bulk = end / 16 * 16;
                // SAFETY: NEON detected above and `bulk <= end <= input.len()`.
                let bulk_ok =
                    bulk == 0 || unsafe { neon::validate_bulk(&input[..bulk], self.alphabet) };
                if bulk_ok {
                    let table = match self.alphabet {
                        Alphabet::Standard => &STANDARD_DECODE_TABLE,
                        Alphabet::UrlSafe => &URL_DECODE_TABLE,
                    };
                    let mut ok = true;
                    let mut last = 0u8;
                    for &b in &input[bulk..end] {
                        let v = table[b as usize];
                        if v == 0xff {
                            ok = false;
                            break;
                        }
                        last = v;
                    }
                    let rem = end % 4;
                    if ok && !((rem == 2 && last & 15 != 0) || (rem == 3 && last & 3 != 0)) {
                        return Ok(end / 4 * 3
                            + match rem {
                                2 => 1,
                                3 => 2,
                                _ => 0,
                            });
                    }
                }
                return self.validate_scalar(input);
            }
        }
        self.validate_scalar(input)
    }

    fn validate_scalar(self, input: &[u8]) -> Result<usize, Error> {
        let mut count = 0usize;
        let mut pads = 0usize;
        let mut last = 0u8;
        for (offset, &b) in input.iter().enumerate() {
            if self.whitespace(b) {
                continue;
            }
            if b == b'=' {
                if !self.padding {
                    return Err(Error::InvalidPadding);
                }
                pads += 1;
                if pads > 2 {
                    return Err(Error::InvalidPadding);
                }
            } else {
                if pads != 0 {
                    return Err(Error::InvalidPadding);
                }
                last = self.value(b, offset)?;
                count += 1;
            }
        }
        let rem = count % 4;
        if rem == 1 {
            return Err(Error::InvalidLength);
        }
        if self.padding {
            let expected = match rem {
                0 => 0,
                2 => 2,
                3 => 1,
                _ => unreachable!(),
            };
            if pads != expected {
                return Err(Error::InvalidPadding);
            }
        }
        if (rem == 2 && last & 15 != 0) || (rem == 3 && last & 3 != 0) {
            return Err(Error::InvalidPadding);
        }
        // 规律 2：完整 4 字符输出 3 字节；尾部长度精确可知。
        Ok(count / 4 * 3
            + match rem {
                2 => 1,
                3 => 2,
                _ => 0,
            })
    }

    /// Decode into a caller-provided buffer. On error it may contain a partial result.
    ///
    /// This is the default in-memory policy: the output stays cacheable below
    /// the last-level-cache crossover, which is best when the caller reuses or
    /// rereads the buffer.
    #[inline(always)]
    pub fn decode(self, input: &[u8], output: &mut [u8]) -> Result<usize, Error> {
        self.decode_into_uninit(input, maybe_uninit_slice(output))
    }

    /// Decode into an uninitialized caller-provided buffer. On error the buffer
    /// may contain a partial result.
    ///
    /// Identical to [`Codec::decode`] without requiring the caller to zero-fill
    /// `output` beforehand (e.g. `Vec::spare_capacity_mut()` or `[MaybeUninit<u8>; N]`).
    #[inline(always)]
    pub fn decode_into_uninit(
        self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
    ) -> Result<usize, Error> {
        #[cfg(target_arch = "x86_64")]
        if self.padding && !self.ignore_whitespace && input.len() >= 12 {
            let simd = x86_simd();
            if simd >= X86Simd::Avx512Vbmi {
                match input.len() {
                    12 if input[11] == b'=' && input[10] != b'=' => {
                        // SAFETY: AVX-512 VBMI detected and trailing padding checked.
                        return unsafe { avx512::decode12(input, output, self.alphabet) };
                    }
                    16 if input[15] != b'=' => {
                        // SAFETY: AVX-512 VBMI detected; 16-byte input.
                        return unsafe { avx512::decode16(input, output, self.alphabet) };
                    }
                    24 if input[22..24] == *b"==" => {
                        // SAFETY: AVX-512 VBMI detected and trailing padding checked.
                        return unsafe { avx512::decode24(input, output, self.alphabet) };
                    }
                    32 if input[31] != b'=' => {
                        // SAFETY: AVX-512 VBMI detected; 32-byte input.
                        return unsafe { avx512::decode32(input, output, self.alphabet) };
                    }
                    44 if input[43] == b'=' && input[42] != b'=' => {
                        // SAFETY: AVX-512 VBMI detected and trailing padding checked.
                        return unsafe { avx512::decode44(input, output, self.alphabet) };
                    }
                    64 if input[63] != b'=' => {
                        // SAFETY: AVX-512 VBMI detected; 64-byte input.
                        return unsafe { avx512::decode64(input, output, self.alphabet) };
                    }
                    88 if input[86..88] == *b"==" => {
                        // SAFETY: AVX-512 VBMI detected and trailing padding checked.
                        return unsafe { avx512::decode88(input, output, self.alphabet) };
                    }
                    128 if input[127] != b'=' => {
                        // SAFETY: AVX-512 VBMI detected; 128-byte input.
                        return unsafe { avx512::decode128(input, output, self.alphabet) };
                    }
                    172 if input[171] == b'=' && input[170] != b'=' => {
                        // SAFETY: AVX-512 VBMI detected and trailing padding checked.
                        return unsafe { avx512::decode172(input, output, self.alphabet) };
                    }
                    n if n >= 64 && n.is_multiple_of(4) => {
                        let pad_mode = if input[n - 1] != b'=' {
                            0
                        } else if input[n - 2] != b'=' {
                            1
                        } else {
                            2
                        };
                        // SAFETY: AVX-512 VBMI detected; `n >= 64`, `n % 4 == 0`, trailing `=` checked.
                        return unsafe {
                            avx512::decode_vbmi_full(input, output, self.alphabet, false, pad_mode)
                        };
                    }
                    n if n >= 64 => {
                        return self.decode_strict_avx512_vbmi_with(input, output, false);
                    }
                    n if n >= 32 => {
                        return self.decode_strict_avx2_with(input, output, false);
                    }
                    _ => {}
                }
            } else if simd >= X86Simd::Avx2 {
                match input.len() {
                    12 if input[11] == b'=' && input[10] != b'=' => {
                        // SAFETY: AVX2 is available and trailing padding was checked.
                        return unsafe { avx2::decode12(input, output, self.alphabet) };
                    }
                    16 if input[15] != b'=' => {
                        // SAFETY: AVX2 detected; input is one 16-byte block.
                        return unsafe { avx2::decode16(input, output, self.alphabet) };
                    }
                    24 if input[22..24] == *b"==" => {
                        // SAFETY: AVX2 is available and trailing padding was checked.
                        return unsafe { avx2::decode24(input, output, self.alphabet) };
                    }
                    32 if input[31] != b'=' => {
                        // SAFETY: AVX2 detected; input is one 32-byte block.
                        return unsafe { avx2::decode32(input, output, self.alphabet) };
                    }
                    44 if input[43] == b'=' && input[42] != b'=' => {
                        // SAFETY: AVX2 is available and trailing padding was checked.
                        return unsafe { avx2::decode44(input, output, self.alphabet) };
                    }
                    64 if input[63] != b'=' => {
                        // SAFETY: AVX2 detected; input is two 32-byte blocks.
                        return unsafe { avx2::decode64(input, output, self.alphabet) };
                    }
                    88 if input[86..88] == *b"==" => {
                        // SAFETY: AVX2 is available and trailing padding was checked.
                        return unsafe { avx2::decode88(input, output, self.alphabet) };
                    }
                    128 if input[127] != b'=' => {
                        // SAFETY: AVX2 detected; input is four 32-byte blocks.
                        return unsafe { avx2::decode128(input, output, self.alphabet) };
                    }
                    172 if input[171] == b'=' && input[170] != b'=' => {
                        // SAFETY: AVX2 is available and trailing padding was checked.
                        return unsafe { avx2::decode172(input, output, self.alphabet) };
                    }
                    n if n >= 512 && simd == X86Simd::Avx512Bw => {
                        return self.decode_strict_avx512_bw_with(input, output, false);
                    }
                    n if n >= 48 && n.is_multiple_of(4) => {
                        let pad_mode = if input[n - 1] != b'=' {
                            0
                        } else if input[n - 2] != b'=' {
                            1
                        } else {
                            2
                        };
                        // SAFETY: AVX2 detected, `n >= 48`, `n % 4 == 0`, trailing `=` checked.
                        return unsafe {
                            avx2::decode_any_full(input, output, self.alphabet, false, pad_mode)
                        };
                    }
                    n if n >= 32 => {
                        // Bypass `decode_uninit_with` so arbitrary non-pow2 lengths
                        // avoid repeating the whitespace/short dispatch checks.
                        return self.decode_strict_avx2_with(input, output, false);
                    }
                    _ => {}
                }
            }
        }
        self.decode_uninit_with(input, output, false)
    }

    /// Decode into a raw caller-provided pointer while retaining 100% strict
    /// RFC 4648 validation.
    ///
    /// Skips output-slice initialization and caller capacity checks. Returns the
    /// exact number of decoded bytes written on success, or the exact [`Error`]
    /// on malformed input (on error the buffer may contain partial output).
    ///
    /// # Safety
    /// - When `input` is non-empty, `output` must be valid for writes of at least
    ///   the decoded length — or `input.len() / 4 * 3 + 2` bytes when `input` is
    ///   not pre-validated — because SIMD decoders validate concurrently while writing.
    /// - The output memory range must not overlap `input`.
    #[inline]
    pub unsafe fn decode_unchecked(self, input: &[u8], output: *mut u8) -> Result<usize, Error> {
        if input.is_empty() {
            return Ok(0);
        }
        #[cfg(target_arch = "x86_64")]
        if self.padding && !self.ignore_whitespace && input.len() >= 12 {
            let simd = x86_simd();
            if simd >= X86Simd::Avx2 {
                macro_rules! dispatch_dec_unchecked {
                    ($out_len:expr, $f512:path, $f2:path) => {{
                        let out = unsafe {
                            std::slice::from_raw_parts_mut(
                                output.cast::<MaybeUninit<u8>>(),
                                $out_len,
                            )
                        };
                        return if simd >= X86Simd::Avx512Vbmi {
                            unsafe { $f512(input, out, self.alphabet) }
                        } else {
                            unsafe { $f2(input, out, self.alphabet) }
                        };
                    }};
                }
                match input.len() {
                    12 if input[11] == b'=' && input[10] != b'=' => {
                        dispatch_dec_unchecked!(8, avx512::decode12, avx2::decode12);
                    }
                    16 if input[15] != b'=' => {
                        dispatch_dec_unchecked!(12, avx512::decode16, avx2::decode16);
                    }
                    24 if input[22..24] == *b"==" => {
                        dispatch_dec_unchecked!(16, avx512::decode24, avx2::decode24);
                    }
                    32 if input[31] != b'=' => {
                        dispatch_dec_unchecked!(24, avx512::decode32, avx2::decode32);
                    }
                    44 if input[43] == b'=' && input[42] != b'=' => {
                        dispatch_dec_unchecked!(32, avx512::decode44, avx2::decode44);
                    }
                    64 if input[63] != b'=' => {
                        dispatch_dec_unchecked!(48, avx512::decode64, avx2::decode64);
                    }
                    88 if input[86..88] == *b"==" => {
                        dispatch_dec_unchecked!(64, avx512::decode88, avx2::decode88);
                    }
                    128 if input[127] != b'=' => {
                        dispatch_dec_unchecked!(96, avx512::decode128, avx2::decode128);
                    }
                    172 if input[171] == b'=' && input[170] != b'=' => {
                        dispatch_dec_unchecked!(128, avx512::decode172, avx2::decode172);
                    }
                    n if n >= 64 && n.is_multiple_of(4) && simd >= X86Simd::Avx512Vbmi => {
                        let pad_mode = if input[n - 1] != b'=' {
                            0
                        } else if input[n - 2] != b'=' {
                            1
                        } else {
                            2
                        };
                        let out_len = n / 4 * 3 - pad_mode;
                        let out = unsafe {
                            std::slice::from_raw_parts_mut(
                                output.cast::<MaybeUninit<u8>>(),
                                out_len,
                            )
                        };
                        return unsafe {
                            avx512::decode_vbmi_full(input, out, self.alphabet, false, pad_mode)
                        };
                    }
                    n if n >= 48 && n.is_multiple_of(4) && (simd == X86Simd::Avx2 || n < 512) => {
                        let pad_mode = if input[n - 1] != b'=' {
                            0
                        } else if input[n - 2] != b'=' {
                            1
                        } else {
                            2
                        };
                        let out_len = n / 4 * 3 - pad_mode;
                        let out = unsafe {
                            std::slice::from_raw_parts_mut(
                                output.cast::<MaybeUninit<u8>>(),
                                out_len,
                            )
                        };
                        return unsafe {
                            avx2::decode_any_full(input, out, self.alphabet, false, pad_mode)
                        };
                    }
                    _ => {}
                }
            }
        }
        let exact_len = match self.allocation_len(input) {
            Ok(n) => n,
            Err(err) if self.ignore_whitespace => return Err(err),
            Err(_) => return self.validate_scalar(input),
        };
        if exact_len == 0 {
            return Ok(0);
        }
        // SAFETY: `exact_len` is the exact decoded byte count; caller guarantees
        // `output` is valid and non-overlapping for at least `exact_len` bytes.
        let out =
            unsafe { std::slice::from_raw_parts_mut(output.cast::<MaybeUninit<u8>>(), exact_len) };
        self.decode_uninit_with(input, out, false)
    }

    /// Decode `len` bytes from raw pointer `src` into raw pointer `dst` with
    /// full RFC 4648 validation.
    ///
    /// If `len == 0`, returns `Ok(0)` without dereferencing `src` or `dst`.
    ///
    /// # Safety
    /// - When `len > 0`, `src` must be valid for reads of `len` bytes.
    /// - When `len > 0`, `dst` must be valid for writes of at least the decoded
    ///   length — or `len / 4 * 3 + 2` bytes when the input is not pre-validated —
    ///   and must not overlap `src..src+len`.
    #[inline]
    pub unsafe fn decode_raw(
        self,
        src: *const u8,
        len: usize,
        dst: *mut u8,
    ) -> Result<usize, Error> {
        if len == 0 {
            return Ok(0);
        }
        // SAFETY: caller guarantees `src` is valid for reads of `len` bytes.
        let input = unsafe { std::slice::from_raw_parts(src, len) };
        unsafe { self.decode_unchecked(input, dst) }
    }

    /// Decode for a one-shot consumer such as a file, socket or decompressor.
    ///
    /// From 4 KiB upward this uses non-temporal stores on x86-64 AVX2 and
    /// AVX-512 VBMI for any output alignment (via Bézout modular peeling,
    /// `gcd(3, 32) = gcd(3, 64) = 1`), and on AVX-512 BW when 16-byte aligned,
    /// for whitespace-free input so the output is written once without a
    /// read-for-ownership. Use [`Codec::decode`] instead when the same output
    /// buffer is reused or immediately reread from cache.
    pub fn decode_streaming(self, input: &[u8], output: &mut [u8]) -> Result<usize, Error> {
        self.decode_uninit_with(input, maybe_uninit_slice(output), true)
    }

    #[inline]
    pub(crate) fn decode_uninit(
        self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
    ) -> Result<usize, Error> {
        self.decode_uninit_with(input, output, false)
    }

    #[inline(never)]
    pub(crate) fn decode_uninit_with(
        self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
        streaming: bool,
    ) -> Result<usize, Error> {
        // Small whitespace-bearing inputs would otherwise run a strict decode
        // over the raw prefix, fail at the first whitespace byte and then redo
        // the work after filtering. Short inputs go straight to the staging
        // path; longer ones probe the leading bytes first so whitespace-free
        // payloads still use the strict fast path.
        if self.ignore_whitespace && input.len() <= 512 {
            return self.decode_whitespace_short(input, output);
        }
        if self.ignore_whitespace
            && input[..input.len().min(128)]
                .iter()
                .any(|&byte| self.whitespace(byte))
        {
            return self.decode_whitespace(input, output);
        }
        #[cfg(target_arch = "x86_64")]
        let simd = x86_simd();
        #[cfg(target_arch = "x86_64")]
        if !self.ignore_whitespace && self.padding && input.len() >= 12 && simd >= X86Simd::Avx2 {
            if simd >= X86Simd::Avx512Vbmi {
                match input.len() {
                    12 if input[11] == b'=' && input[10] != b'=' => {
                        return unsafe { avx512::decode12(input, output, self.alphabet) };
                    }
                    24 if input[22..24] == *b"==" => {
                        return unsafe { avx512::decode24(input, output, self.alphabet) };
                    }
                    44 if input[43] == b'=' && input[42] != b'=' => {
                        return unsafe { avx512::decode44(input, output, self.alphabet) };
                    }
                    88 if input[86..88] == *b"==" => {
                        return unsafe { avx512::decode88(input, output, self.alphabet) };
                    }
                    172 if input[171] == b'=' && input[170] != b'=' => {
                        return unsafe { avx512::decode172(input, output, self.alphabet) };
                    }
                    n if n >= 64 && n.is_multiple_of(4) => {
                        let pad_mode = if input[n - 1] != b'=' {
                            0
                        } else if input[n - 2] != b'=' {
                            1
                        } else {
                            2
                        };
                        return unsafe {
                            avx512::decode_vbmi_full(
                                input,
                                output,
                                self.alphabet,
                                streaming,
                                pad_mode,
                            )
                        };
                    }
                    _ => {}
                }
            } else {
                match input.len() {
                    12 if input[11] == b'=' && input[10] != b'=' => {
                        // SAFETY: AVX2 was detected above.
                        return unsafe { avx2::decode12(input, output, self.alphabet) };
                    }
                    24 if input[22..24] == *b"==" => {
                        // SAFETY: AVX2 was detected above.
                        return unsafe { avx2::decode24(input, output, self.alphabet) };
                    }
                    44 if input[43] == b'=' && input[42] != b'=' => {
                        // SAFETY: AVX2 was detected above.
                        return unsafe { avx2::decode44(input, output, self.alphabet) };
                    }
                    88 if input[86..88] == *b"==" => {
                        // SAFETY: AVX2 was detected above.
                        return unsafe { avx2::decode88(input, output, self.alphabet) };
                    }
                    172 if input[171] == b'=' && input[170] != b'=' => {
                        // SAFETY: AVX2 was detected above.
                        return unsafe { avx2::decode172(input, output, self.alphabet) };
                    }
                    n if (simd == X86Simd::Avx2 || n < 512) && n >= 48 && n.is_multiple_of(4) => {
                        let pad_mode = if input[n - 1] != b'=' {
                            0
                        } else if input[n - 2] != b'=' {
                            1
                        } else {
                            2
                        };
                        // SAFETY: AVX2 detected, `n >= 48`, `n % 4 == 0`, trailing `=` checked.
                        return unsafe {
                            avx2::decode_any_full(input, output, self.alphabet, streaming, pad_mode)
                        };
                    }
                    _ => {}
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        if !self.ignore_whitespace && input.len() >= 64 && simd >= X86Simd::Avx512Vbmi {
            return self.decode_strict_avx512_vbmi_with(input, output, streaming);
        }
        #[cfg(target_arch = "x86_64")]
        if !self.ignore_whitespace && input.len() >= 512 && simd == X86Simd::Avx512Bw {
            return self.decode_strict_avx512_bw_with(input, output, streaming);
        }
        #[cfg(target_arch = "x86_64")]
        if !self.ignore_whitespace
            && (input.len() == 16 || input.len() >= 32)
            && simd >= X86Simd::Avx2
        {
            return self.decode_strict_avx2_with(input, output, streaming);
        }
        #[cfg(target_arch = "x86_64")]
        if input.len() >= 32 && simd >= X86Simd::Avx2 {
            // Rule 2: a block can include the final quartet only when it has
            // no padding. Otherwise leave that quartet to the scalar tail.
            let padded = input.len() >= 2 && input[input.len() - 2..].contains(&b'=');
            let tail = if padded { 4 } else { 0 };
            let use_vbmi = simd >= X86Simd::Avx512Vbmi && input.len().saturating_sub(tail) >= 64;
            let unit = if use_vbmi { 64 } else { 32 };
            let bulk_len = input.len().saturating_sub(tail) / unit * unit;
            if bulk_len < unit {
                return if self.ignore_whitespace {
                    self.decode_whitespace(input, output)
                } else {
                    self.decode_short(input, output)
                };
            }
            // Decode the at most 67-byte tail once into a small scratch area.
            // This doubles as validation and avoids a separate length pass;
            // errors keep their original byte offsets.
            let mut scratch = [MaybeUninit::<u8>::uninit(); 64];
            let tail = if self.ignore_whitespace {
                self.decode_whitespace(&input[bulk_len..], &mut scratch)
            } else {
                self.decode_short(&input[bulk_len..], &mut scratch)
            };
            let tail_len = match tail {
                Ok(n) => n,
                // The raw chunk boundary can split a quartet once whitespace
                // shifts the character grid; redo the whole input in that case.
                Err(_) if self.ignore_whitespace => {
                    return self.decode_whitespace(input, output);
                }
                Err(Error::InvalidByte { byte, offset }) => {
                    return Err(Error::InvalidByte {
                        byte,
                        offset: offset + bulk_len,
                    });
                }
                Err(err) => return Err(err),
            };
            let prefix_len = bulk_len / 4 * 3;
            let len = prefix_len + tail_len;
            if output.len() < len {
                if self.ignore_whitespace {
                    return self.decode_whitespace(input, output);
                }
                return Err(Error::OutputTooSmall);
            }
            // SAFETY: runtime detection guarantees the chosen SIMD tier, the
            // input prefix is a whole number of blocks and output has exact capacity.
            let bulk_res = if use_vbmi {
                unsafe {
                    avx512::decode_vbmi_any_with(
                        &input[..bulk_len],
                        &mut output[..prefix_len],
                        self.alphabet,
                        streaming,
                    )
                }
            } else {
                unsafe { avx2::decode_with(&input[..bulk_len], output, self.alphabet, streaming) }
            };
            if let Err(offset) = bulk_res {
                if self.ignore_whitespace {
                    return self.decode_whitespace(input, output);
                }
                return if input[offset] == b'=' {
                    Err(Error::InvalidPadding)
                } else {
                    Err(Error::InvalidByte {
                        byte: input[offset],
                        offset,
                    })
                };
            }
            // The capacity check above covers `len`; the scratch area holds
            // exactly the tail's decoded bytes.
            // SAFETY: the tail scratch is initialized for `tail_len` bytes and the
            // output region has exactly that many bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    scratch.as_ptr(),
                    output.as_mut_ptr().add(prefix_len).cast(),
                    tail_len,
                );
            }
            return Ok(len);
        }
        #[cfg(target_arch = "aarch64")]
        if input.len() >= 64 && neon_available() {
            let _ = streaming;
            let padded = input.len() >= 2 && input[input.len() - 2..].contains(&b'=');
            let tail = if padded { 4 } else { 0 };
            let bulk_len = input.len().saturating_sub(tail) / 64 * 64;
            if bulk_len >= 64 {
                // Tail length is at most 67 bytes (<= 51 decoded bytes).
                let mut scratch = [MaybeUninit::<u8>::uninit(); 64];
                let tail_res = if self.ignore_whitespace {
                    self.decode_whitespace(&input[bulk_len..], &mut scratch)
                } else {
                    self.decode_short(&input[bulk_len..], &mut scratch)
                };
                let tail_len = match tail_res {
                    Ok(n) => n,
                    Err(_) if self.ignore_whitespace => {
                        return self.decode_whitespace(input, output);
                    }
                    // Preserve exact first-offset error priority when an earlier
                    // invalid byte or padding error may also exist in `input[..bulk_len]`.
                    Err(_) => return self.decode_short_slow(input, output),
                };
                let prefix_len = bulk_len / 4 * 3;
                let len = prefix_len + tail_len;
                if output.len() < len {
                    if self.ignore_whitespace {
                        return self.decode_whitespace(input, output);
                    }
                    return Err(Error::OutputTooSmall);
                }
                // SAFETY: runtime detection guarantees NEON, `bulk_len` is a
                // whole multiple of 64 bytes, and `output` fits `prefix_len`.
                match unsafe {
                    neon::decode(&input[..bulk_len], &mut output[..prefix_len], self.alphabet)
                } {
                    Ok(consumed) => {
                        debug_assert_eq!(consumed, bulk_len);
                    }
                    Err(offset) => {
                        if self.ignore_whitespace {
                            return self.decode_whitespace(input, output);
                        }
                        return if input[offset] == b'=' {
                            Err(Error::InvalidPadding)
                        } else {
                            Err(Error::InvalidByte {
                                byte: input[offset],
                                offset,
                            })
                        };
                    }
                }
                // SAFETY: `scratch[..tail_len]` is initialized and
                // `prefix_len + tail_len == len <= output.len()`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        scratch.as_ptr(),
                        output.as_mut_ptr().add(prefix_len),
                        tail_len,
                    );
                }
                return Ok(len);
            }
        }
        let _ = streaming;
        if !self.ignore_whitespace {
            self.decode_short(input, output)
        } else {
            self.decode_scalar(input, output)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn simd_error(self, input: &[u8], offset: usize) -> Error {
        if input[offset] == b'=' {
            Error::InvalidPadding
        } else {
            Error::InvalidByte {
                byte: input[offset],
                offset,
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn decode_final_tail(self, tail: &[u8], out: &mut [MaybeUninit<u8>]) -> Result<usize, Error> {
        let table = match self.alphabet {
            Alphabet::Standard => &STANDARD_DECODE_TABLE,
            Alphabet::UrlSafe => &URL_DECODE_TABLE,
        };
        match (self.padding, tail) {
            (true, &[c0, c1, b'=', b'=']) | (false, &[c0, c1]) => {
                let a = table[c0 as usize];
                let b = table[c1 as usize];
                if (a | b) == 0xff || b & 15 != 0 {
                    return self.decode_short_slow(tail, out);
                }
                out[0].write((a << 2) | (b >> 4));
                Ok(1)
            }
            (true, &[c0, c1, c2, b'=']) | (false, &[c0, c1, c2]) => {
                let a = table[c0 as usize];
                let b = table[c1 as usize];
                let c = table[c2 as usize];
                if (a | b | c) == 0xff || c & 3 != 0 {
                    return self.decode_short_slow(tail, out);
                }
                out[0].write((a << 2) | (b >> 4));
                out[1].write((b << 4) | (c >> 2));
                Ok(2)
            }
            _ => self.decode_short_slow(tail, out),
        }
    }

    /// Strict, whitespace-free AVX-512 VBMI decode for inputs `>= 64` bytes.
    #[cfg(target_arch = "x86_64")]
    fn decode_strict_avx512_vbmi_with(
        self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
        streaming: bool,
    ) -> Result<usize, Error> {
        let Ok(len) = self.allocation_len(input) else {
            return self.decode_short_slow(input, output);
        };
        if output.len() < len {
            return Err(Error::OutputTooSmall);
        }

        let valid_end = if self.padding
            && input.len().is_multiple_of(4)
            && input.len() >= 4
            && input[input.len() - 2..].contains(&b'=')
        {
            input.len() - 4
        } else {
            input.len()
        };
        let full_end = valid_end - valid_end % 4;
        let prefix_len = full_end / 4 * 3;

        if full_end >= 64 {
            // SAFETY: runtime detection guarantees AVX-512 VBMI; `full_end` is a
            // multiple of four and at least 64, and `prefix_len` is exact.
            if let Err(offset) = unsafe {
                avx512::decode_vbmi_any_with(
                    &input[..full_end],
                    &mut output[..prefix_len],
                    self.alphabet,
                    streaming,
                )
            } {
                return Err(self.simd_error(input, offset));
            }
            if full_end != input.len() {
                self.decode_final_tail(&input[full_end..], &mut output[prefix_len..len])
                    .map_err(|err| match err {
                        Error::InvalidByte { byte, offset } => Error::InvalidByte {
                            byte,
                            offset: full_end + offset,
                        },
                        other => other,
                    })?;
            }
            Ok(len)
        } else {
            self.decode_strict_avx2_with(input, output, streaming)
        }
    }

    /// Strict, whitespace-free AVX-512 BW/VL (no-VBMI) decode for Skylake-SP
    /// and Cascade Lake on bulk inputs `>= 512` bytes.
    #[cfg(target_arch = "x86_64")]
    fn decode_strict_avx512_bw_with(
        self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
        streaming: bool,
    ) -> Result<usize, Error> {
        let Ok(len) = self.allocation_len(input) else {
            return self.decode_short_slow(input, output);
        };
        if output.len() < len {
            return Err(Error::OutputTooSmall);
        }
        let valid_end = if self.padding
            && input.len().is_multiple_of(4)
            && input.len() >= 4
            && input[input.len() - 2..].contains(&b'=')
        {
            input.len() - 4
        } else {
            input.len()
        };
        let full_end = valid_end - valid_end % 4;
        let prefix_len = full_end / 4 * 3;
        if full_end >= 256 {
            // SAFETY: runtime detection guarantees AVX-512 BW/VL + AVX2;
            // `full_end` is a multiple of 4 and `>= 256`, `prefix_len` is exact.
            if let Err(offset) = unsafe {
                avx512::decode_bw_any_with(
                    &input[..full_end],
                    &mut output[..prefix_len],
                    self.alphabet,
                    streaming,
                )
            } {
                return Err(self.simd_error(input, offset));
            }
            if full_end != input.len() {
                self.decode_final_tail(&input[full_end..], &mut output[prefix_len..len])
                    .map_err(|err| match err {
                        Error::InvalidByte { byte, offset } => Error::InvalidByte {
                            byte,
                            offset: full_end + offset,
                        },
                        other => other,
                    })?;
            }
            Ok(len)
        } else {
            self.decode_strict_avx2_with(input, output, streaming)
        }
    }

    /// Strict, whitespace-free AVX2 decode. Complete 128-byte groups decode in
    /// the 4-block assembly loop; remaining complete quartets use De Morgan
    /// AVX2 plus one optional overlapping 32-byte block, leaving at most a
    /// single final padded/partial quartet for the inline tail helper.
    #[cfg(target_arch = "x86_64")]
    fn decode_strict_avx2_with(
        self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
        streaming: bool,
    ) -> Result<usize, Error> {
        let Ok(len) = self.allocation_len(input) else {
            return self.decode_short_slow(input, output);
        };
        if output.len() < len {
            return Err(Error::OutputTooSmall);
        }

        let valid_end = if self.padding
            && input.len().is_multiple_of(4)
            && input.len() >= 4
            && input[input.len() - 2..].contains(&b'=')
        {
            input.len() - 4
        } else {
            input.len()
        };
        let full_end = valid_end - valid_end % 4;
        let prefix_len = full_end / 4 * 3;

        if full_end >= 32 {
            // SAFETY: runtime detection guarantees AVX2; `full_end` is a
            // multiple of four and at least 32, and `prefix_len` is exact.
            if let Err(offset) = unsafe {
                avx2::decode_any_with(
                    &input[..full_end],
                    &mut output[..prefix_len],
                    self.alphabet,
                    streaming,
                )
            } {
                return Err(self.simd_error(input, offset));
            }
            if full_end != input.len() {
                self.decode_final_tail(&input[full_end..], &mut output[prefix_len..len])
                    .map_err(|err| match err {
                        Error::InvalidByte { byte, offset } => Error::InvalidByte {
                            byte,
                            offset: full_end + offset,
                        },
                        other => other,
                    })?;
            }
        } else if full_end == 16 {
            // SAFETY: runtime detection guarantees AVX2 and the first 16 bytes
            // form one complete 16-byte block.
            unsafe { avx2::decode16(&input[..16], &mut output[..12], self.alphabet) }?;
            if full_end != input.len() {
                self.decode_final_tail(&input[full_end..], &mut output[prefix_len..len])
                    .map_err(|err| match err {
                        Error::InvalidByte { byte, offset } => Error::InvalidByte {
                            byte,
                            offset: full_end + offset,
                        },
                        other => other,
                    })?;
            }
        } else {
            self.decode_short(input, &mut output[..len])?;
        }
        Ok(len)
    }

    pub(crate) fn decode_short(
        self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
    ) -> Result<usize, Error> {
        // Rule 1: one table lookup per byte replaces the range-match chain for
        // short, whitespace-free input. Anything unusual (including malformed
        // padding) falls back so error variants and offsets stay identical.
        let table = match self.alphabet {
            Alphabet::Standard => &STANDARD_DECODE_TABLE,
            Alphabet::UrlSafe => &URL_DECODE_TABLE,
        };
        let mut end = input.len();
        let mut pads = 0usize;
        while end > 0 && input[end - 1] == b'=' {
            pads += 1;
            end -= 1;
            if pads > 2 {
                return self.decode_short_slow(input, output);
            }
        }
        if (pads != 0 && !self.padding) || end % 4 == 1 {
            return self.decode_short_slow(input, output);
        }
        if self.padding {
            let expected = match end % 4 {
                0 => 0,
                2 => 2,
                3 => 1,
                _ => return self.decode_short_slow(input, output),
            };
            if pads != expected {
                return self.decode_short_slow(input, output);
            }
        }
        let rem = end % 4;
        let len = end / 4 * 3
            + match rem {
                2 => 1,
                3 => 2,
                _ => 0,
            };
        if output.len() < len {
            return Err(Error::OutputTooSmall);
        }
        // Pre-shifted 4×256 u32 LUT decode: 2× unrolled (8 chars -> 6 bytes)
        // with zero shifts, zero bounds checks, and a single sign-bit test.
        let shifts = match self.alphabet {
            Alphabet::Standard => &STANDARD_DEC_SHIFT,
            Alphabet::UrlSafe => &URL_DEC_SHIFT,
        };
        let src = input.as_ptr();
        let dst = output.as_mut_ptr().cast::<u8>();
        let mut at = 0usize;
        let mut out = 0usize;
        while at + 8 <= end && out + 7 <= len {
            // SAFETY: `at + 8 <= end <= input.len()` and `out + 7 <= len <= output.len()`.
            unsafe {
                let w0 = *shifts.t0.get_unchecked(*src.add(at) as usize)
                    | *shifts.t1.get_unchecked(*src.add(at + 1) as usize)
                    | *shifts.t2.get_unchecked(*src.add(at + 2) as usize)
                    | *shifts.t3.get_unchecked(*src.add(at + 3) as usize);
                let w1 = *shifts.t0.get_unchecked(*src.add(at + 4) as usize)
                    | *shifts.t1.get_unchecked(*src.add(at + 5) as usize)
                    | *shifts.t2.get_unchecked(*src.add(at + 6) as usize)
                    | *shifts.t3.get_unchecked(*src.add(at + 7) as usize);
                if ((w0 | w1) as i32) < 0 {
                    return self.decode_short_slow(input, output);
                }
                (dst.add(out) as *mut u32).write_unaligned(w0.to_le());
                (dst.add(out + 3) as *mut u32).write_unaligned(w1.to_le());
            }
            at += 8;
            out += 6;
        }
        while at + 4 <= end {
            // SAFETY: `at + 4 <= end <= input.len()` and `out + 3 <= len <= output.len()`.
            unsafe {
                let w = *shifts.t0.get_unchecked(*src.add(at) as usize)
                    | *shifts.t1.get_unchecked(*src.add(at + 1) as usize)
                    | *shifts.t2.get_unchecked(*src.add(at + 2) as usize)
                    | *shifts.t3.get_unchecked(*src.add(at + 3) as usize);
                if (w as i32) < 0 {
                    return self.decode_short_slow(input, output);
                }
                if out + 4 <= len {
                    (dst.add(out) as *mut u32).write_unaligned(w.to_le());
                } else {
                    *dst.add(out) = w as u8;
                    *dst.add(out + 1) = (w >> 8) as u8;
                    *dst.add(out + 2) = (w >> 16) as u8;
                }
            }
            at += 4;
            out += 3;
        }
        if rem == 2 {
            // SAFETY: `at + 2 == end <= input.len()` and `out < len <= output.len()`.
            unsafe {
                let a = *table.get_unchecked(*src.add(at) as usize);
                let b = *table.get_unchecked(*src.add(at + 1) as usize);
                if (a | b) == 0xff || b & 15 != 0 {
                    return self.decode_short_slow(input, output);
                }
                *dst.add(out) = (a << 2) | (b >> 4);
            }
        } else if rem == 3 {
            // SAFETY: `at + 3 == end <= input.len()` and `out + 2 == len <= output.len()`.
            unsafe {
                let a = *table.get_unchecked(*src.add(at) as usize);
                let b = *table.get_unchecked(*src.add(at + 1) as usize);
                let c = *table.get_unchecked(*src.add(at + 2) as usize);
                if (a | b | c) == 0xff || c & 3 != 0 {
                    return self.decode_short_slow(input, output);
                }
                *dst.add(out) = (a << 2) | (b >> 4);
                *dst.add(out + 1) = (b << 4) | (c >> 2);
            }
        }
        Ok(len)
    }

    /// Careful path for malformed input: preserves the exact error variant
    /// and original byte offset, matching `validate` and `decode_scalar`.
    #[cold]
    #[inline(never)]
    fn decode_short_slow(
        self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
    ) -> Result<usize, Error> {
        self.decode_scalar(input, output)
    }

    fn decode_whitespace_short(
        self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
    ) -> Result<usize, Error> {
        // A common short MIME value has only trailing CRLF. Avoid copying its
        // payload; any interior whitespace or error falls back to filtering.
        if input.len() < 64 && input.last().is_some_and(|&b| self.whitespace(b)) {
            let mut end = input.len();
            while end > 0 && self.whitespace(input[end - 1]) {
                end -= 1;
            }
            let strict = Codec {
                ignore_whitespace: false,
                ..self
            };
            if let Ok(n) = strict.decode_uninit(&input[..end], output) {
                return Ok(n);
            }
        }
        #[repr(align(64))]
        struct Stage512([MaybeUninit<u8>; 512]);
        let mut stage = Stage512([MaybeUninit::<u8>::uninit(); 512]);
        let scalar_filter = |dst: &mut [MaybeUninit<u8>]| {
            let mut used = 0;
            for &byte in input {
                if !self.whitespace(byte) {
                    dst[used].write(byte);
                    used += 1;
                }
            }
            used
        };
        #[cfg(target_arch = "x86_64")]
        let used = if input.len() >= 64 {
            let simd = x86_simd();
            if simd >= X86Simd::Avx512Vbmi2 {
                // SAFETY: runtime detection guarantees AVX-512 VBMI2, and the
                // staging buffer is large enough for the entire input.
                unsafe { avx512::filter_whitespace_vbmi2(input, &mut stage.0) }.1
            } else if simd >= X86Simd::Avx2 {
                // SAFETY: runtime detection guarantees AVX2, and the staging
                // buffer is large enough for the entire input.
                unsafe { avx2::filter_whitespace(input, &mut stage.0) }.1
            } else {
                scalar_filter(&mut stage.0)
            }
        } else {
            scalar_filter(&mut stage.0)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let used = scalar_filter(&mut stage.0);
        // SAFETY: every element in the prefix was initialized by the loop;
        // the caller restricts input length to the size of the buffer.
        let filled = unsafe { std::slice::from_raw_parts(stage.0.as_ptr().cast::<u8>(), used) };
        let strict = Codec {
            ignore_whitespace: false,
            ..self
        };
        match strict.decode_uninit(filled, output) {
            Ok(n) => Ok(n),
            Err(_) => self.decode_scalar(input, output),
        }
    }

    /// Fast path for the dominant MIME layout: 76 base64 characters followed
    /// by CRLF on every line. The structure is checked without touching the
    /// payload, then lines are copied in batches and decoded strictly.
    #[cfg(not(target_arch = "x86_64"))]
    fn decode_mime_76(self, input: &[u8], output: &mut [MaybeUninit<u8>]) -> Option<usize> {
        const LINES: usize = 64;
        const STAGE_LEN: usize = 76 * LINES;
        fn is_space(b: u8) -> bool {
            matches!(b, b' ' | b'\t' | b'\r' | b'\n')
        }

        if input.len() < 78 {
            return None;
        }
        let mut at = 0usize;
        let mut chars = 0usize;
        while at + 78 <= input.len() {
            if input[at + 76] == b'\r' && input[at + 77] == b'\n' {
                at += 78;
            } else {
                break;
            }
        }
        let mut i = at;
        while i < input.len() && !is_space(input[i]) {
            chars += 1;
            i += 1;
        }
        if chars > 76 || !input[i..].iter().all(|&b| is_space(b)) {
            return None;
        }

        #[repr(align(64))]
        struct Stage {
            bytes: [MaybeUninit<u8>; STAGE_LEN],
        }
        let mut stage = Stage {
            bytes: [MaybeUninit::uninit(); STAGE_LEN],
        };
        let strict = Codec {
            ignore_whitespace: false,
            ..self
        };
        let mut read = 0usize;
        let mut written = 0usize;
        loop {
            let mut used = 0usize;
            while used < STAGE_LEN
                && read + 78 <= input.len()
                && input[read + 76] == b'\r'
                && input[read + 77] == b'\n'
            {
                // SAFETY: both ranges are within their allocations; the stage
                // has room for a whole 76-byte line and the input line is
                // fully in bounds.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        input.as_ptr().add(read),
                        stage.bytes.as_mut_ptr().add(used).cast::<u8>(),
                        76,
                    );
                }
                read += 78;
                used += 76;
            }
            if used == 0 {
                break;
            }
            // SAFETY: the loop above initialized exactly `used` bytes.
            let filled =
                unsafe { std::slice::from_raw_parts(stage.bytes.as_ptr().cast::<u8>(), used) };
            let n = strict.decode_uninit(filled, &mut output[written..]).ok()?;
            written += n;
        }

        // The final line may be shorter than 76 characters and may include
        // padding. It is guaranteed by the structural check above to fit.
        let mut used = 0usize;
        while read < input.len() {
            let b = input[read];
            if !is_space(b) {
                stage.bytes[used].write(b);
                used += 1;
            }
            read += 1;
        }
        if used != 0 {
            // SAFETY: the loop above initialized exactly `used` bytes.
            let filled =
                unsafe { std::slice::from_raw_parts(stage.bytes.as_ptr().cast::<u8>(), used) };
            let n = strict.decode_uninit(filled, &mut output[written..]).ok()?;
            written += n;
        }
        Some(written)
    }

    /// Strip whitespace in bounded blocks; invalid input is rechecked against
    /// the original bytes to preserve the original error offsets.
    fn decode_whitespace(
        self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
    ) -> Result<usize, Error> {
        #[cfg(target_arch = "x86_64")]
        if input.len() >= 65 {
            let simd = x86_simd();
            let mime_res = if simd >= X86Simd::Avx512Vbmi {
                // SAFETY: AVX-512 VBMI detected above; zero spill past output.
                unsafe { avx512::decode_mime_lines_vbmi(input, output, self.alphabet) }
            } else if simd >= X86Simd::Avx2 {
                // SAFETY: AVX2 detected above; zero spill past output.
                unsafe { avx2::decode_mime_lines(input, output, self.alphabet) }
            } else {
                None
            };
            if let Some((consumed, written)) = mime_res {
                let rest = &input[consumed..];
                if rest.is_empty() {
                    return Ok(written);
                }
                let tail_res = if rest.len() <= 512 {
                    self.decode_whitespace_short(rest, &mut output[written..])
                } else {
                    self.decode_whitespace_staging(rest, &mut output[written..])
                };
                return match tail_res {
                    Ok(n) => Ok(written + n),
                    Err(_) => self.decode_scalar(input, output),
                };
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        if input.len() >= 256
            && let Some(n) = self.decode_mime_76(input, output)
        {
            return Ok(n);
        }
        self.decode_whitespace_staging(input, output)
    }

    fn decode_whitespace_staging(
        self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
    ) -> Result<usize, Error> {
        // Rule 4: a 4 KiB staging buffer stays comfortably within L1 cache.
        // Its performance is benchmarked against the existing codec plus a
        // reused filtering buffer; the constant is still provisional.
        // The buffer is uninitialized on purpose: only the written prefix is
        // ever read, and zeroing 4 KiB per call showed up as a large fixed
        // cost for short inputs in the disassembly. The 64-byte alignment
        // keeps the SIMD decoder reading whole cache lines.
        #[repr(align(64))]
        struct Staging {
            bytes: [MaybeUninit<u8>; 4096],
        }
        let mut staging = Staging {
            bytes: [MaybeUninit::<u8>::uninit(); 4096],
        };
        let buf = &mut staging.bytes;
        let (mut used, mut out) = (0usize, 0usize);
        let strict = Codec {
            ignore_whitespace: false,
            ..self
        };
        let mut remaining = input;
        while !remaining.is_empty() {
            let scalar_filter = |dst: &mut [MaybeUninit<u8>]| {
                let count = remaining.len().min(dst.len());
                let mut added = 0;
                for &byte in &remaining[..count] {
                    if !self.whitespace(byte) {
                        dst[added].write(byte);
                        added += 1;
                    }
                }
                (count, added)
            };
            #[cfg(target_arch = "x86_64")]
            let (consumed, added) = if remaining.len() >= 64 && x86_simd() >= X86Simd::Avx512Vbmi2 {
                // SAFETY: runtime detection guarantees AVX-512 VBMI2; the
                // filter writes at most the supplied space.
                unsafe { avx512::filter_whitespace_vbmi2(remaining, &mut buf[used..]) }
            } else if remaining.len() >= 256 && x86_simd() >= X86Simd::Avx2 {
                // SAFETY: runtime detection guarantees AVX2; the filter writes
                // at most the supplied space and initializes its output prefix.
                unsafe { avx2::filter_whitespace(remaining, &mut buf[used..]) }
            } else {
                scalar_filter(&mut buf[used..])
            };
            #[cfg(not(target_arch = "x86_64"))]
            let (consumed, added) = scalar_filter(&mut buf[used..]);
            remaining = &remaining[consumed..];
            used += added;
            if used == buf.len() {
                // Keep the last quartet: padding is only valid at the end.
                let prefix = buf.len() - 4;
                let need = prefix / 4 * 3;
                if output.len() - out < need {
                    return self.decode_scalar(input, output);
                }
                // SAFETY: the loop wrote buf[0..used] exactly, and used is
                // the full length here, so the whole prefix is initialized.
                let filled =
                    unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), prefix) };
                match strict.decode_uninit(filled, &mut output[out..]) {
                    Ok(n) => out += n,
                    Err(_) => return self.decode_scalar(input, output),
                }
                buf.copy_within(prefix.., 0);
                used = 4;
            }
        }
        // SAFETY: the loop wrote buf[0..used] exactly.
        let filled = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), used) };
        match strict.decode_uninit(filled, &mut output[out..]) {
            Ok(n) => Ok(out + n),
            Err(_) => self.decode_scalar(input, output),
        }
    }

    pub(crate) fn decode_scalar(
        self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
    ) -> Result<usize, Error> {
        let len = self.validate(input)?;
        if output.len() < len {
            return Err(Error::OutputTooSmall);
        }
        let (mut acc, mut bits, mut out) = (0u32, 0u32, 0usize);
        for (offset, &b) in input.iter().enumerate() {
            if self.whitespace(b) {
                continue;
            }
            if b == b'=' {
                break;
            }
            acc = (acc << 6) | u32::from(self.value(b, offset)?);
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                output[out].write((acc >> bits) as u8);
                out += 1;
                acc &= (1 << bits) - 1;
            }
        }
        Ok(out)
    }

    /// Decode to a new buffer.
    pub fn decode_to_vec(self, input: &[u8]) -> Result<Vec<u8>, Error> {
        // Raw input length gives a safe upper bound even when whitespace is
        // ignored. Decoding validates the bytes, so no separate length pass is
        // needed (that pass was a full extra scan for whitespace input).
        let len = input.len() / 4 * 3 + 2;
        let mut out = Vec::with_capacity(len);
        let written = self.decode_uninit(input, out.spare_capacity_mut())?;
        // SAFETY: decoding initialized exactly `written` bytes of spare
        // capacity.
        unsafe { out.set_len(written) };
        Ok(out)
    }

    /// Append decoded input to an existing buffer.
    pub fn append_decode(self, input: &[u8], output: &mut Vec<u8>) -> Result<usize, Error> {
        // Upper bound; see `decode_to_vec`. Decoding performs the validation.
        let len = input.len() / 4 * 3 + 2;
        let start = output.len();
        start.checked_add(len).ok_or(Error::InvalidLength)?;
        output.reserve(len);
        match self.decode_uninit(input, output.spare_capacity_mut()) {
            Ok(written) => {
                // SAFETY: decoding initialized exactly `written` bytes of
                // spare capacity.
                unsafe { output.set_len(start + written) };
                Ok(written)
            }
            Err(err) => Err(err),
        }
    }
}
