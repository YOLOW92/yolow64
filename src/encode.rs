//! Base64 encoding methods and data URL helper.

use std::mem::MaybeUninit;

#[cfg(target_arch = "x86_64")]
use crate::avx2;
#[cfg(target_arch = "x86_64")]
use crate::avx512;
#[cfg(target_arch = "aarch64")]
use crate::cpu::neon_available;
#[cfg(target_arch = "x86_64")]
use crate::cpu::{X86Simd, stream_floor, x86_simd};
#[cfg(target_arch = "aarch64")]
use crate::neon;
use crate::tables::{STANDARD_ALPHABET, STANDARD_PAIRS, URL_ALPHABET, URL_PAIRS};
use crate::{Alphabet, Codec, Error, STANDARD, maybe_uninit_slice};

impl Codec {
    /// Exact output length, or `None` if it cannot fit in a `usize`.
    #[inline]
    pub fn encoded_len(self, len: usize) -> Option<usize> {
        // 规律 2：3 个输入字节对应 4 个输出字符。
        let full = (len / 3).checked_mul(4)?;
        let tail = match (len % 3, self.padding) {
            (0, _) => 0,
            (_, true) => 4,
            (n, false) => n + 1,
        };
        full.checked_add(tail)
    }

    /// Encode into a caller-provided buffer.
    ///
    /// This is the default in-memory policy: the output stays cacheable below
    /// the last-level-cache crossover, which is best when the caller reuses or
    /// rereads the buffer.
    #[inline(always)]
    pub fn encode(self, input: &[u8], output: &mut [u8]) -> Result<usize, Error> {
        self.encode_into_uninit(input, maybe_uninit_slice(output))
    }

    /// Encode into an uninitialized caller-provided buffer.
    ///
    /// Identical to [`Codec::encode`] without requiring the caller to zero-fill
    /// `output` beforehand (e.g. `Vec::spare_capacity_mut()` or `[MaybeUninit<u8>; N]`).
    #[inline(always)]
    pub fn encode_into_uninit(
        self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
    ) -> Result<usize, Error> {
        #[cfg(target_arch = "x86_64")]
        if input.len() <= 128 {
            let simd = x86_simd();
            if simd >= X86Simd::Avx2 {
                macro_rules! dispatch_short {
                    ($out_len:expr, $f512:path, $f2:path) => {{
                        if output.len() < $out_len {
                            return Err(Error::OutputTooSmall);
                        }
                        if simd >= X86Simd::Avx512Vbmi {
                            // SAFETY: AVX-512 VBMI detected above and output length checked.
                            unsafe { $f512(input, output, self.alphabet) };
                        } else {
                            // SAFETY: AVX2 detected above and output length checked.
                            unsafe { $f2(input, output, self.alphabet) };
                        }
                        return Ok($out_len);
                    }};
                }
                match input.len() {
                    8 if self.padding => dispatch_short!(12, avx512::encode_8, avx2::encode_8),
                    12 => dispatch_short!(16, avx512::encode_12, avx2::encode_12),
                    16 if self.padding => dispatch_short!(24, avx512::encode_16, avx2::encode_16),
                    24 => dispatch_short!(32, avx512::encode_24, avx2::encode_24),
                    32 if self.padding => dispatch_short!(44, avx512::encode_32, avx2::encode_32),
                    48 => dispatch_short!(64, avx512::encode_48, avx2::encode_48),
                    64 if self.padding => dispatch_short!(88, avx512::encode_64, avx2::encode_64),
                    96 => dispatch_short!(128, avx512::encode_96, avx2::encode_96),
                    128 if self.padding => {
                        dispatch_short!(172, avx512::encode_128, avx2::encode_128)
                    }
                    _ => {}
                }
            }
        }
        self.encode_uninit(input, output)
    }

    /// Encode into a raw caller-provided pointer with zero capacity checks.
    ///
    /// Returns the exact number of bytes written (`self.encoded_len(input.len())`).
    ///
    /// # Safety
    /// - `output` must be valid for writes of at least
    ///   `self.encoded_len(input.len()).unwrap()` bytes (when `input` is non-empty).
    /// - The output memory range must not overlap `input`.
    #[inline]
    pub unsafe fn encode_unchecked(self, input: &[u8], output: *mut u8) -> usize {
        if input.is_empty() {
            return 0;
        }
        #[cfg(target_arch = "x86_64")]
        if input.len() <= 128 {
            let simd = x86_simd();
            if simd >= X86Simd::Avx2 {
                macro_rules! dispatch_unchecked {
                    ($out_len:expr, $f512:path, $f2:path) => {{
                        // SAFETY: caller guarantees `output` is valid for `$out_len` bytes.
                        let out = unsafe {
                            std::slice::from_raw_parts_mut(
                                output.cast::<MaybeUninit<u8>>(),
                                $out_len,
                            )
                        };
                        if simd >= X86Simd::Avx512Vbmi {
                            unsafe { $f512(input, out, self.alphabet) };
                        } else {
                            unsafe { $f2(input, out, self.alphabet) };
                        }
                        return $out_len;
                    }};
                }
                match input.len() {
                    8 if self.padding => dispatch_unchecked!(12, avx512::encode_8, avx2::encode_8),
                    12 => dispatch_unchecked!(16, avx512::encode_12, avx2::encode_12),
                    16 if self.padding => {
                        dispatch_unchecked!(24, avx512::encode_16, avx2::encode_16)
                    }
                    24 => dispatch_unchecked!(32, avx512::encode_24, avx2::encode_24),
                    32 if self.padding => {
                        dispatch_unchecked!(44, avx512::encode_32, avx2::encode_32)
                    }
                    48 => dispatch_unchecked!(64, avx512::encode_48, avx2::encode_48),
                    64 if self.padding => {
                        dispatch_unchecked!(88, avx512::encode_64, avx2::encode_64)
                    }
                    96 => dispatch_unchecked!(128, avx512::encode_96, avx2::encode_96),
                    128 if self.padding => {
                        dispatch_unchecked!(172, avx512::encode_128, avx2::encode_128)
                    }
                    _ => {}
                }
            }
        }
        let rem = input.len() % 3;
        let out_len = (input.len() / 3) * 4
            + match (rem, self.padding) {
                (0, _) => 0,
                (_, true) => 4,
                (n, false) => n + 1,
            };
        // SAFETY: caller guarantees `output` is valid and non-overlapping for `out_len` bytes.
        let out =
            unsafe { std::slice::from_raw_parts_mut(output.cast::<MaybeUninit<u8>>(), out_len) };
        match self.encode_uninit_with(input, out, false) {
            Ok(written) => written,
            // SAFETY: `out.len() == out_len` is exact, so `encode_uninit_with` cannot fail.
            Err(_) => unsafe { std::hint::unreachable_unchecked() },
        }
    }

    /// Encode `len` bytes from raw pointer `src` into raw pointer `dst`.
    ///
    /// If `len == 0`, returns `0` without dereferencing `src` or `dst`.
    ///
    /// # Safety
    /// - When `len > 0`, `src` must be valid for reads of `len` bytes and `dst`
    ///   must be valid for writes of at least `self.encoded_len(len).unwrap()` bytes.
    /// - The source and destination ranges must not overlap.
    #[inline]
    pub unsafe fn encode_raw(self, src: *const u8, len: usize, dst: *mut u8) -> usize {
        if len == 0 {
            return 0;
        }
        // SAFETY: caller guarantees `src` is valid for reads of `len` bytes.
        let input = unsafe { std::slice::from_raw_parts(src, len) };
        unsafe { self.encode_unchecked(input, dst) }
    }

    /// Encode for a one-shot consumer such as a socket, file or compressor.
    ///
    /// From 4 KiB upward this uses non-temporal stores when the output is
    /// 4-byte aligned on x86-64 AVX2 and AVX-512 (peeled to 32- or 64-byte
    /// boundaries via `gcd(4, 32) = gcd(4, 64) = 4`), so the output is written
    /// once without a read-for-ownership. Use [`Codec::encode`] instead when
    /// the same output buffer is reused or immediately reread from cache.
    pub fn encode_streaming(self, input: &[u8], output: &mut [u8]) -> Result<usize, Error> {
        self.encode_uninit_with(input, maybe_uninit_slice(output), true)
    }

    #[inline(always)]
    unsafe fn write_encode_tail(self, src: *const u8, dst: *mut u8, rem: usize) {
        debug_assert!(rem == 1 || rem == 2);
        let table = match self.alphabet {
            Alphabet::Standard => STANDARD_ALPHABET,
            Alphabet::UrlSafe => URL_ALPHABET,
        };
        // SAFETY: caller guarantees `src` has `rem` readable bytes and `dst`
        // has `if self.padding { 4 } else { rem + 1 }` writable bytes.
        unsafe {
            let a = *src;
            *dst = *table.get_unchecked((a >> 2) as usize);
            if rem == 2 {
                let b = *src.add(1);
                *dst.add(1) = *table.get_unchecked(((a & 3) << 4 | b >> 4) as usize);
                *dst.add(2) = *table.get_unchecked(((b & 15) << 2) as usize);
                if self.padding {
                    *dst.add(3) = b'=';
                }
            } else {
                *dst.add(1) = *table.get_unchecked(((a & 3) << 4) as usize);
                if self.padding {
                    *dst.add(2) = b'=';
                    *dst.add(3) = b'=';
                }
            }
        }
    }

    #[inline]
    pub(crate) fn encode_uninit(
        self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
    ) -> Result<usize, Error> {
        self.encode_uninit_with(input, output, false)
    }

    /// Encode to a writer using a fixed 64 KiB output buffer.
    ///
    /// The input is processed in 48 KiB multiples of three, so only the final
    /// call emits padding. Peak library memory is one 64 KiB buffer instead of
    /// the full encoded output. This is the memory-bounded API for files and
    /// sockets; wrap the writer in a `BufWriter` if it does many small writes.
    pub fn encode_to_writer<W: std::io::Write>(
        self,
        input: &[u8],
        writer: &mut W,
    ) -> std::io::Result<()> {
        const CHUNK: usize = 48 * 1024;
        let cap = self
            .encoded_len(CHUNK)
            .ok_or_else(|| std::io::Error::other("encoded length overflow"))?;
        let mut buffer = Vec::with_capacity(cap);
        let bulk = input.len() / 3 * 3;
        let mut at = 0usize;
        while bulk - at >= CHUNK {
            let spare = buffer.spare_capacity_mut();
            let written = self
                .encode_uninit(&input[at..at + CHUNK], spare)
                .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidInput, err))?;
            // SAFETY: `encode_uninit` initialized `written` bytes of the spare
            // capacity and `written` is the exact encoded length.
            unsafe { buffer.set_len(written) };
            writer.write_all(&buffer)?;
            buffer.clear();
            at += CHUNK;
        }
        let remaining = bulk - at;
        if remaining != 0 {
            let spare = buffer.spare_capacity_mut();
            let written = self
                .encode_uninit(&input[at..at + remaining], spare)
                .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidInput, err))?;
            // SAFETY: as above.
            unsafe { buffer.set_len(written) };
            writer.write_all(&buffer)?;
            buffer.clear();
            at += remaining;
        }
        if at < input.len() {
            let spare = buffer.spare_capacity_mut();
            let written = self
                .encode_uninit(&input[at..], spare)
                .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidInput, err))?;
            // SAFETY: as above.
            unsafe { buffer.set_len(written) };
            writer.write_all(&buffer)?;
        }
        Ok(())
    }

    #[inline(never)]
    pub(crate) fn encode_uninit_with(
        self,
        input: &[u8],
        output: &mut [MaybeUninit<u8>],
        streaming: bool,
    ) -> Result<usize, Error> {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = streaming;
        let len = self.encoded_len(input.len()).ok_or(Error::InvalidLength)?;
        if output.len() < len {
            return Err(Error::OutputTooSmall);
        }
        let mut out = 0;
        let mut start = 0;
        #[cfg(target_arch = "x86_64")]
        let simd = x86_simd();
        #[cfg(target_arch = "x86_64")]
        if simd >= X86Simd::Avx512Vbmi && !input.is_empty() {
            if input.len() <= 48 {
                // SAFETY: AVX-512 VBMI detected above, 1 <= len <= 48, exact output len checked.
                unsafe { avx512::encode_up_to_48(input, output, self.alphabet, self.padding) };
                return Ok(len);
            }
            let use_nt = ((streaming && input.len() >= 4096)
                || (input.len() >= 65536 && input.len() >= stream_floor()))
                && (output.as_mut_ptr() as usize).is_multiple_of(4);
            // SAFETY: AVX-512 VBMI detected above, input.len() > 48, alignment checked for NT.
            // Both kernels encode the entire input including any 1..2-byte tail and padding.
            let written = if use_nt {
                unsafe { avx512::encode_vbmi_asm_nt(input, output, self.alphabet, self.padding) }
            } else {
                unsafe { avx512::encode_vbmi_asm(input, output, self.alphabet, self.padding) }
            };
            debug_assert_eq!(written, len);
            return Ok(written);
        }
        #[cfg(target_arch = "x86_64")]
        if simd == X86Simd::Avx512Bw && input.len() >= 512 {
            // Skylake-SP / Cascade Lake (AVX-512 BW/VL without VBMI): measured
            // +25%..+53% over AVX2 for bulk inputs (>= 512B), while staying on
            // AVX2 below 512B avoids 512-bit power-license hysteresis on short calls.
            let use_nt = ((streaming && input.len() >= 4096)
                || (input.len() >= 65536 && input.len() >= stream_floor()))
                && (output.as_mut_ptr() as usize).is_multiple_of(4);
            // SAFETY: AVX-512 BW/VL detected above, input.len() >= 512, alignment checked for NT.
            start = if use_nt {
                unsafe { avx512::encode_bw_asm_nt(input, output, self.alphabet) }
            } else {
                unsafe { avx512::encode_bw_asm(input, output, self.alphabet) }
            };
            let rem = input.len() - start;
            if rem == 0 {
                return Ok(len);
            }
            let tail_out = if self.padding { 4 } else { rem + 1 };
            let out_pos = len - tail_out;
            // SAFETY: `start + rem == input.len()` and `out_pos + tail_out == len <= output.len()`.
            unsafe {
                self.write_encode_tail(
                    input.as_ptr().add(start),
                    output.as_mut_ptr().add(out_pos).cast(),
                    rem,
                );
            }
            return Ok(len);
        }
        #[cfg(target_arch = "x86_64")]
        if (12..24).contains(&input.len()) && simd >= X86Simd::Avx2 {
            if input.len() == 16 && self.padding {
                // SAFETY: runtime detection guarantees AVX2; padded 16-byte
                // input has exactly 24 output bytes, checked above.
                unsafe { avx2::encode_16(input, output, self.alphabet) };
                start = 16;
                out = 24;
            } else {
                // SAFETY: runtime detection guarantees AVX2 and the exact
                // output length was checked above; 16 bytes are available for
                // the first 12 input bytes.
                unsafe { avx2::encode_12(input, output, self.alphabet) };
                start = 12;
                out = 16;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if input.len() >= 24 && simd >= X86Simd::Avx2 {
            // SAFETY: runtime detection guarantees AVX2 and `output` has the
            // exact required encoded length checked above. The two-load kernel
            // avoids cache-line-crossing 32-byte loads on short inputs; the
            // hand-scheduled assembly kernels handle larger inputs.
            start = if input.len() <= 96 {
                unsafe { avx2::encode_load16(input, output, self.alphabet) }
            } else if ((streaming && input.len() >= 4096)
                || (input.len() >= 65536 && input.len() >= stream_floor()))
                && (output.as_mut_ptr() as usize).is_multiple_of(4)
            {
                // SAFETY: AVX2 is available, `input.len() >= 4096 >= 48`, and `output` is 4-byte aligned.
                unsafe { avx2::encode_fast_asm_nt(input, output, self.alphabet) }
            } else {
                // SAFETY: AVX2 is available and `input.len() >= 24`.
                unsafe { avx2::encode_fast_asm(input, output, self.alphabet) }
            };
            let rem = input.len() - start;
            if rem == 0 {
                return Ok(len);
            }
            if rem < 3 {
                let tail_out = if self.padding { 4 } else { rem + 1 };
                let out_pos = len - tail_out;
                // SAFETY: `start + rem == input.len()` and `out_pos + tail_out == len <= output.len()`.
                unsafe {
                    self.write_encode_tail(
                        input.as_ptr().add(start),
                        output.as_mut_ptr().add(out_pos).cast(),
                        rem,
                    );
                }
                return Ok(len);
            }
            out = start / 3 * 4;
        }
        #[cfg(target_arch = "aarch64")]
        if input.len() >= 48 && neon_available() {
            // SAFETY: runtime detection guarantees NEON and the exact output
            // length has been checked above.
            start = unsafe { neon::encode(input, output, self.alphabet) };
            out = start / 3 * 4;
        }
        // Unrolled 12-bit pair-LUT scalar encoder: two 3-byte groups (6 bytes)
        // emit one 8-byte unaligned u64 store with zero bounds checks.
        let pairs = match self.alphabet {
            Alphabet::Standard => &STANDARD_PAIRS,
            Alphabet::UrlSafe => &URL_PAIRS,
        };
        let src = input.as_ptr();
        let dst = output.as_mut_ptr().cast::<u8>();
        let mut at = start;
        let in_len = input.len();
        while at + 6 <= in_len {
            // SAFETY: `at + 6 <= in_len` and `out + 8 <= len <= output.len()`.
            unsafe {
                let a0 = *src.add(at) as usize;
                let b0 = *src.add(at + 1) as usize;
                let c0 = *src.add(at + 2) as usize;
                let a1 = *src.add(at + 3) as usize;
                let b1 = *src.add(at + 4) as usize;
                let c1 = *src.add(at + 5) as usize;
                let q0 = *pairs.get_unchecked((a0 << 4) | (b0 >> 4)) as u64;
                let q1 = *pairs.get_unchecked(((b0 & 15) << 8) | c0) as u64;
                let q2 = *pairs.get_unchecked((a1 << 4) | (b1 >> 4)) as u64;
                let q3 = *pairs.get_unchecked(((b1 & 15) << 8) | c1) as u64;
                let word = q0 | (q1 << 16) | (q2 << 32) | (q3 << 48);
                (dst.add(out) as *mut u64).write_unaligned(word.to_le());
            }
            at += 6;
            out += 8;
        }
        if at + 3 <= in_len {
            // SAFETY: `at + 3 <= in_len` and `out + 4 <= len <= output.len()`.
            unsafe {
                let a = *src.add(at) as usize;
                let b = *src.add(at + 1) as usize;
                let c = *src.add(at + 2) as usize;
                let q0 = *pairs.get_unchecked((a << 4) | (b >> 4)) as u32;
                let q1 = *pairs.get_unchecked(((b & 15) << 8) | c) as u32;
                let word = q0 | (q1 << 16);
                (dst.add(out) as *mut u32).write_unaligned(word.to_le());
            }
            at += 3;
            out += 4;
        }
        let rem = in_len - at;
        if rem != 0 {
            // SAFETY: `rem` is 1 or 2 and `out + tail_out == len <= output.len()`.
            unsafe {
                self.write_encode_tail(src.add(at), dst.add(out), rem);
            }
            out += if self.padding { 4 } else { rem + 1 };
        }
        Ok(out)
    }

    /// Append encoded input to an existing byte buffer.
    pub fn append_encode(self, input: &[u8], output: &mut Vec<u8>) -> Result<usize, Error> {
        let len = self.encoded_len(input.len()).ok_or(Error::InvalidLength)?;
        let start = output.len();
        start.checked_add(len).ok_or(Error::InvalidLength)?;
        output.reserve(len);
        let spare = &mut output.spare_capacity_mut()[..len];
        let written = self.encode_uninit(input, spare)?;
        // The encoder writes every byte of the exact encoded length.
        debug_assert_eq!(written, len);
        // SAFETY: `encode_uninit` initialized the first `written` bytes of the
        // spare capacity.
        unsafe { output.set_len(start + written) };
        Ok(written)
    }

    /// Encode input as an ASCII string.
    pub fn encode_to_string(self, input: &[u8]) -> Result<String, Error> {
        let mut out = Vec::new();
        self.append_encode(input, &mut out)?;
        // SAFETY: the encoder only emits the alphabet bytes and `=`, which
        // are all ASCII, so the buffer is valid UTF-8.
        Ok(unsafe { String::from_utf8_unchecked(out) })
    }
}

/// Encode a data URL using standard padded Base64. The MIME type is not validated.
pub fn encode_data_url(mime: &str, input: &[u8]) -> Result<String, Error> {
    let len = 5usize
        .checked_add(mime.len())
        .and_then(|n| n.checked_add(8))
        .and_then(|n| n.checked_add(STANDARD.encoded_len(input.len())?))
        .ok_or(Error::InvalidLength)?;
    let mut out = Vec::with_capacity(len);
    out.extend_from_slice(b"data:");
    out.extend_from_slice(mime.as_bytes());
    out.extend_from_slice(b";base64,");
    STANDARD.append_encode(input, &mut out)?;
    // SAFETY: `mime` is a `&str` and the prefix and Base64 payload are ASCII.
    Ok(unsafe { String::from_utf8_unchecked(out) })
}
