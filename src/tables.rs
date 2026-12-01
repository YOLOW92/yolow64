//! Lookup tables for scalar and short-input paths.

/// Byte-to-sextet table for the strict scalar path; 0xff marks a non-alphabet
/// byte. Two 256-byte tables stay in L1 and remove the range-match chain for
/// short inputs.
pub(crate) const STANDARD_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
pub(crate) const URL_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

const fn decode_table(alphabet: &[u8; 64]) -> [u8; 256] {
    let mut table = [0xff; 256];
    let mut i = 0;
    while i < 64 {
        table[alphabet[i] as usize] = i as u8;
        i += 1;
    }
    table
}

pub(crate) static STANDARD_DECODE_TABLE: [u8; 256] = decode_table(STANDARD_ALPHABET);
pub(crate) static URL_DECODE_TABLE: [u8; 256] = decode_table(URL_ALPHABET);

/// Two output characters for a 12-bit input slab. The low byte is the first
/// character, so a little-endian u16 can be written directly.
const fn encode_pair_table(alphabet: &[u8; 64]) -> [u16; 4096] {
    let mut table = [0u16; 4096];
    let mut i = 0;
    while i < 4096 {
        let first = alphabet[i >> 6] as u16;
        let second = alphabet[i & 63] as u16;
        table[i] = first | (second << 8);
        i += 1;
    }
    table
}

pub(crate) static STANDARD_PAIRS: [u16; 4096] = encode_pair_table(STANDARD_ALPHABET);
pub(crate) static URL_PAIRS: [u16; 4096] = encode_pair_table(URL_ALPHABET);

/// Pre-shifted 4×256 `u32` decode tables (Galbreath / Lemire).
///
/// For any valid 4-byte quartet `(c0, c1, c2, c3)`:
/// `w = t0[c0] | t1[c1] | t2[c2] | t3[c3]` has bit 31 clear and its low three
/// little-endian bytes are the exact decoded triplet `[b0, b1, b2]`. Any
/// non-alphabet byte sets bit 31 (`0x8000_0000`), so `(w as i32) < 0` detects
/// errors in one test with zero shifts in the hot scalar loop.
pub(crate) struct DecodeShiftTables {
    pub(crate) t0: [u32; 256],
    pub(crate) t1: [u32; 256],
    pub(crate) t2: [u32; 256],
    pub(crate) t3: [u32; 256],
}

const fn make_shift_tables(alphabet: &[u8; 64]) -> DecodeShiftTables {
    let mut t0 = [0x8000_0000u32; 256];
    let mut t1 = [0x8000_0000u32; 256];
    let mut t2 = [0x8000_0000u32; 256];
    let mut t3 = [0x8000_0000u32; 256];
    let mut i = 0u32;
    while i < 64 {
        let idx = alphabet[i as usize] as usize;
        t0[idx] = i << 2;
        t1[idx] = (i >> 4) | ((i & 0x0f) << 12);
        t2[idx] = ((i >> 2) << 8) | ((i & 0x03) << 22);
        t3[idx] = i << 16;
        i += 1;
    }
    DecodeShiftTables { t0, t1, t2, t3 }
}

pub(crate) static STANDARD_DEC_SHIFT: DecodeShiftTables = make_shift_tables(STANDARD_ALPHABET);
pub(crate) static URL_DEC_SHIFT: DecodeShiftTables = make_shift_tables(URL_ALPHABET);
