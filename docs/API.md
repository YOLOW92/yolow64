# API reference

The generated Rust documentation (`cargo doc --no-deps --open`) is the authoritative API reference. This page summarizes the entry points.

## Configuration

`Codec { alphabet, padding, ignore_whitespace }` selects `Alphabet::Standard` or `Alphabet::UrlSafe`. When `padding` is true, padding is required where needed; when false, `=` is forbidden. Unused bits in the last symbol must be zero.

`STANDARD` selects the standard alphabet, padded form and strict whitespace. `ignore_whitespace` permits exactly ASCII space, tab, CR and LF; all other invalid bytes remain errors.

## CPU features and fallback

On x86-64 the CPU is classified once into a single tier (`src/cpu.rs`), from
fastest to slowest: AVX-512 VBMI2, AVX-512 VBMI, AVX-512 BW/VL, AVX2, scalar.
Every AVX-512 tier also requires AVX2 and POPCNT. The AVX-512 BW tier (CPUs
without VBMI, such as Skylake-SP) is used from 512 B upward because shorter
inputs do not repay the frequency licence; shorter inputs take the AVX2 path.
AVX2 and BMI2 are detected independently; production short decode kernels run
pure AVX2/XMM SIMD without requiring BMI2 `pext`. A CPU without AVX2 takes the
scalar path (or NEON on AArch64). The same decoded bytes and the same validation
rules are used on every path.

![CPU dispatch and fallback](figures/cpu-dispatch.svg)

## Buffers and owned values

| API | Result |
|---|---|
| `Codec::encoded_len(input_len)` | Exact encoded capacity, or `None` on overflow |
| `Codec::encode(input, output)` | Encoded bytes written, or an error; cache-friendly default |
| `Codec::encode_into_uninit(input, output)` | Safe encode directly into `&mut [MaybeUninit<u8>]` without pre-zeroing |
| `Codec::encode_unchecked(input, output)` *(unsafe)* | Zero-capacity-check encode into raw `*mut u8`, returning bytes written |
| `Codec::encode_raw(src, len, dst)` *(unsafe)* | Raw-pointer FFI encode (`len == 0` returns `0` without dereferencing pointers) |
| `Codec::encode_streaming(input, output)` | One-shot encode with non-temporal stores from 4 KiB when `output` is 4-byte aligned (AVX2 / AVX-512) |
| `Codec::decode(input, output)` | Decoded bytes written, or an error; exact-length short paths are selected automatically |
| `Codec::decode_into_uninit(input, output)` | Safe decode directly into `&mut [MaybeUninit<u8>]` without pre-zeroing |
| `Codec::decode_unchecked(input, output)` *(unsafe)* | Zero-capacity-check decode into raw `*mut u8` with 100% strict RFC 4648 validation |
| `Codec::decode_raw(src, len, dst)` *(unsafe)* | Raw-pointer FFI strict decode (`len == 0` returns `Ok(0)` without dereferencing pointers) |
| `Codec::decode_streaming(input, output)` | One-shot decode with non-temporal stores from 4 KiB for any output alignment on AVX2 / AVX-512 VBMI (16-byte aligned on AVX-512 BW) |
| `Codec::validate(input)` | Exact decoded length, or an error |
| `Codec::encode_to_string(input)` | New encoded `String` |
| `Codec::encode_to_writer(input, writer)` | Encode through a fixed 64 KiB output buffer to any `std::io::Write` |
| `Codec::decode_to_vec(input)` | New decoded `Vec<u8>` |
| `Codec::append_encode(input, output)` | Append encoded bytes to a `Vec<u8>` |
| `Codec::append_decode(input, output)` | Append decoded bytes to a `Vec<u8>`; on error its original length is restored |
| `encode_data_url(mime, input)` | Standard padded data URL; MIME is not validated |
| `decode_standard_compat(input)` | Standard decode with `base64` 0.23-compatible error text (`Result<Vec<u8>, String>`) |

Owned, append, `*_into_uninit`, and `*_unchecked`/`*_raw` APIs write directly into uninitialized memory without zero-filling first.

Input and output ranges must not overlap. On error, a caller-provided decode output can contain partial bytes and should be discarded. For `decode_unchecked` / `decode_raw`, when `input` is non-empty and not pre-validated, `output` must be writable for at least `input.len() / 4 * 3 + 2` bytes because SIMD decoders validate concurrently while writing. Errors are `InvalidByte { byte, offset }`, `InvalidLength`, `InvalidPadding`, or `OutputTooSmall`. An invalid-byte offset refers to the original input, including whitespace.

## Streaming

`Codec::encode_streaming` and `Codec::decode_streaming` are the one-shot slice streaming entry points. From 4 KiB upward they use non-temporal stores (`vmovntdq %ymm` on AVX2, `vmovntdq %zmm` on AVX-512), avoiding the read-for-ownership that cached `encode`/`decode` pay when the output is not reused:

- `encode_streaming` uses modular alignment peeling (`gcd(4, 32) = gcd(4, 64) = 4`), so any 4-byte-aligned output enters 32- or 64-byte NT stores.
- `decode_streaming` uses Bézout's identity alignment peeling (`gcd(3, 32) = gcd(3, 64) = 1`), so **every** output alignment enters 32-byte (AVX2) or 64-byte (AVX-512 VBMI) NT stores on whitespace-free input (AVX-512 BW uses NT stores when 16-byte aligned).

Use the `*_streaming` methods for sockets, files, and compressors; use `encode`/`decode` when the same output buffer is reused or immediately reread from cache. Above `3/7` of detected LLC, `encode` switches to streaming stores automatically.

![Encode write policy](figures/encode-streaming.svg)

`Codec::encode_to_writer` is the memory-bounded entry point. It processes 48 KiB multiples of three through a fixed 64 KiB output buffer, so peak library memory does not grow with the encoded output. For a 256 MiB input, measured peak RSS is about 258 MiB versus 599 MiB for `encode_to_string`. The writer path adds one copy and one `write_all` per 64 KiB; wrap a syscall-heavy writer in `BufWriter`.

`Decoder::new(codec)` creates an incremental decoder. Call `feed(chunk, &mut output)` for each chunk and `finish(&mut output)` to validate the last group. `feed` decodes complete groups in bulk and keeps only the 0–3 byte remainder for the next chunk; padding and whitespace fall back to the byte-wise path. Output appended before an error is not rolled back; discard it when the complete message must be valid. After an error, do not reuse the decoder.

## Parallel

The optional `parallel` feature adds:

- `Codec::encode_parallel(input, output)`
- `Codec::decode_parallel(input, output)`
- `Codec::encode_parallel_with_threads(input, output, threads)`
- `Codec::decode_parallel_with_threads(input, output, threads)`

The parallel runtime uses a zero-dependency, lazily initialized persistent spin-then-park worker pool (64-byte cache-line-aligned slots, ski-rental spin before `Condvar` parking, oversubscription spin-then-yield wait, `try_lock` contention/re-entrancy fallback to single-threaded execution, and panic-safe lifetime guards with mutex poison recovery). Chunk 0 always runs on the calling thread, enabling parallel dispatch from 256 KiB upward (both encode and decode). Within the detected LLC working-set window it scales across up to 8 cache-line-aligned workers; above the LLC limit it switches to multi-core non-temporal streaming (up to 4 workers) to saturate multi-channel DRAM bandwidth. Decode with `ignore_whitespace` currently falls back to the single-threaded path because whitespace changes the character grid. Interior parallel decode chunks reject `=` padding so invalid padding cannot hide at chunk boundaries. The `_with_threads` variants force a worker cap for experiments (clamped to available CPUs). The default APIs never spawn threads.

Run `cargo run --example basic` for a compilable example.
