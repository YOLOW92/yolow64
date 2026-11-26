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
AVX2 and BMI2 are independent CPU features and are detected separately. The
BMI2 `pext` tails used by some short decode lengths run only when **both** AVX2
and BMI2 are present. A CPU without AVX2 takes the scalar path. The same
decoded bytes and the same validation rules are used on every path.

![CPU dispatch and fallback](figures/cpu-dispatch.svg)

## Buffers and owned values

| API | Result |
|---|---|
| `Codec::encoded_len(input_len)` | Exact encoded capacity, or `None` on overflow |
| `Codec::encode(input, output)` | Encoded bytes written, or an error; cache-friendly default |
| `Codec::encode_streaming(input, output)` | One-shot encode with non-temporal stores from 4 KiB when the output is 16-byte aligned |
| `Codec::decode(input, output)` | Decoded bytes written, or an error; exact-length short paths are selected automatically |
| `Codec::decode_streaming(input, output)` | One-shot decode with non-temporal stores from 4 KiB when the output is 16-byte aligned |
| `Codec::validate(input)` | Exact decoded length, or an error |
| `Codec::encode_to_string(input)` | New encoded `String` |
| `Codec::encode_to_writer(input, writer)` | Encode through a fixed 64 KiB output buffer to any `std::io::Write` |
| `Codec::decode_to_vec(input)` | New decoded `Vec<u8>` |
| `Codec::append_encode(input, output)` | Append encoded bytes to a `Vec<u8>` |
| `Codec::append_decode(input, output)` | Append decoded bytes to a `Vec<u8>`; on error its original length is restored |
| `encode_data_url(mime, input)` | Standard padded data URL; MIME is not validated |
| `decode_standard_compat(input)` | Standard decode with `base64` 0.23-compatible error text (`Result<Vec<u8>, String>`) |

Owned and append APIs write into `Vec` spare capacity; they do not zero-fill the destination first.

Input and output slices must be separate. On error, a caller-provided decode output can contain partial bytes and should be discarded. Errors are `InvalidByte { byte, offset }`, `InvalidLength`, `InvalidPadding`, or `OutputTooSmall`. An invalid-byte offset refers to the original input, including whitespace.

## Streaming

`Codec::encode_streaming` and `Codec::decode_streaming` are the one-shot slice streaming entry points. They write the output with non-temporal stores from 4 KiB upward when the output pointer is 16-byte aligned, avoiding the read-for-ownership that cached `encode`/`decode` pay when the output is not reused. Use the `*_streaming` methods for sockets, files, and compressors; use `encode`/`decode` when the same output buffer is reused or immediately reread from cache. At 16 MiB `encode` already switches to streaming stores automatically.

![Encode write policy](figures/encode-streaming.svg)

`Codec::encode_to_writer` is the memory-bounded entry point. It processes 48 KiB multiples of three through a fixed 64 KiB output buffer, so peak library memory does not grow with the encoded output. For a 256 MiB input, measured peak RSS is about 258 MiB versus 599 MiB for `encode_to_string`. The writer path adds one copy and one `write_all` per 64 KiB; wrap a syscall-heavy writer in `BufWriter`.

`Decoder::new(codec)` creates an incremental decoder. Call `feed(chunk, &mut output)` for each chunk and `finish(&mut output)` to validate the last group. `feed` decodes complete groups in bulk and keeps only the 0–3 byte remainder for the next chunk; padding and whitespace fall back to the byte-wise path. Output appended before an error is not rolled back; discard it when the complete message must be valid. After an error, do not reuse the decoder.

## Parallel

The optional `parallel` feature adds:

- `Codec::encode_parallel(input, output)`
- `Codec::decode_parallel(input, output)`
- `Codec::encode_parallel_with_threads(input, output, threads)`
- `Codec::decode_parallel_with_threads(input, output, threads)`

The automatic methods keep short inputs on the single-threaded path. Both `encode_parallel` and `decode_parallel` estimate the input+output working set against the detected last-level cache and use up to four cache-line-aligned workers while that working set fits (executing chunk 0 on the calling thread); above the cache limit they fall back to the single-thread streaming-store path when that is faster. Decode with `ignore_whitespace` currently falls back to the single-threaded path because whitespace changes the character grid. Interior parallel decode chunks reject `=` padding so invalid padding cannot hide at chunk boundaries. The `_with_threads` variants force a worker cap for experiments (the value is clamped to available CPUs). The default APIs never spawn threads.

Run `cargo run --example basic` for a compilable example.
