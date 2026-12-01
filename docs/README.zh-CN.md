<div align="center">

# yolow64

**面向 Rust 的高吞吐、全量校验 Base64 编解码库 —— 运行时零第三方依赖。**

[![Crates.io](https://img.shields.io/crates/v/yolow64.svg)](https://crates.io/crates/yolow64)
[![Docs.rs](https://docs.rs/yolow64/badge.svg)](https://docs.rs/yolow64)
[![Rust 1.89+](https://img.shields.io/badge/rust-1.89%2B-orange.svg)](https://www.rust-lang.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](../LICENSE)

[**English**](../README.md) · [**简体中文**](README.zh-CN.md) · [**基准测试**](../benchmarks/README.md) · [**研发记录**](../research/README.md) · [**更新日志**](../CHANGELOG.md)

</div>

![yolow64 性能总览（Intel i7-10700，AVX2，测于 v0.4.0）](figures/hero-benchmark.svg)

---

## 核心亮点

- **模调度软件流水线 AVX-512 与 AVX2 内核（0.5 全面强化）**：运行时分派五档 x86-64 汇编内核（`Avx512Vbmi2 > Avx512Vbmi > Avx512Bw > Avx2 > Scalar`），引入乒乓双组模调度软件流水线、全路径零掩码访存 AVX-512 VBMI 内核（彻底免疫 Zen 5 4 KiB 跨页停顿）、`vmovdqa32 {%k}` 连续解码打包、L1d 脏写回 Store-Queue 节流与 L3 `prefetchw` 门控。在 AMD EPYC Zen 5（v0.5.2）上：短编码 **1.89–2.61 ns**、短解码 **2.41–3.70 ns**（18/18 项全部第一）；768 B 解码 **74.7 GB/s**（`base64-turbo` 的 `2.93×`）；16 KiB 编码 **147.0 GB/s**、解码 **109.1 GB/s**；64 KiB 解码 **90.6 GB/s**；1 MiB 编解码 **51.9 / 50.9 GB/s**；4 MiB 编码 **41.4 GB/s**；4 核并行 1 MiB 编码 **252.5 GB/s**、解码 **240.4 GB/s**。详见 [`benchmarks/cross-arch.md`](../benchmarks/cross-arch.md)。
- **短输入编解码全尺寸第一（18 / 18 项，8 B – 128 B）**：纯 128 位 XMM `encode_8`、零 `black_box` 内联汇编乘法原语与专属短解码内核，在 Intel i7-10700 上全部 9 项短编码延迟大幅下降 **18–33%**（**4.16–9.56 ns**），短解码保持 **3.94–10.24 ns**，包揽 18/18 项第一。
- **全量校验大块解码与 24.7 GB/s 峰值 AVX2 编码**：单次调用统一 2×2 软件流水线解码（`yolow64_decode_std_any` / `url_any`）在 **100% 校验每个数据块与末尾填充位**下，于 i7-10700 8 KiB–1 MiB 维持 **21.95–22.45 GB/s**，4 MiB 达 **18.47 GB/s**；4×2 乒乓软件流水线 AVX2 编码达 **24.72 GB/s**（8 KiB）、**24.61 GB/s**（64 KiB）、**23.42 GB/s**（1 MiB）、**19.13 GB/s**（4 MiB，较 v0.4.0 提升 +31%）。
- **任意解码地址对齐的 32/64 字节非临时流式写入**：基于数论模剥离（编码 $\gcd(4, 32/64) = 4$ 覆盖全部 4 字节对齐地址；解码基于 **Bézout 恒等式** $\gcd(3, 32/64) = 1$ 覆盖 **100% 任意对齐地址**）与 `vpermd+vpblendd` 3×32 B NT 打包，使 i7-10700 热流式解码跃升 **+46–62%**（**17.6–19.3 GB/s**），冷流式编码达 **11.0–12.4 GB/s**（冷缓存的 1.51–1.84×）；Zen 5 冷 NT64 流式达 **18.8–22.1 GB/s**（1.76–2.30×）。
- **常驻自旋-休眠并行线程池（`features = ["parallel"]`）**：零依赖 `const` 初始化常驻线程池 + 滑雪租赁自旋休眠等待 + 超 LLC 多核 NT 流式扩展，i7-10700 8 核达 **108.3 GB/s** 编码 / **79.7 GB/s** 解码，Zen 5 4 核达 **252.5 GB/s** 编码 / **240.4 GB/s** 解码（1 MiB）及 **74.7 GB/s**（16 MiB 4T NT64 解码）。
- **零开销未初始化切片与原始指针 API + 运行时零依赖**：新增安全未初始化写入 `encode_into_uninit` / `decode_into_uninit` 与 `unsafe` 极速直通 `encode_unchecked` / `encode_raw` / `decode_unchecked` / `decode_raw`（解码保持 100% 严格 RFC 4648 校验）；提供 2× 展开 AArch64 NEON 编解码与校验内核（`vld3/vst4` + `vqtbl4q_u8`，已通过 `qemu-aarch64` 全量功能验证）与预移位标量查表路径。

---

## 安装

```toml
[dependencies]
yolow64 = "0.5"
```

如需启用缓存感知的多线程并行编解码：

```toml
[dependencies]
yolow64 = { version = "0.5", features = ["parallel"] }
```

---

## 快速上手

```rust
use yolow64::{Alphabet, Codec, Decoder, STANDARD};

fn main() -> Result<(), yolow64::Error> {
    // 1. 标准字母表（带填充）编解码
    let encoded = STANDARD.encode_to_string(b"hello")?;
    assert_eq!(encoded, "aGVsbG8=");
    assert_eq!(STANDARD.decode_to_vec(encoded.as_bytes())?, b"hello");

    // 2. URL-safe 无填充配置
    let url = Codec {
        alphabet: Alphabet::UrlSafe,
        padding: false,
        ignore_whitespace: false,
    };
    assert_eq!(url.encode_to_string(&[0xfb, 0xff])?, "-_8");

    // 3. 分块流式解码
    let mut decoder = Decoder::new(STANDARD);
    let mut output = Vec::new();
    decoder.feed(b"aGV", &mut output)?;
    decoder.feed(b"sbG8=", &mut output)?;
    decoder.finish(&mut output)?;
    assert_eq!(output, b"hello");
    Ok(())
}
```

### API 一览

| 类别 | 方法 | 说明 |
|---|---|---|
| **零分配切片与未初始化** | `Codec::encode`, `Codec::decode`, `encode_into_uninit`, `decode_into_uninit`, `encoded_len` | 直接写入 `&mut [u8]` 或 `&mut [MaybeUninit<u8>]`，免预清零、无堆分配。 |
| **原始指针直通（`unsafe`）** | `encode_unchecked`, `encode_raw`, `decode_unchecked`, `decode_raw` | 省去容量边界检查的零开销 / FFI 入口，解码保持 100% 严格 RFC 4648 校验。 |
| **拥有型与追加 API** | `encode_to_string`, `append_encode`, `decode_to_vec`, `append_decode`, `encode_data_url` | 直接写入 `Vec` 预留容量，省去预先清零开销。 |
| **流式与受限内存 I/O** | `Codec::encode_streaming`, `Codec::decode_streaming`, `Codec::encode_to_writer`, `Decoder::new / feed / finish` | 4 KiB 起启用 32/64 字节 NT 存储（编码 4 字节对齐、解码基于 Bézout 剥离支持任意对齐）、固定 64 KiB `Write` 缓冲与分块状态机。 |
| **原位校验** | `Codec::validate` | 仅校验字母表、填充与末尾零位，返回精确解码字节长度。 |
| **自适应并行** *(可选)* | `encode_parallel`, `decode_parallel`, `*_with_threads` | 常驻自旋-休眠线程池 + 超 LLC 多核 NT 流式（i7-10700 8 核 **108.3 / 79.7 GB/s**，Zen 5 4 核 **252.5 / 240.4 GB/s**）。 |

> **校验与错误处理约定**：`STANDARD` 要求规范的 `=` 填充并拒绝空白字符。设置 `ignore_whitespace: true` 后**仅**跳过 ASCII 空格（`' '`）、制表符（`'\t'`）、CR（`'\r'`）与 LF（`'\n'`），绝不跳过任意非法 MIME 杂字符。设置 `padding: false` 时禁止出现 `=`。所有模式均严格拒绝非零末尾填充位，并在出错时通过 `Error::InvalidByte { offset, byte }` 返回原始输入中的精确字节与偏移。解码失败时调用方缓冲区或流式 `Decoder` 可能已写入部分前缀输出，若业务要求整条消息原子有效，应在报错时丢弃已写入前缀。

---

## 架构设计

![解码流水线与精确长度 SIMD 内核](figures/decode-pipeline.svg)

![CPU 特性分派与安全回退](figures/cpu-dispatch.svg)

![缓存感知编码与非临时流式策略](figures/encode-streaming.svg)

---

## 性能实测

### AVX-512 与其他 CPU（v0.5.2）

AMD EPYC Zen 5（InstaBox 云主机，AVX-512 VBMI/VBMI2）单核 3 进程中位数严格编解码，单位 GB/s，越高越好，三项依次为 `yolow64` / `base64-turbo` / `simdutf`，加粗为最快。

| 输入 | 编码 | 解码 |
|---:|---|---|
| **768 B** | **94.9** / 67.4 / 86.4 | **74.7** / 25.5 / 26.0 |
| **1536 B** | **131.2** / 81.6 / 82.0 | **92.5** / 40.6 / 37.7 |
| **8 KiB** | **141.3** / 125.6 / 99.4 | **105.6** / 84.3 / 53.3 |
| **16 KiB** | **147.0** / 136.4 / 120.1 | **109.1** / 87.5 / 58.0 |
| **64 KiB** | 79.4 / 76.9 / **79.5** | **90.6** / 82.0 / 61.1 |
| **256 KiB** | **94.9** / 93.2 / 94.3 | **100.7** / 88.2 / 60.1 |
| **1 MiB** | **51.9** / 42.6 / 47.4 | **50.9** / 43.5 / 46.3 |
| **4 MiB** | **41.4** / 34.1 / 29.9 | 41.5 / 42.4 / **42.8** |

同一 Zen 5 主机（v0.5.2）上：短编码 **1.89–2.61 ns**、短解码 **2.41–3.70 ns**（18/18 项全部第一）；CRLF MIME-76 解码 **11.5–58.3 GB/s**（256 B–4 MiB，5/5 项全部第一，最高达 `simdutf` 的 2.93×）。同主机 4 核并行（测于 v0.5.0）：1 MiB 编码 **252.5 GB/s**、解码 **240.4 GB/s**，16 MiB 4T NT64 解码 **74.7 GB/s**。Skylake-SP（BW 档，v0.4.0）与 Zen 3（AVX2，v0.4.0）数据见 [`benchmarks/cross-arch.md`](../benchmarks/cross-arch.md)。

### Intel i7-10700（AVX2）实测，测于 v0.5.0

本节于 2026-12-01 以 v0.5.0 重测（7 库横评与冷流式为 3 进程中位数，`yolow64` `decode_quick` 为 6 进程中位数；`Turbo-Base64` 列沿用同一 `Intel Core i7-10700` 主机 v0.4.0 同条件数据，Linux x86-64，Rust 1.99.0，`lto = "fat"`，`codegen-units = 1`，`taskset -c 4` 绑核）。详见 [`benchmarks/README.md`](../benchmarks/README.md) 与 [`research/`](../research/README.md)。

### 1. 短输入延迟（8 B – 128 B，ns/call，越低越好）

| 输入 | 编码长度 | `yolow64` v0.5.0 编码 | 最快编码 | `yolow64` v0.5.0 解码 | 最快解码 | 次优解码 |
|---:|---:|---:|---|---:|---|---|
| **8 B** | 12 字符 | **4.38** | **4.38 (`yolow64`)** | **4.43** | **4.43 (`yolow64`)** | 7.91 (`Turbo-Base64`) |
| **12 B** | 16 字符 | **4.16** | **4.16 (`yolow64`)** | **3.94** | **3.94 (`yolow64`)** | 8.89 (`Turbo-Base64`) |
| **16 B** | 24 字符 | **4.81** | **4.81 (`yolow64`)** | **4.62** | **4.62 (`yolow64`)** | 8.58 (`Turbo-Base64`) |
| **24 B** | 32 字符 | **4.58** | **4.58 (`yolow64`)** | **4.16** | **4.16 (`yolow64`)** | 10.60 (`Turbo-Base64`) |
| **32 B** | 44 字符 | **5.69** | **5.69 (`yolow64`)** | **5.69** | **5.69 (`yolow64`)** | 10.38 (`base64-simd`) |
| **48 B** | 64 字符 | **5.46** | **5.46 (`yolow64`)** | **5.33** | **5.33 (`yolow64`)** | 12.70 (`Turbo-Base64`) |
| **64 B** | 88 字符 | **6.76** | **6.76 (`yolow64`)** | **7.04** | **7.04 (`yolow64`)** | 12.80 (`Turbo-Base64`) |
| **96 B** | 128 字符 | **6.99** | **6.99 (`yolow64`)** | **7.63** | **7.63 (`yolow64`)** | 16.83 (`Turbo-Base64`) |
| **128 B** | 172 字符 | **9.56** | **9.56 (`yolow64`)** | **10.24** | **10.24 (`yolow64`)** | 18.78 (`base64-turbo`) |

![短输入解码延迟 — 全部 9 个尺寸](figures/short-all.svg)

在 v0.5.0 中，`yolow64` 短编码延迟较 v0.4.0 降低 **18–33%**，并**包揽全部 9 / 9 项短编码与 9 / 9 项短解码第 1**。

---

### 2. 大块解码吞吐（8 KiB – 4 MiB，GB/s，越高越好）

在同等 100% 全量块校验（`Turbo-Base64` 启用 `FULLCHECK=1`；见 [`research/turbo-check.md`](../research/turbo-check.md)）下，`yolow64` v0.5.0 在 **8 KiB 至 4 MiB 全部 6 个尺寸均排名第 1**：

| 输入 | `yolow64` v0.5.0 | `Turbo (FULLCHECK)`* | `encodify` | `base64-turbo` | `simdutf` | `base64-simd` |
|---:|---:|---:|---:|---:|---:|---:|
| **8 KiB** | **21.95** | 19.39 | 19.63 | 18.91 | 15.92 | 8.07 |
| **16 KiB** | **21.93** | 19.75 | 18.82 | 18.25 | 14.63 | 8.01 |
| **64 KiB** | **22.38** | 19.52 | 18.62 | 18.11 | 14.70 | 7.98 |
| **256 KiB** | **22.45** | 16.17 | 16.69 | 16.53 | 13.34 | 7.86 |
| **1 MiB** | **22.37** | 16.24 | 16.66 | 16.48 | 13.40 | 7.82 |
| **4 MiB** | **18.47** | 12.40 | 11.49 | 12.41 | 11.00 | 6.46 |

\* `Turbo-Base64 (FULLCHECK)` 为同一 i7-10700 主机 v0.4.0 测量数据。

![大块解码吞吐](figures/decode-all.svg)

---

### 3. 大块编码吞吐（GB/s，越高越好）

| 输入 | `yolow64` v0.5.0 | `Turbo-Base64`* | `encodify` | `base64-turbo` | `simdutf` | `base64-simd` |
|---:|---:|---:|---:|---:|---:|---:|
| **8 KiB** | **24.72** | 23.8 | 21.88 | 21.41 | 19.55 | 11.01 |
| **64 KiB** | **24.61** | 23.5 | 21.61 | 21.36 | 19.15 | 10.76 |
| **1 MiB** | **23.42** | 20.1 | 19.40 | 19.27 | 17.10 | 10.38 |
| **4 MiB** | **19.13** | 14.0 | 15.27 | 14.56 | 13.63 | 9.16 |

借助 4×2 模调度软件流水线，`yolow64` v0.5.0 在 8–64 KiB 达到 **24.6–24.7 GB/s**，4 MiB 达到 **19.1 GB/s**（较 v0.4.0 提升 +31%），在所有大块编码尺寸领先。

![22 库编码吞吐排行榜](figures/encode-all.svg)

### 4. CRLF 宽容解码（GB/s，越高越好）

| 输入 | `yolow64` v0.5.0（原生） | `encodify`（原生） | `simdutf`（原生） | `base64-turbo`（过滤+严格） |
|---:|---:|---:|---:|---:|
| **4 KiB** | **13.42** | 9.69 | 7.91 | 0.79 |
| **64 KiB** | **16.51** | 10.47 | 8.15 | 0.88 |
| **1 MiB** | **16.64** | 10.08 | 7.88 | 0.86 |
| **4 MiB** | **14.05** | 8.07 | 7.05 | 0.81 |

---

## 背景与许可证

在研发 [PageSift](https://github.com/YOLOW92/pagesift) 时，我们需要为浏览器截图、MCP 资源和代理认证处理大量 Base64 数据——这些场景对严格 RFC 校验、内存分配控制和实际吞吐量提出了同样高的要求。`yolow64` 将这套编解码器独立为无运行时第三方依赖的开源库。

采用 [MIT](../LICENSE) 许可证发布。第三方基准测试归属及许可声明见 [THIRD-PARTY.md](../THIRD-PARTY.md)。
