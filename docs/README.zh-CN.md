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

- **AVX-512 内核（0.4 新增）**：运行时分派的 VBMI2 / VBMI / BW 三档实现（`src/avx512/`，`vpmultishiftqb` + `vpermb` 编码、`vpermt2b` 解码、无分支 `vpcompressb` 空白过滤）。在 AMD Zen 5 上：8 KiB 编码 **164.6 GB/s**、16 KiB 解码 **101.4 GB/s**（`base64-turbo` 为 145.1 / 91.4，`simdutf` 为 110.5 / 62.2），短编码与短解码 9 个尺寸全部第一，同一核心上为 AVX2 路径的 2.8–4.9 倍；在 Skylake-SP（AVX-512 BW，无 VBMI）上自 4 KiB 起为 AVX2 的 1.27–1.95 倍。细节与限制见 [`benchmarks/cross-arch.md`](../benchmarks/cross-arch.md)。
- **短输入编解码全尺寸第一（18 / 18 项，8 B – 128 B）**：手写 AVX2 短编码器与专属短解码内核（`decode12`、`decode24`、`decode44`、`decode88` 与单遍直线 `decode172`），配合无填充精确长度直通路径（`16 / 32 / 64 / 128` 字符），在 8 库横评的全部 9 个短解码与 9 个短编码尺寸中均排名第 1（`8 B` 解码 **4.62 ns**、`64 B` 解码 **7.00 ns**、`128 B` 解码 **10.04 ns**；`12 B` 编码 **6.05 ns**、`64 B` 编码 **8.66 ns**、`128 B` 编码 **11.60 ns**）。
- **全量校验大块解码全尺寸第一（8 KiB – 4 MiB）**：手写 4-shuffle AVX2 System V 汇编内核（`decode_asm.rs`）通过 De Morgan 恒等式 `vpandn` 单指令全域校验、Standard 字母表单调分离 `vpminub 63` 夹紧（每 32 B 仅 4 次 `vpshufb` / 12 向量 ALU uops）以及不抢占 Port 5 的无符号饱和 `vpaddusb` 误差树，在 **100% 校验每个数据块及末尾填充位**的前提下，于 8 KiB–1 MiB 全程保持 **21.0–21.7 GB/s**，4 MiB 达 **17.50 GB/s**。
- **CRLF / MIME-76 宽容解码全尺寸第一（4 KiB – 4 MiB）**：基于半字节自动机的 2 指令 `vpshufb` 空白分类与 2 行 MIME-76 融合尾部打包（2 行 -> 5 YMM 块），在 4 KiB–1 MiB 实测达 **12.8–15.7 GB/s**（较 `encodify` 快 **1.3–1.6×**，较 `simdutf` 快 **1.6–2.1×**）。
- **23.4 GB/s 峰值编码与缓存感知的非临时流式写入**。抗伪 4K Aliasing 的手写 AVX2 汇编编码内核（`encode_asm.rs`）在 4 KiB 达 **23.4 GB/s**，在 16 KiB 和 64 KiB 达 **23.3 GB/s**，在 1 MiB 达 **22.6 GB/s**。此前的冷缓冲区测试中，`encode_streaming` 在 4 KiB–4 MiB 的吞吐量提升至 **1.45–1.62 倍**。v0.4.0 复测中，`decode_streaming` 在 16 KiB–4 MiB 的冷解码吞吐量提升至 **1.21–1.41 倍**。`encode_to_writer` 使用固定 64 KiB 缓冲块控制峰值 RSS。
- **独立硬件特性分派 & 零运行时依赖**：运行时仅依赖 Rust 标准库（`std`）。CPU 只分类一次为单一档位（AVX-512 VBMI2 > VBMI > BW > AVX2 > 标量），`BMI2` 独立检测，绝不在不支持的处理器上触发非法指令；同时内置 `AArch64 NEON` 与通用标量回退路径，保证完全一致的字节输出与错误偏移。

---

## 安装

```toml
[dependencies]
yolow64 = "0.4"
```

如需启用缓存感知的多线程并行编解码：

```toml
[dependencies]
yolow64 = { version = "0.4", features = ["parallel"] }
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
| **零分配切片 API** | `Codec::encode`, `Codec::decode`, `Codec::encoded_len`, `Codec::max_decoded_len` | 直接写入调用方提供的 `&mut [u8]` 缓冲区并返回写入字节数，无堆分配。 |
| **拥有型与追加 API** | `encode_to_string`, `append_encode`, `decode_to_vec`, `append_decode`, `encode_data_url` | 直接写入 `Vec` 预留容量，省去预先清零开销。 |
| **流式与受限内存 I/O** | `Codec::encode_streaming`, `Codec::decode_streaming`, `Codec::encode_to_writer`, `Decoder::new / feed / finish` | 4 KiB 起启用非临时存储的一次性冷缓冲编解码、固定 64 KiB 缓冲的 `Write` 输出及流式状态机解码。 |
| **原位校验** | `Codec::validate` | 仅校验字母表、填充与末尾零位，返回精确解码字节长度。 |
| **自适应并行** *(可选)* | `encode_parallel`, `decode_parallel`, `*_with_threads` | 根据输入尺寸与检测到的 CPU LLC 自动选择最优线程数（4 MiB 编码 **38.6–40.7 GB/s**、解码 **37.2–39.6 GB/s**）。 |

> **校验与错误处理约定**：`STANDARD` 要求规范的 `=` 填充并拒绝空白字符。设置 `ignore_whitespace: true` 后**仅**跳过 ASCII 空格（`' '`）、制表符（`'\t'`）、CR（`'\r'`）与 LF（`'\n'`），绝不跳过任意非法 MIME 杂字符。设置 `padding: false` 时禁止出现 `=`。所有模式均严格拒绝非零末尾填充位，并在出错时通过 `Error::InvalidByte { offset, byte }` 返回原始输入中的精确字节与偏移。解码失败时调用方缓冲区或流式 `Decoder` 可能已写入部分前缀输出，若业务要求整条消息原子有效，应在报错时丢弃已写入前缀。

---

## 架构设计

![解码流水线与精确长度 SIMD 内核](figures/decode-pipeline.svg)

![CPU 特性分派与安全回退](figures/cpu-dispatch.svg)

![缓存感知编码与非临时流式策略](figures/encode-streaming.svg)

---

## 性能实测

### AVX-512 与其他 CPU（v0.4.0）

AMD EPYC Zen 5（AVX-512 VBMI/VBMI2）单核严格编解码，单位 GB/s，越高越好，三项依次为 `yolow64` / `base64-turbo` / `simdutf`，加粗为最快。

| 输入 | 编码 | 解码 |
|---:|---|---|
| **1536 B** | **129.1** / 64.8 / 71.5 | **97.6** / 43.4 / 41.5 |
| **8 KiB** | **164.6** / 145.1 / 110.5 | **98.3** / 91.6 / 58.3 |
| **16 KiB** | **163.0** / 146.6 / 130.8 | **101.4** / 91.4 / 62.2 |
| **64 KiB** | 81.0 / **84.8** / 85.0 | 82.5 / **89.4** / 65.5 |
| **1 MiB** | **54.9** / 47.3 / 52.4 | **54.9** / 47.5 / 49.3 |
| **4 MiB** | **40.9** / 34.1 / 27.3 | 39.5 / 40.3 / **43.7** |

Skylake-SP（BW 档）自 4 KiB 起为 AVX2 的 1.27–1.95 倍（该档位仅在 512 B 及以上启用）。Zen 3（AVX2 档）在全部 9 个短解码尺寸上第一，多数大块尺寸领先，个别例外见 [`benchmarks/cross-arch.md`](../benchmarks/cross-arch.md)。Zen 5 与 Skylake-SP 数据为云主机单次会话中位数，1 MiB 以上噪声较大。

### Intel i7-10700（AVX2）8 库横评，测于 v0.4.0

本节于 2026-11-27 以 v0.4.0 重测（8 库对比 3 个进程，`yolow64` 解码 6 个进程）。所有 8 库对比均在同一台机器、同一确定性输入与 64 字节对齐的复用缓冲区上重测完成（`Intel Core i7-10700` Comet Lake，AVX2 + BMI2，无 AVX-512，Linux x86-64，Rust 1.99.0，`lto = "fat"`，`codegen-units = 1`，通过 `taskset -c 4` 绑核）。完整的复现命令、每轮原始 CSV 与硬件计数器报告见 [`benchmarks/README.md`](../benchmarks/README.md) 与 [`research/`](../research/README.md)。

### 1. 短输入延迟（8 B – 128 B，ns/call，越低越好）

| 输入 | 编码长度 | `yolow64` 编码 | 最快编码 | `yolow64` 解码 | 最快解码 | 次优解码 |
|---:|---:|---:|---|---:|---|---|
| **8 B** | 12 字符 | **6.56** | **6.56 (`yolow64`)** | **4.62** | **4.62 (`yolow64`)** | 7.91 (`Turbo-Base64`) |
| **12 B** | 16 字符 | **6.05** | **6.05 (`yolow64`)** | **3.94** | **3.94 (`yolow64`)** | 8.89 (`Turbo-Base64`) |
| **16 B** | 24 字符 | **6.72** | **6.72 (`yolow64`)** | **4.62** | **4.62 (`yolow64`)** | 8.58 (`Turbo-Base64`) |
| **24 B** | 32 字符 | **6.41** | **6.41 (`yolow64`)** | **4.38** | **4.38 (`yolow64`)** | 10.60 (`Turbo-Base64`) |
| **32 B** | 44 字符 | **7.90** | **7.90 (`yolow64`)** | **5.69** | **5.69 (`yolow64`)** | 10.48 (`base64-simd`) |
| **48 B** | 64 字符 | **7.44** | **7.44 (`yolow64`)** | **5.48** | **5.48 (`yolow64`)** | 12.70 (`Turbo-Base64`) |
| **64 B** | 88 字符 | **8.66** | **8.66 (`yolow64`)** | **7.00** | **7.00 (`yolow64`)** | 12.80 (`Turbo-Base64`) |
| **96 B** | 128 字符 | **9.45** | **9.45 (`yolow64`)** | **7.42** | **7.42 (`yolow64`)** | 16.83 (`Turbo-Base64`) |
| **128 B** | 172 字符 | **11.60** | **11.60 (`yolow64`)** | **10.04** | **10.04 (`yolow64`)** | 18.84 (`base64-turbo`) |

![短输入解码延迟 — 全部 9 个尺寸](figures/short-all.svg)

在 v0.4.0 中，`yolow64` 在 8 库短输入测试中**包揽全部 9 / 9 项短解码第 1**（即使对比 `Turbo-Base64` 默认的 25% 抽检构建也全面胜出）以及**全部 9 / 9 项短编码第 1**。

---

### 2. 大块解码吞吐（8 KiB – 4 MiB，GB/s，越高越好）

在同等 100% 全量块校验（`Turbo-Base64` 启用 `FULLCHECK=1`；其默认构建仅校验 25% 数据块的反汇编验证见 [`research/turbo-check.md`](../research/turbo-check.md)）下，`yolow64` v0.4.0 在 **8 KiB 至 4 MiB 全部 6 个尺寸中均排名第 1**（且自 256 KiB 起连默认 25% 抽检的 `Turbo-Base64` 也已反超）：

| 输入 | `yolow64` v0.4.0 | `Turbo (FULLCHECK)` | `encodify` | `base64-turbo` | `simdutf` | `base64 (SIMD)` | `base64-simd` | `base64 (scalar)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **8 KiB** | **21.66** | 19.39 | 19.73 | 18.92 | 16.10 | 12.38 | 8.08 | 2.09 |
| **16 KiB** | **21.04** | 19.75 | 18.58 | 17.87 | 14.54 | 12.25 | 7.96 | 2.08 |
| **64 KiB** | **21.49** | 19.52 | 18.02 | 17.80 | 14.29 | 12.22 | 7.92 | 2.07 |
| **256 KiB** | **21.47** | 16.17 | 16.63 | 16.35 | 13.28 | 11.74 | 7.85 | 2.08 |
| **1 MiB** | **21.52** | 16.24 | 16.19 | 15.95 | 12.76 | 10.71 | 7.68 | 2.07 |
| **4 MiB** | **17.50** | 12.40 | 9.39 | 10.38 | 9.35 | 8.11 | 6.03 | 1.88 |

![大块解码吞吐](figures/decode-all.svg)

---

### 3. 大块编码吞吐与 22 库排行榜（GB/s，越高越好）

| 输入 | `yolow64` v0.4.0 | `Turbo-Base64` | `encodify` | `base64-turbo` | `simdutf` | `base64-simd` | `base64 (SIMD)` | `base64 (scalar)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **8 KiB** | 23.0 | **23.8** | 21.4 | 21.0 | 19.4 | 10.8 | 10.1 | 2.5 |
| **64 KiB** | 23.3 | **23.5** | 21.3 | 21.1 | 19.2 | 10.7 | 10.0 | 2.5 |
| **1 MiB** | **22.6** | 20.1 | 18.9 | 18.3 | 16.8 | 10.1 | 9.2 | 2.5 |
| **4 MiB** | **14.6** | 14.0 | 13.0 | 10.5 | 11.3 | 7.7 | 7.3 | 2.3 |

大块编码中，`Turbo-Base64` 在 8、16、64 KiB 领先，`yolow64` 在 256 KiB、1 MiB 和 4 MiB 领先。22 库图表中，`yolow64` 使用本次 v0.4.0 数据，其余库沿用此前的编码测试数据。

![22 库编码吞吐排行榜](figures/encode-all.svg)

### 4. CRLF 宽容解码（GB/s，越高越好）

| 输入 | `yolow64` v0.4.0（原生） | `encodify`（原生） | `simdutf`（原生） | `Turbo-Base64`（过滤+严格） |
|---:|---:|---:|---:|---:|
| **4 KiB** | **12.8** | 9.9 | 7.9 | 0.9 |
| **64 KiB** | **15.7** | 10.4 | 8.1 | 0.9 |
| **1 MiB** | **15.6** | 9.7 | 7.4 | 0.9 |
| **4 MiB** | **11.1** | 6.8 | 5.8 | 0.8 |

---

## 背景与许可证

在研发 [PageSift](https://github.com/YOLOW92/pagesift) 时，我们需要为浏览器截图、MCP 资源和代理认证处理大量 Base64 数据——这些场景对严格 RFC 校验、内存分配控制和实际吞吐量提出了同样高的要求。`yolow64` 将这套编解码器独立为无运行时第三方依赖的开源库。

采用 [MIT](../LICENSE) 许可证发布。第三方基准测试归属及许可声明见 [THIRD-PARTY.md](../THIRD-PARTY.md)。
