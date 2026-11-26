//! Cross-OS x86-64 `global_asm!` helper macros (Linux/ELF, Windows/COFF, macOS/Mach-O).
//!
//! All assembly kernels use the System V AMD64 calling convention and are
//! declared in Rust as `unsafe extern "sysv64"`, so LLVM automatically bridges
//! Win64 <-> SysV64 argument registers and callee-saved XMM6..XMM15 on Windows.
//! Every kernel is a leaf function that never modifies `%rsp` and ends with
//! `vzeroupper` before `ret`.

#[cfg(any(target_os = "macos", target_os = "ios"))]
macro_rules! x86_global_asm {
    ($body:literal) => {
        ::std::arch::global_asm!(
            r#"
            .text
            .macro YOLOW_FN name
            .globl _\name
            .private_extern _\name
            .p2align 5
            _\name:
            .endm
            .macro YOLOW_END name
            .endm
            "#,
            $body,
            r#"
            .purgem YOLOW_FN
            .purgem YOLOW_END
            "#,
            options(att_syntax)
        );
    };
}

#[cfg(target_os = "windows")]
macro_rules! x86_global_asm {
    ($body:literal) => {
        ::std::arch::global_asm!(
            r#"
            .text
            .macro YOLOW_FN name
            .globl \name
            .p2align 5
            \name:
            .endm
            .macro YOLOW_END name
            .endm
            "#,
            $body,
            r#"
            .purgem YOLOW_FN
            .purgem YOLOW_END
            "#,
            options(att_syntax)
        );
    };
}

#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "ios")))]
macro_rules! x86_global_asm {
    ($body:literal) => {
        ::std::arch::global_asm!(
            r#"
            .text
            .macro YOLOW_FN name
            .globl \name
            .hidden \name
            .type \name, @function
            .p2align 5
            \name:
            .endm
            .macro YOLOW_END name
            .size \name, .-\name
            .endm
            "#,
            $body,
            r#"
            .purgem YOLOW_FN
            .purgem YOLOW_END
            "#,
            options(att_syntax)
        );
    };
}
