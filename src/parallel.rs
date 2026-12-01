//! Adaptive multi-threaded encode/decode backed by a zero-dependency
//! persistent spin-then-park worker pool.
//!
//! # Queueing & Hardware Design
//!
//! 1. **Competitive Ski-Rental Spin-Then-Park Pool** (Karlin, Manasse, McGeoch
//!    & Sleator, *Algorithmica* 1994): OS thread creation via `std::thread::scope`
//!    costs ~50–120 µs per call. Persistent cache-line-aligned workers spin for
//!    `~T_wake` before parking on a `Condvar`, cutting warm dispatch latency to
//!    sub-microsecond while burning 0% CPU when idle.
//! 2. **Cache-Aware + Little's Law Multi-Core Streaming**:
//!    - Below the crossover (`MIN_PARALLEL_*`), runs directly on the caller thread.
//!    - Inside LLC (`working_set <= LLC`), scales up to `MAX_CACHE_WORKERS`
//!      cached workers across cache-line-aligned chunks.
//!    - Above LLC (`working_set > LLC`), switches workers to non-temporal
//!      streaming stores (`encode_streaming` / `decode_streaming`) up to
//!      `MAX_STREAM_WORKERS`, multiplying DRAM memory-level parallelism (MLP)
//!      across cores while eliminating read-for-ownership (RFO) write-allocate
//!      traffic.

use std::any::Any;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

use crate::{Codec, Error};

/// Inputs below this size stay single-threaded even with the persistent pool.
const MIN_PARALLEL_ENCODE: usize = 256 * 1024;
const MIN_PARALLEL_DECODE: usize = 256 * 1024;

/// Target minimum input bytes per worker inside LLC.
const TARGET_CHUNK: usize = 128 * 1024;

/// Maximum workers inside the LLC working-set window (caller + background).
const MAX_CACHE_WORKERS: usize = 8;

/// Maximum workers above LLC using non-temporal streaming stores (saturates
/// multi-channel DRAM bandwidth without excessive coherence traffic).
const MAX_STREAM_WORKERS: usize = 4;

/// Hard upper bound on pool capacity (1 caller + 15 persistent background threads).
const MAX_BG_WORKERS: usize = 15;
const MAX_TOTAL_WORKERS: usize = MAX_BG_WORKERS + 1;

/// Spin iterations (~100–200 µs on x86-64) before parking on `Condvar`.
const SPIN_ITERS: u32 = 8_000;

/// Spin iterations in `WaitGuard::wait_all` before yielding the OS thread under
/// CPU oversubscription.
const WAIT_SPIN_ITERS: u32 = 4_096;

/// Conservative fallback LLC size when neither CPUID nor sysfs reports one.
const DEFAULT_CACHE_LIMIT: usize = 8 * 1024 * 1024;

#[derive(Clone, Copy)]
enum JobKind {
    EncodeCached,
    EncodeStreaming,
    DecodeCached,
    DecodeStreaming,
}

#[derive(Clone, Copy)]
struct TaskDescriptor {
    src: *const u8,
    dst: *mut u8,
    in_len: usize,
    out_len: usize,
    codec: Codec,
    kind: JobKind,
}

impl TaskDescriptor {
    const EMPTY: Self = Self {
        src: std::ptr::null(),
        dst: std::ptr::null_mut(),
        in_len: 0,
        out_len: 0,
        codec: crate::STANDARD,
        kind: JobKind::EncodeCached,
    };
}

/// One cache-line-isolated persistent worker slot.
#[repr(align(64))]
struct WorkerSlot {
    epoch: AtomicU64,
    done_epoch: AtomicU64,
    parked: AtomicBool,
    park_mu: Mutex<()>,
    park_cv: Condvar,
    task: UnsafeCell<TaskDescriptor>,
    result: UnsafeCell<Result<usize, Error>>,
    panic_payload: UnsafeCell<Option<Box<dyn Any + Send>>>,
}

// SAFETY: Accesses to `task`, `result`, and `panic_payload` are strictly
// synchronized via `DISPATCH_LOCK` + `epoch` (Release/Acquire) and
// `done_epoch` (Release/Acquire) happens-before edges.
unsafe impl Sync for WorkerSlot {}

impl WorkerSlot {
    const fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            done_epoch: AtomicU64::new(0),
            parked: AtomicBool::new(false),
            park_mu: Mutex::new(()),
            park_cv: Condvar::new(),
            task: UnsafeCell::new(TaskDescriptor::EMPTY),
            result: UnsafeCell::new(Ok(0)),
            panic_payload: UnsafeCell::new(None),
        }
    }
}

struct WorkerPool {
    dispatch_lock: Mutex<()>,
    spawned: AtomicUsize,
    next_epoch: AtomicU64,
    slots: [WorkerSlot; MAX_BG_WORKERS],
}

impl WorkerPool {
    const fn new() -> Self {
        Self {
            dispatch_lock: Mutex::new(()),
            spawned: AtomicUsize::new(0),
            next_epoch: AtomicU64::new(0),
            slots: [const { WorkerSlot::new() }; MAX_BG_WORKERS],
        }
    }

    fn ensure_workers(&self, needed: usize) {
        let mut current = self.spawned.load(Ordering::Acquire);
        while current < needed {
            let idx = current;
            let res = std::thread::Builder::new()
                .name(format!("yolow64-w{idx}"))
                .spawn(move || worker_main(idx));
            if res.is_err() {
                break;
            }
            current += 1;
            self.spawned.store(current, Ordering::Release);
        }
    }
}

static POOL: WorkerPool = WorkerPool::new();

#[inline]
fn run_task(task: TaskDescriptor) -> Result<usize, Error> {
    // SAFETY: Caller guarantees `src..src+in_len` and `dst..dst+out_len` are
    // valid, disjoint slices that stay alive until `done_epoch` is observed.
    let input = unsafe { std::slice::from_raw_parts(task.src, task.in_len) };
    let output = unsafe { std::slice::from_raw_parts_mut(task.dst, task.out_len) };
    match task.kind {
        JobKind::EncodeCached => task.codec.encode(input, output),
        JobKind::EncodeStreaming => task.codec.encode_streaming(input, output),
        JobKind::DecodeCached => task.codec.decode(input, output),
        JobKind::DecodeStreaming => task.codec.decode_streaming(input, output),
    }
}

fn worker_main(idx: usize) {
    let slot = &POOL.slots[idx];
    let mut last_epoch = 0u64;
    loop {
        let mut ep = slot.epoch.load(Ordering::Acquire);
        if ep == last_epoch {
            for _ in 0..SPIN_ITERS {
                std::hint::spin_loop();
                ep = slot.epoch.load(Ordering::Acquire);
                if ep != last_epoch {
                    break;
                }
            }
        }
        if ep == last_epoch {
            let mut guard = slot
                .park_mu
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            loop {
                slot.parked.store(true, Ordering::SeqCst);
                ep = slot.epoch.load(Ordering::SeqCst);
                if ep != last_epoch {
                    slot.parked.store(false, Ordering::Relaxed);
                    break;
                }
                guard = slot
                    .park_cv
                    .wait(guard)
                    .unwrap_or_else(|poison| poison.into_inner());
            }
        }
        last_epoch = ep;

        // SAFETY: `epoch` Acquire pairs with dispatcher's SeqCst store after writing `task`.
        let task = unsafe { *slot.task.get() };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_task(task))) {
            Ok(res) => unsafe {
                *slot.result.get() = res;
                *slot.panic_payload.get() = None;
            },
            Err(payload) => unsafe {
                *slot.panic_payload.get() = Some(payload);
            },
        }
        slot.done_epoch.store(ep, Ordering::Release);
    }
}

/// Ensures every dispatched background worker finishes touching borrowed slices
/// before the caller's stack frame returns or unwinds.
struct WaitGuard {
    active_bg: usize,
    ep: u64,
    waited: bool,
}

impl WaitGuard {
    fn wait_all(&mut self) {
        if self.waited {
            return;
        }
        for i in 0..self.active_bg {
            let slot = &POOL.slots[i];
            let mut spins = 0u32;
            while slot.done_epoch.load(Ordering::Acquire) != self.ep {
                if spins < WAIT_SPIN_ITERS {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    std::thread::yield_now();
                    spins = 0;
                }
            }
        }
        self.waited = true;
    }
}

impl Drop for WaitGuard {
    fn drop(&mut self) {
        self.wait_all();
    }
}

/// Execute `tasks[0]` on the calling thread and `tasks[1..count]` on persistent
/// pool workers. Returns `None` if the pool is already busy (contention /
/// re-entrancy), allowing the caller to fall back cleanly to single-threaded.
fn dispatch_tasks(tasks: &[TaskDescriptor], results: &mut [Result<usize, Error>]) -> Option<()> {
    let count = tasks.len();
    debug_assert!((2..=MAX_TOTAL_WORKERS).contains(&count));
    // Recover cleanly if a previous caller unwound while holding `dispatch_lock`:
    // `WaitGuard::drop` always drains every active worker before the lock releases.
    let lock = match POOL.dispatch_lock.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(poison)) => poison.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    let bg_needed = count - 1;
    POOL.ensure_workers(bg_needed);
    let active_bg = bg_needed.min(POOL.spawned.load(Ordering::Acquire));
    if active_bg == 0 {
        return None;
    }
    let ep = POOL.next_epoch.fetch_add(1, Ordering::Relaxed) + 1;

    // Publish background tasks 1..=active_bg.
    for i in 0..active_bg {
        let slot = &POOL.slots[i];
        // SAFETY: We hold `dispatch_lock` and previous job completed all slots.
        unsafe { *slot.task.get() = tasks[i + 1] };
        slot.epoch.store(ep, Ordering::SeqCst);
        if slot.parked.load(Ordering::SeqCst) {
            let _g = slot
                .park_mu
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            slot.park_cv.notify_one();
        }
    }

    let mut guard = WaitGuard {
        active_bg,
        ep,
        waited: false,
    };

    // Execute chunk 0 (and any unspawned overflow chunks) on the calling thread.
    results[0] = run_task(tasks[0]);
    for i in (active_bg + 1)..count {
        results[i] = run_task(tasks[i]);
    }

    guard.wait_all();

    let mut first_panic: Option<Box<dyn Any + Send>> = None;
    for i in 0..active_bg {
        let slot = &POOL.slots[i];
        // SAFETY: `guard.wait_all()` observed `done_epoch == ep` with Acquire.
        unsafe {
            if let Some(p) = (*slot.panic_payload.get()).take() {
                if first_panic.is_none() {
                    first_panic = Some(p);
                }
            } else {
                results[i + 1] = *slot.result.get();
            }
        }
    }
    // Release `dispatch_lock` before resuming any worker panic so the mutex is
    // not poisoned unnecessarily.
    drop(lock);
    if let Some(panic) = first_panic {
        std::panic::resume_unwind(panic);
    }
    Some(())
}

/// Last-level cache size from CPUID on x86_64, or sysfs on other Linux
/// architectures. `None` means scheduling uses the conservative fallback.
fn detected_llc() -> Option<usize> {
    static LLC: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *LLC.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            crate::cpu::llc_bytes()
        }
        #[cfg(all(not(target_arch = "x86_64"), target_os = "linux"))]
        {
            linux_llc_bytes()
        }
        #[cfg(all(not(target_arch = "x86_64"), not(target_os = "linux")))]
        {
            None
        }
    })
}

#[cfg(all(not(target_arch = "x86_64"), target_os = "linux"))]
fn linux_llc_bytes() -> Option<usize> {
    for cpu in 0..16 {
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3/size");
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let text = text.trim();
        let (number, scale) = if let Some(n) = text.strip_suffix('K') {
            (n, 1024usize)
        } else if let Some(n) = text.strip_suffix('M') {
            (n, 1024 * 1024)
        } else if let Some(n) = text.strip_suffix('G') {
            (n, 1024 * 1024 * 1024)
        } else {
            (text, 1usize)
        };
        if let Ok(n) = number.parse::<usize>() {
            let total = n.saturating_mul(scale);
            if total >= 1024 * 1024 {
                return Some(total);
            }
        }
    }
    None
}

fn llc_cache_limit() -> usize {
    detected_llc().unwrap_or(DEFAULT_CACHE_LIMIT)
}

fn available_parallelism() -> usize {
    static AVAILABLE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    })
}

impl Codec {
    /// Pure worker-count & streaming policy: returns `(workers, use_streaming)`.
    #[allow(clippy::too_many_arguments)]
    fn parallel_plan_for(
        self,
        len: usize,
        output_len: usize,
        min_len: usize,
        max_cache_workers: usize,
        max_stream_workers: usize,
        cache_limit: usize,
        available: usize,
    ) -> (usize, bool) {
        let available = available.min(MAX_TOTAL_WORKERS);
        if len < min_len || available < 2 {
            return (1, false);
        }
        let working_set = len.saturating_add(output_len);
        if working_set > cache_limit {
            let cap = max_stream_workers.min(available);
            if cap < 2 {
                return (1, false);
            }
            return (cap, true);
        }
        let cap = max_cache_workers.min(available);
        if cap < 2 {
            return (1, false);
        }
        (cap.min(len.div_ceil(TARGET_CHUNK).max(2)), false)
    }

    /// Encode using multiple threads when the input is large enough.
    ///
    /// The output bytes are identical to [`Codec::encode`]. Small inputs use
    /// the single-threaded implementation directly.
    pub fn encode_parallel(self, input: &[u8], output: &mut [u8]) -> Result<usize, Error> {
        if input.len() < MIN_PARALLEL_ENCODE {
            return self.encode(input, output);
        }
        self.encode_parallel_impl(
            input,
            output,
            MAX_CACHE_WORKERS,
            MAX_STREAM_WORKERS,
            MIN_PARALLEL_ENCODE,
            llc_cache_limit(),
        )
    }

    fn encode_parallel_impl(
        self,
        input: &[u8],
        output: &mut [u8],
        max_cache_workers: usize,
        max_stream_workers: usize,
        min_len: usize,
        cache_limit: usize,
    ) -> Result<usize, Error> {
        let len = self.encoded_len(input.len()).ok_or(Error::InvalidLength)?;
        if output.len() < len {
            return Err(Error::OutputTooSmall);
        }
        let (workers, use_streaming) = self.parallel_plan_for(
            input.len(),
            len,
            min_len,
            max_cache_workers,
            max_stream_workers,
            cache_limit,
            available_parallelism(),
        );
        if workers <= 1 {
            return self.encode(input, output);
        }

        let groups = input.len() / 3;
        let workers = workers.min(groups.max(1)).min(MAX_TOTAL_WORKERS);
        if workers <= 1 {
            return self.encode(input, output);
        }

        // Round each common chunk down to 16 groups (48 input -> 64 output
        // bytes = one cache line) when large enough, eliminating false sharing
        // at worker boundaries; fall back to 4 groups (16 output bytes) for
        // tiny forced-parallel inputs.
        let per = groups / workers;
        let base = if per >= 16 { per & !15 } else { per & !3 };
        if base == 0 {
            return self.encode(input, output);
        }

        let kind = if use_streaming {
            JobKind::EncodeStreaming
        } else {
            JobKind::EncodeCached
        };
        let mut tasks = [TaskDescriptor::EMPTY; MAX_TOTAL_WORKERS];
        let mut results = [Ok(0usize); MAX_TOTAL_WORKERS];
        let src_base = input.as_ptr();
        let dst_base = output.as_mut_ptr();
        let mut in_at = 0usize;
        let mut out_at = 0usize;
        for (i, task) in tasks.iter_mut().enumerate().take(workers) {
            let chunk_groups = if i + 1 == workers {
                groups - base * (workers - 1)
            } else {
                base
            };
            let in_len = if i + 1 == workers {
                input.len() - in_at
            } else {
                chunk_groups * 3
            };
            let out_len = if i + 1 == workers {
                len - out_at
            } else {
                chunk_groups * 4
            };
            // SAFETY: disjoint sub-ranges strictly within `input` and `output[..len]`.
            *task = TaskDescriptor {
                src: unsafe { src_base.add(in_at) },
                dst: unsafe { dst_base.add(out_at) },
                in_len,
                out_len,
                codec: self,
                kind,
            };
            in_at += chunk_groups * 3;
            out_at += chunk_groups * 4;
        }

        if dispatch_tasks(&tasks[..workers], &mut results[..workers]).is_none() {
            return self.encode(input, output);
        }

        let mut written = 0usize;
        for res in &results[..workers] {
            written += (*res)?;
        }
        Ok(written)
    }

    /// Like [`Codec::encode_parallel`], but caps the worker count.
    ///
    /// `threads` is clamped to the number of available CPUs. A value of one
    /// selects the single-threaded encoder.
    pub fn encode_parallel_with_threads(
        self,
        input: &[u8],
        output: &mut [u8],
        threads: usize,
    ) -> Result<usize, Error> {
        let cap = threads.max(1);
        self.encode_parallel_impl(input, output, cap, cap, 1, llc_cache_limit())
    }

    /// Decode using multiple threads when the input is large enough.
    ///
    /// Whitespace-tolerant decoding currently uses the single-threaded path,
    /// because whitespace changes the character grid before chunks can be
    /// split at quartet boundaries.
    pub fn decode_parallel(self, input: &[u8], output: &mut [u8]) -> Result<usize, Error> {
        if input.len() < MIN_PARALLEL_DECODE {
            return self.decode(input, output);
        }
        self.decode_parallel_impl(
            input,
            output,
            MAX_CACHE_WORKERS,
            MAX_STREAM_WORKERS,
            MIN_PARALLEL_DECODE,
            llc_cache_limit(),
        )
    }

    fn decode_parallel_impl(
        self,
        input: &[u8],
        output: &mut [u8],
        max_cache_workers: usize,
        max_stream_workers: usize,
        min_len: usize,
        cache_limit: usize,
    ) -> Result<usize, Error> {
        if self.ignore_whitespace || (self.padding && !input.len().is_multiple_of(4)) {
            return self.decode(input, output);
        }
        let Ok(len) = self.allocation_len(input) else {
            return self.decode(input, output);
        };
        if output.len() < len {
            return Err(Error::OutputTooSmall);
        }

        // Keep the final partial/padded quartet out of the parallel region so
        // every worker gets whole quartets with no padding.
        let (bulk_len, tail_len) = if self.padding {
            if input.len() >= 2 && input[input.len() - 2..].contains(&b'=') {
                (input.len().saturating_sub(4), 4)
            } else {
                (input.len(), 0)
            }
        } else {
            let rem = input.len() % 4;
            if rem == 1 {
                return self.decode(input, output);
            }
            (input.len() - rem, rem)
        };

        let (workers, use_streaming) = self.parallel_plan_for(
            bulk_len,
            bulk_len / 4 * 3,
            min_len,
            max_cache_workers,
            max_stream_workers,
            cache_limit,
            available_parallelism(),
        );
        let quads = bulk_len / 4;
        let workers = workers.min(quads.max(1)).min(MAX_TOTAL_WORKERS);
        if workers <= 1 {
            return self.decode(input, output);
        }

        // Interior chunks must not accept `=` padding (only the final quartet,
        // already split into `tail_len`, may carry padding).
        let chunk_codec = Codec {
            padding: false,
            ..self
        };
        let kind = if use_streaming {
            JobKind::DecodeStreaming
        } else {
            JobKind::DecodeCached
        };

        // Align common chunks to 64 quartets (256 input -> 192 output bytes =
        // 3 cache lines) when large enough so every worker runs pure bulk SIMD
        // with zero false sharing at chunk boundaries.
        let per = quads / workers;
        let mut tasks = [TaskDescriptor::EMPTY; MAX_TOTAL_WORKERS];
        let mut in_starts = [0usize; MAX_TOTAL_WORKERS];
        let mut expected_lens = [0usize; MAX_TOTAL_WORKERS];
        let mut results = [Ok(0usize); MAX_TOTAL_WORKERS];
        let src_base = input.as_ptr();
        let dst_base = output.as_mut_ptr();
        let mut in_at = 0usize;
        let mut out_at = 0usize;
        if per >= 64 {
            let base = per & !63;
            for i in 0..workers {
                let chunk_quads = if i + 1 == workers {
                    quads - base * (workers - 1)
                } else {
                    base
                };
                let in_len = chunk_quads * 4;
                let out_len = chunk_quads * 3;
                in_starts[i] = in_at;
                expected_lens[i] = out_len;
                tasks[i] = TaskDescriptor {
                    src: unsafe { src_base.add(in_at) },
                    dst: unsafe { dst_base.add(out_at) },
                    in_len,
                    out_len,
                    codec: chunk_codec,
                    kind,
                };
                in_at += in_len;
                out_at += out_len;
            }
        } else {
            let extra = quads % workers;
            for i in 0..workers {
                let chunk_quads = per + usize::from(i < extra);
                let in_len = chunk_quads * 4;
                let out_len = chunk_quads * 3;
                in_starts[i] = in_at;
                expected_lens[i] = out_len;
                tasks[i] = TaskDescriptor {
                    src: unsafe { src_base.add(in_at) },
                    dst: unsafe { dst_base.add(out_at) },
                    in_len,
                    out_len,
                    codec: chunk_codec,
                    kind,
                };
                in_at += in_len;
                out_at += out_len;
            }
        }

        if dispatch_tasks(&tasks[..workers], &mut results[..workers]).is_none() {
            return self.decode(input, output);
        }

        for i in 0..workers {
            match results[i] {
                Ok(n) => {
                    debug_assert_eq!(n, expected_lens[i]);
                    if n != expected_lens[i] {
                        return Err(Error::InvalidPadding);
                    }
                }
                Err(Error::InvalidByte { byte, offset }) => {
                    return Err(Error::InvalidByte {
                        byte,
                        offset: in_starts[i] + offset,
                    });
                }
                Err(err) => return Err(err),
            }
        }

        if tail_len != 0 {
            let prefix = bulk_len / 4 * 3;
            self.decode(&input[bulk_len..], &mut output[prefix..len])
                .map_err(|err| match err {
                    Error::InvalidByte { byte, offset } => Error::InvalidByte {
                        byte,
                        offset: bulk_len + offset,
                    },
                    other => other,
                })?;
        }
        Ok(len)
    }

    /// Like [`Codec::decode_parallel`], but caps the worker count.
    ///
    /// `threads` is clamped to the number of available CPUs. A value of one
    /// selects the single-threaded decoder.
    pub fn decode_parallel_with_threads(
        self,
        input: &[u8],
        output: &mut [u8],
        threads: usize,
    ) -> Result<usize, Error> {
        let cap = threads.max(1);
        self.decode_parallel_impl(input, output, cap, cap, 1, llc_cache_limit())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_worker_policy_follows_the_cache_crossover() {
        let codec = crate::STANDARD;
        let llc = 16 * 1024 * 1024usize;
        let plan = |len: usize, available: usize| {
            codec.parallel_plan_for(
                len,
                codec.encoded_len(len).unwrap(),
                MIN_PARALLEL_ENCODE,
                MAX_CACHE_WORKERS,
                MAX_STREAM_WORKERS,
                llc,
                available,
            )
        };

        // Below 256 KiB: stays single-threaded.
        assert_eq!(plan(128 << 10, 8), (1, false));
        // 256 KiB: persistent pool engages 2 cached workers.
        assert_eq!(plan(256 << 10, 8), (2, false));
        // 1 MiB..6.5 MiB: cache-resident, scales up to 8 workers.
        assert_eq!(plan(1 << 20, 8), (8, false));
        assert_eq!(plan(4 << 20, 8), (8, false));
        assert_eq!(plan(6_815_744, 8), (8, false));
        // Above LLC: switches to multi-core non-temporal streaming workers.
        assert_eq!(plan(7 << 20, 8), (4, true));
        assert_eq!(plan(16 << 20, 8), (4, true));
        // A two-core machine gets at most 2 workers in both regimes.
        assert_eq!(plan(4 << 20, 2), (2, false));
        assert_eq!(plan(16 << 20, 2), (2, true));
    }

    #[test]
    fn decode_worker_policy_follows_the_cache_crossover() {
        let codec = crate::STANDARD;
        let llc = 16 * 1024 * 1024usize;
        let plan = |enc_len: usize, available: usize| {
            codec.parallel_plan_for(
                enc_len,
                enc_len / 4 * 3,
                MIN_PARALLEL_DECODE,
                MAX_CACHE_WORKERS,
                MAX_STREAM_WORKERS,
                llc,
                available,
            )
        };

        assert_eq!(plan(128 << 10, 8), (1, false));
        assert_eq!(plan(256 << 10, 8), (2, false));
        assert_eq!(plan(4 << 20, 8), (8, false));
        assert_eq!(plan(8 << 20, 8), (8, false));
        assert_eq!(plan(10 << 20, 8), (4, true));
    }
}
