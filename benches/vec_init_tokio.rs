use criterion::{criterion_group, criterion_main, Criterion};
use num_cpus;
use tokio::runtime::Runtime;
use once_cell::sync::Lazy;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::{
  collections::HashMap,
  cell::RefCell,
  hint::black_box,
  sync::atomic::{AtomicU64, Ordering}
};

// Number of elements to fill in each iteration.
const N: usize = 100_000;

// ─────────────────────────────────────────────────────────────────────────────
// Static read-only HashMap used by all threads.
// ─────────────────────────────────────────────────────────────────────────────

static STATIC_MAP: Lazy<HashMap<u64, u64>> = Lazy::new(|| {
  let mut map = HashMap::with_capacity(1000);
  for i in 0..1000u64 {
    // Simple deterministic data: f(i) = i * 17 + 5
    map.insert(i, i.wrapping_mul(17).wrapping_add(5));
  }
  map
});

// ─────────────────────────────────────────────────────────────────────────────
// Thread-local deterministic RNG for reproducibility across parallel threads.
//
// Each thread gets its own ChaCha8Rng seeded from a global constant seed.
// The thread ID and an atomic counter are combined to ensure unique but
// deterministic per-thread sequences.
// ─────────────────────────────────────────────────────────────────────────────


static RNG_SEED_COUNTER: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static THREAD_RNG: RefCell<ChaCha8Rng> = {
        // Get a unique counter per thread
        let seed_base = RNG_SEED_COUNTER.fetch_add(1, Ordering::Relaxed).to_le_bytes();

        // ChaCha8Rng::from_seed() expects a 32-byte seed, so expand deterministically.
        // We just repeat the 8-byte counter value four times.
        let mut full_seed = [0u8; 32];
        for (_i, chunk) in full_seed.chunks_mut(8).enumerate() {
            chunk.copy_from_slice(&seed_base);
        }

        RefCell::new(ChaCha8Rng::from_seed(full_seed))
    };
}

// ─────────────────────────────────────────────────────────────────────────────
// Synthetic computation function
// ─────────────────────────────────────────────────────────────────────────────

/// The "complex" value computation function
#[inline(always)]
fn compute_value(index: usize) -> u64 {
  // Lookup key modulo 1000 for bounded access
  let key = (index as u64) % 1000;
  let base = *STATIC_MAP.get(&key).unwrap_or(&0);

  // Generate deterministic per-thread random value
  let random_value = THREAD_RNG.with(|rng| rng.borrow_mut().random_range(0..1000u64));

  // Combine values in a simple arithmetic expression
  base.wrapping_mul(37)
      .wrapping_add(random_value)
      .wrapping_add(index as u64)
}

/// The "simple" value computation function
#[inline(always)]
fn compute_value2(index: usize) -> u64 {
  // Combine values in a simple arithmetic expression
  (index as u64).wrapping_mul(37)
      .wrapping_add(11)
}


// ─────────────────────────────────────────────────────────────────────────────
// 1. Serial Baseline (Single-threaded reference)
//
// This benchmark initializes a preallocated vector of N elements on a single
// thread. Each element is filled by applying `compute_value(index)` in order.
//
// ─────────────────────────────────────────────────────────────────────────────
//
// • **Chunking strategy:** None. The entire vector is processed sequentially.
//
// • **Parallelism model:** None. Runs on a single thread.
//
// • **Work distribution:** Fixed, single-worker, deterministic iteration.
//
// • **Work stealing:** None.
//
// • **Memory locality:** Perfect. Each write occurs to contiguous memory with
//   linear access patterns — ideal for CPU cache utilization.
//
// • **Synchronization overhead:** None.
//
// • **API characteristics:** Uses only `Vec::iter_mut()` with a standard
//   `for` loop and `.enumerate()`. No external crates or thread pools.
//
// • **Expected performance characteristics:**
//     - Serves as the lower bound / reference throughput.
//     - Provides best possible cache locality but no parallelism.
//     - CPU-bound on a single core; wall-clock time scales linearly with `N`.
//     - Used to compare speedups from parallel strategies.
//
// ─────────────────────────────────────────────────────────────────────────────
fn bench_serial(criterion: &mut Criterion) {
  criterion.bench_function("serial_baseline", |bencher| {
    bencher.iter(|| {
      // Allocate a fresh vector inside each iteration to ensure
      // apples-to-apples comparison with Tokio benchmarks.
      let mut vector = vec![0u64; N];

      // Sequentially compute each value.
      for (index, slot) in vector.iter_mut().enumerate() {
        *slot = compute_value(index);
      }

      // Prevent compiler optimizations from eliding computation.
      black_box(&vector);
    })
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. Tokio Static Chunking
//
// This benchmark divides the vector into a fixed number of equally sized,
// contiguous chunks—one per logical CPU core. Each chunk is processed
// concurrently by a blocking task running on Tokio’s blocking thread pool.
//
// ─────────────────────────────────────────────────────────────────────────────
//
// • **Chunking strategy:** Static partitioning into equal-sized contiguous
//   chunks, one per logical CPU.
//
// • **Parallelism model:** Multi-threaded, using `tokio::task::spawn_blocking`
//   to execute CPU-bound work safely on the blocking pool.
//
// • **Work distribution:** Deterministic; each thread is responsible for a
//   single chunk. No redistribution after work starts.
//
// • **Work stealing:** None. The partition is fixed.
//
// • **Memory locality:** Excellent. Each thread writes to a contiguous,
//   non-overlapping region of memory. Cache behavior is optimal, and false
//   sharing is minimal.
//
// • **Synchronization overhead:** Very low. Threads run independently and
//   synchronize only at the end when joining.
//
// • **API characteristics:** Uses a precomputed `chunk_size` and manually
//   splits work; employs `spawn_blocking` for safe CPU-bound concurrency.
//
// • **Expected performance characteristics:**
//     - Excellent for uniform workloads.
//     - Predictable, low variance between runs.
//     - May underutilize CPUs for uneven workloads (no load balancing).
//
// ─────────────────────────────────────────────────────────────────────────────
fn bench_tokio_static_chunks(criterion: &mut Criterion) {
  let tokio_runtime = Runtime::new().unwrap();
  let num_threads = num_cpus::get();
  let chunk_size = (N + num_threads - 1) / num_threads;

  criterion.bench_function("tokio_static_chunks", |bencher| {
    bencher.to_async(&tokio_runtime).iter(|| async move {
      // Allocate a fresh vector inside the async task scope so that
      // the data can safely be moved into 'static tasks. This is a
      // fundamental limitation of `tokio`.
      let mut vector = vec![0u64; N];

      // Use raw pointer math to create non-overlapping ranges safely.
      // SAFETY: Each (start, end) pair is disjoint and confined to vector.
      let ptr = vector.as_mut_ptr();
      let mut blocking_tasks = Vec::with_capacity(num_threads);

      for thread_index in 0..num_threads {
        let start_index = thread_index * chunk_size;
        if start_index >= N {
          break;
        }
        let end_index = ((thread_index + 1) * chunk_size).min(N);
        let len = end_index - start_index;

        unsafe {
          let chunk_ptr = ptr.add(start_index);
          let chunk_slice = std::slice::from_raw_parts_mut(chunk_ptr, len);

          // Move ownership of each disjoint chunk into the blocking task.
          blocking_tasks.push(tokio::task::spawn_blocking(move || {
            for (offset, slot) in chunk_slice.iter_mut().enumerate() {
              *slot = compute_value(start_index + offset);
            }
          }));
        }
      }

      // Await all tasks to ensure full completion.
      for blocking_task in blocking_tasks {
        blocking_task.await.unwrap();
      }

      // Prevent compiler from optimizing away computation.
      black_box(&vector);
    });
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. Tokio Dynamic Chunking
//
// This benchmark divides the vector into a larger number of smaller chunks,
// typically several times the number of available CPU cores (e.g., 8×). Each
// chunk is processed by a separate blocking task running on Tokio’s blocking
// thread pool.
//
// The purpose of this benchmark is to test the effect of *finer-grained work
// distribution* on performance and load balancing. By creating more chunks
// than threads, the runtime can dynamically schedule and balance the workload
// across the thread pool.
//
// ─────────────────────────────────────────────────────────────────────────────
//
// • **Chunking strategy:** Dynamic partitioning into many small contiguous
//   chunks, typically several times the number of logical CPU threads.
//
// • **Parallelism model:** Multi-threaded, using Tokio’s `spawn_blocking` to
//   execute CPU-bound work on a dedicated blocking thread pool.
//
// • **Work distribution:** Moderately dynamic. Tasks are created for all
//   chunks, and Tokio’s scheduler assigns them to worker threads as they
//   become available. Faster threads can pick up additional chunks once they
//   finish their current task.
//
// • **Work stealing:** Limited. Tokio’s blocking thread pool doesn’t perform
//   true work stealing like Rayon, but its task queue naturally balances load
//   across threads when many tasks are available.
//
// • **Memory locality:** Excellent within each chunk (contiguous memory).
//   Slightly reduced overall due to more frequent task switching and smaller
//   per-thread working sets.
//
// • **Synchronization overhead:** Higher than static chunking due to more
//   tasks and scheduling overhead, but still low compared to per-element
//   spawning.
//
// • **API characteristics:** Uses `Vec::chunks_mut()` to create disjoint slices
//   and spawns one blocking task per chunk. The number of chunks is proportional
//   to CPU count times a tuning multiplier (8× here).
//
// • **Expected performance characteristics:**
//     - Provides better load balancing than static chunking if per-element
//       compute time varies.
//     - Slightly higher overhead for uniform workloads due to the greater
//       number of tasks.
//     - Excellent scalability for moderate imbalance without resorting to
//       per-element granularity.
//
// ─────────────────────────────────────────────────────────────────────────────
fn bench_tokio_dynamic_chunks(criterion: &mut Criterion) {
  let tokio_runtime = Runtime::new().unwrap();

  criterion.bench_function("tokio_dynamic_chunks", |bencher| {
    bencher.to_async(&tokio_runtime).iter(|| async move {
      let num_threads = num_cpus::get();
      // Create approximately 8× more chunks than threads for finer-grained balancing.
      let chunk_size = (N + num_threads * 8 - 1) / (num_threads * 8);

      // Allocate a fresh vector within the iteration to ensure each run owns its data.
      let mut vector = vec![0u64; N];
      let ptr = vector.as_mut_ptr();
      let mut blocking_tasks = Vec::new();

      for chunk_index in 0.. {
        let start_index = chunk_index * chunk_size;
        if start_index >= N {
          break;
        }
        let end_index = ((chunk_index + 1) * chunk_size).min(N);
        let len = end_index - start_index;

        unsafe {
          let chunk_ptr = ptr.add(start_index);
          let chunk_slice = std::slice::from_raw_parts_mut(chunk_ptr, len);

          // Spawn a blocking task for this chunk.
          blocking_tasks.push(tokio::task::spawn_blocking(move || {
            for (offset, slot) in chunk_slice.iter_mut().enumerate() {
              *slot = compute_value(start_index + offset);
            }
          }));
        }
      }

      // Await completion of all spawned tasks.
      for blocking_task in blocking_tasks {
        blocking_task.await.unwrap();
      }

      // Prevent compiler optimizations from eliminating computation.
      black_box(&vector);
    });
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// 4. Tokio Fine-Grained Dynamic Tasks (Per-Element Parallelism)
//
// This benchmark represents the most extreme form of dynamic parallelism in
// Tokio: **spawning one blocking task per element** in the vector. Each element
// is independently processed by a separate task executing on Tokio’s blocking
// thread pool.
//
// This benchmark serves primarily as a *stress test* for task scheduling and
// task-creation overhead. While it demonstrates perfect load balancing in
// theory, in practice it incurs massive overhead due to the enormous number of
// task spawns and context switches.
//
// ─────────────────────────────────────────────────────────────────────────────
//
// • **Chunking strategy:** None — each vector element is handled by its own
//   blocking task.
//
// • **Parallelism model:** Maximum granularity parallelism using Tokio’s
//   `spawn_blocking`. The Tokio runtime schedules each element’s task
//   independently across its worker threads.
//
// • **Work distribution:** Fully dynamic. Each element’s computation is
//   scheduled independently, and tasks are dispatched based on thread
//   availability in the blocking pool.
//
// • **Work stealing:** No explicit work stealing, but natural load balancing
//   arises from the large number of fine-grained tasks.
//
// • **Memory locality:** Very poor. Each task writes to one distinct element of
//   the vector and may run on any worker thread, causing scattered memory
//   writes and cache inefficiency.
//
// • **Synchronization overhead:** Minimal in this implementation (no locks or
//   atomics). Instead, the benchmark uses an unsafe `SendPtr` wrapper to share
//   a raw pointer between tasks. This eliminates synchronization cost but
//   shifts correctness to programmer guarantees (unique indices, fixed vector
//   lifetime).
//
// • **Safety model:** `unsafe` is used to bypass Rust’s aliasing rules. This is
//   sound under the controlled benchmark assumptions that:
//       - Each task writes to a unique index (no aliasing),
//       - The vector’s memory is never reallocated during the benchmark, and
//       - The vector is not dropped until all tasks complete.
//
// • **API characteristics:** Simple conceptually, but extremely expensive to
//   schedule and execute due to per-element task creation.
//
// • **Expected performance characteristics:**
//     - Perfect theoretical load balance across threads.
//     - Catastrophic practical overhead for uniform workloads (e.g., filling a
//       vector).
//     - Useful as an upper bound on task-scheduling and dispatch overhead in
//       Tokio’s blocking thread pool.
//
// ─────────────────────────────────────────────────────────────────────────────
/// A wrapper that marks a raw pointer as `Send`.
/// This is safe *only* if each task accesses disjoint indices and the vector
/// outlives all spawned tasks.
#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
impl<T> SendPtr<T> {
  #[inline]
  fn as_mut_ptr(self) -> *mut T { self.0 }
}

fn bench_tokio_per_element(criterion: &mut Criterion) {
  let tokio_runtime = Runtime::new().unwrap();

  criterion.bench_function("tokio_per_element", |bencher| {
    bencher.to_async(&tokio_runtime).iter(|| async move {
      // Fresh allocation per iteration; tasks won’t outlive this scope.
      let mut vector = vec![0u64; N];
      let send_ptr = SendPtr(vector.as_mut_ptr());

      // One blocking task per element (intentionally extreme).
      let blocking_tasks: Vec<_> = (0..N)
          .map(|index| {
            let send_ptr_captured = send_ptr; // capture the Send wrapper (not the raw ptr)
            tokio::task::spawn_blocking(move || unsafe {
              let base_ptr = send_ptr_captured.as_mut_ptr();
              *base_ptr.add(index) = compute_value(index);
            })
          })
          .collect();

      for task in blocking_tasks {
        task.await.unwrap();
      }

      black_box(&vector);
    });
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// 5. Tokio Auto-Chunking Heuristic (~10 000 Items per Task)
//
// This benchmark uses a simple heuristic to determine the number of elements
// per parallel task. Each `spawn_blocking` task is responsible for roughly
// 10 000 vector elements. This balances granularity (enough tasks to saturate
// all cores) with memory locality and task-scheduling overhead.
//
// It sits conceptually between the coarse-grained static-chunk benchmark and
// the fine-grained dynamic-chunk benchmark: tasks are large enough to amortize
// spawn overhead but small enough to distribute work evenly across cores.
//
// ─────────────────────────────────────────────────────────────────────────────
//
// • **Chunking strategy:** Fixed-size chunks of about 10 000 elements per task.
//
// • **Parallelism model:** Tokio’s `spawn_blocking` API for blocking tasks
//   executed on a dedicated worker thread pool.
//
// • **Work distribution:** Deterministic but size-driven. The vector is divided
//   into contiguous slices, each assigned to one blocking task.
//
// • **Work stealing:** Not explicit; scheduling fairness is provided naturally
//   by Tokio’s blocking pool.
//
// • **Memory locality:** Good. Each task operates on a contiguous region of
//   memory, ensuring good cache utilization.
//
// • **Synchronization overhead:** None. Tasks operate on disjoint slices of the
//   vector with no shared mutable state or contention.
//
// • **Safety model:** `unsafe` is used through the `SendPtr` wrapper to share
//   the base pointer across threads. This is sound under the benchmark’s
//   assumptions that slices are disjoint and the vector is not reallocated or
//   dropped until all tasks complete.
//
// • **Expected performance characteristics:**
//     - Better scalability than purely serial execution.
//     - Lower overhead than fine-grained dynamic chunking.
//     - Typically near-optimal for large workloads where computation per
//       element is nontrivial.
//
// ─────────────────────────────────────────────────────────────────────────────
fn bench_tokio_auto_chunks(criterion: &mut Criterion) {
  let tokio_runtime = Runtime::new().unwrap();

  criterion.bench_function("tokio_auto_chunks", |bencher| {
    bencher.to_async(&tokio_runtime).iter(|| async {
      // Each task processes roughly 10 000 elements
      let chunk_size = (N / 10_000).max(1);

      // Allocate vector once per iteration
      let mut vector = vec![0u64; N];
      let send_ptr = SendPtr(vector.as_mut_ptr());

      // Compute how many chunks we need
      let num_chunks = (N + chunk_size - 1) / chunk_size;

      // Spawn a blocking task for each contiguous chunk
      let blocking_tasks: Vec<_> = (0..num_chunks)
          .map(|chunk_index| {
            let send_ptr_captured = send_ptr;
            tokio::task::spawn_blocking(move || unsafe {
              let base_ptr = send_ptr_captured.as_mut_ptr();
              let start_index = chunk_index * chunk_size;
              let end_index = (start_index + chunk_size).min(N);

              for index in start_index..end_index {
                *base_ptr.add(index) = compute_value(index);
              }
            })
          })
          .collect();

      // Await all tasks to complete before proceeding
      for blocking_task in blocking_tasks {
        blocking_task.await.unwrap();
      }

      black_box(&vector);
    });
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// 6. Rayon Parallel Range (No Preallocation, Automatic Work Stealing)
//
// This benchmark uses Rayon’s `into_par_iter()` on a range of indices to
// compute all vector elements in parallel. Unlike the Tokio-based benchmarks,
// this one does not preallocate a vector or explicitly divide work into chunks.
//
// Instead, Rayon automatically partitions the range `(0..N)` into subranges
// and distributes them across its thread pool. Each thread computes a subset
// of indices and the results are collected into a new vector.
//
// Rayon’s scheduler employs *work stealing*, where idle threads dynamically
// steal tasks from busier ones to maintain high CPU utilization and minimize
// imbalance. The work-splitting strategy is adaptive and recursively divides
// tasks to achieve optimal granularity.
//
// ─────────────────────────────────────────────────────────────────────────────
//
// • **Chunking strategy:** Implicit and adaptive. Rayon automatically subdivides
//   the range based on workload size and thread availability.
//
// • **Parallelism model:** Data-parallel work stealing using Rayon’s thread pool.
//
// • **Work distribution:** Dynamic; ranges are recursively split and distributed
//   across threads. Idle threads steal remaining work from others.
//
// • **Work stealing:** Yes — this is the key advantage of Rayon. It allows near
//   perfect load balancing with minimal overhead.
//
// • **Memory locality:** Good, but not perfect — Rayon’s task-splitting may
//   assign adjacent ranges to different threads. However, per-thread chunk
//   contiguity remains high.
//
// • **Synchronization overhead:** Low. Rayon uses efficient lock-free queues
//   for task scheduling.
//
// • **API characteristics:** Extremely concise and ergonomic. No manual task or
//   slice management required.
//
// • **Expected performance characteristics:**
//     - Excellent scalability for CPU-bound workloads.
//     - Low scheduling overhead due to efficient work stealing.
//     - Slightly more memory churn than preallocated approaches (since Rayon
//       allocates the vector during `collect()`).
//     - Ideal for embarrassingly parallel computations.
//
// ─────────────────────────────────────────────────────────────────────────────
fn bench_rayon_par_range(criterion: &mut Criterion) {
  use rayon::prelude::*;

  criterion.bench_function("rayon_par_range", |bencher| {
    bencher.iter(|| {
      // Each iteration constructs the vector from a parallel iterator.
      // Rayon handles parallel chunking and collection automatically.
      let vector: Vec<u64> = (0..N)
          .into_par_iter()
          .map(|index| compute_value(index))
          .collect();

      // Prevent compiler from optimizing away computation.
      black_box(vector);
    })
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// 7. Rayon Parallel Fill (Preallocated Vector)
//
// This benchmark measures parallel initialization of a *preallocated* vector
// using Rayon’s `par_iter_mut()` API. Unlike `rayon_par_range`, which builds
// a new vector from a parallel iterator, this version initializes an existing
// allocation in place.
//
// Each thread receives a disjoint mutable slice of the vector. Rayon guarantees
// that `par_iter_mut()` partitions the data into non-overlapping sub-slices, so
// no synchronization is required between threads.
//
// This pattern minimizes memory allocation overhead, maintains good cache
// locality, and provides excellent scalability for CPU-bound computations.
//
// ─────────────────────────────────────────────────────────────────────────────
//
// • **Chunking strategy:** Automatically derived from Rayon’s adaptive data
//   parallel scheduler; the vector is partitioned into sub-slices of suitable
//   granularity for each thread.
//
// • **Parallelism model:** Data-parallel work stealing across non-overlapping
//   slices via `par_iter_mut()`.
//
// • **Work distribution:** Dynamic and adaptive. Rayon splits slices recursively
//   and balances work among threads using its global thread pool.
//
// • **Work stealing:** Yes. Idle threads can steal sub-slices of remaining work,
//   yielding near-perfect load balance.
//
// • **Memory locality:** Excellent. Each thread operates on a contiguous
//   sub-slice of the vector, ensuring strong cache performance.
//
// • **Synchronization overhead:** Negligible. Each thread has exclusive access
//   to its sub-slice; Rayon’s internal scheduler uses lightweight synchronization
//   for task dispatch.
//
// • **API characteristics:** Very simple and expressive; avoids unsafe code or
//   manual pointer management.
//
// • **Expected performance characteristics:**
//     - Among the fastest and most memory-efficient methods for large vector
//       initialization.
//     - Minimal overhead from allocation and synchronization.
//     - Scales nearly linearly with available CPU cores.
//
// ─────────────────────────────────────────────────────────────────────────────
fn bench_rayon_par_iter_mut(criterion: &mut Criterion) {
  use rayon::prelude::*;

  criterion.bench_function("rayon_par_iter_mut", |bencher| {
    bencher.iter(|| {
      // Allocate the vector once per iteration.
      let mut vector = vec![0u64; N];

      // Parallel initialization across disjoint mutable slices.
      vector
          .par_iter_mut()
          .enumerate()
          .for_each(|(index, slot)| {
            *slot = compute_value(index);
          });

      // Prevent compiler optimizations from removing computation.
      black_box(vector);
    })
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// 8. Rayon Chunked Fill (Manual Control of Chunk Size)
//
// This benchmark explicitly controls the chunk size used for parallel vector
// initialization. The vector is preallocated, and `par_chunks_mut()` is used
// to split it into contiguous, non-overlapping sub-slices of equal size.
//
// Each chunk is processed by one Rayon worker thread at a time. Manual control
// of the chunk size allows the developer to balance task overhead against
// granularity — for example, matching the number of chunks to the number of
// logical CPU cores.
//
// This provides a good comparison point against Rayon’s fully automatic
// scheduler (`par_iter_mut()`), allowing us to study the tradeoffs between
// manual and adaptive partitioning.
//
// ─────────────────────────────────────────────────────────────────────────────
//
// • **Chunking strategy:** Fixed-size contiguous slices of length
//   `(N + num_threads - 1) / num_threads`, ensuring approximately one chunk per
//   CPU core.
//
// • **Parallelism model:** Data-parallel task execution over disjoint slices
//   using Rayon’s global thread pool.
//
// • **Work distribution:** Deterministic; each thread processes one chunk of
//   roughly equal size. No dynamic work splitting once chunks are assigned.
//
// • **Work stealing:** Still possible via Rayon’s runtime, but far less dynamic
//   than `par_iter_mut()` since chunking is explicit.
//
// • **Memory locality:** Excellent. Each thread operates on a contiguous region
//   of memory, giving high cache efficiency.
//
// • **Synchronization overhead:** Negligible. Threads write disjoint memory
//   regions, and Rayon handles scheduling with minimal locking.
//
// • **API characteristics:** Offers more manual control while remaining fully
//   safe and ergonomic. Enables tuning for specific workloads.
//
// • **Expected performance characteristics:**
//     - Slightly higher setup overhead than `par_iter_mut()` due to manual
//       chunk computation.
//     - May outperform adaptive scheduling on predictable, uniform workloads.
//     - Excellent cache locality and low contention.
//
// ─────────────────────────────────────────────────────────────────────────────
fn bench_rayon_par_chunks(criterion: &mut Criterion) {
  use rayon::prelude::*;

  criterion.bench_function("rayon_par_chunks", |bencher| {
    bencher.iter(|| {
      // Allocate the vector once per iteration.
      let mut vector = vec![0u64; N];

      // Determine an explicit chunk size so each thread processes one slice.
      let num_threads = num_cpus::get();
      let chunk_size = (N + num_threads - 1) / num_threads;

      // Parallel fill of fixed-size chunks.
      vector
          .par_chunks_mut(chunk_size)
          .enumerate()
          .for_each(|(chunk_index, chunk_slice)| {
            let start_index = chunk_index * chunk_size;
            for (offset, slot) in chunk_slice.iter_mut().enumerate() {
              *slot = compute_value(start_index + offset);
            }
          });

      // Prevent compiler optimizations from discarding the computation.
      black_box(vector);
    })
  });
}

criterion_group!(
    benches,
    bench_serial,
    bench_tokio_static_chunks,
    bench_tokio_dynamic_chunks,
    // bench_tokio_per_element, // Too slow to run every time.
    bench_tokio_auto_chunks,
    bench_rayon_par_range,
    bench_rayon_par_iter_mut,
    bench_rayon_par_chunks
);
criterion_main!(benches);
