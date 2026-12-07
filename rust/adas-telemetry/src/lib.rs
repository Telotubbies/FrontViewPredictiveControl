//! Lock-free bounded SPSC ring-buffer queue for off-loop ADAS telemetry.
//!
//! Designed for Phase 5 (`docs/design/CPP_RUST_MIGRATION.md` §5–§6): the 20 Hz real-time control
//! loop pushes fixed-size [`TelemetryRecord`] values into a pre-allocated ring buffer with **zero
//! heap allocation and zero mutex locks on the hot path**, while an off-loop telemetry thread
//! drains records for logging, metrics, or bridge publication.
//!
//! Synchronization:
//! - Single-producer / single-consumer (SPSC) wait-free ring buffer using `Acquire` / `Release`
//!   atomics over cache-line-aligned `head` and `tail` indices.
//! - [`Producer`] and [`Consumer`] are `Send` (when `T: Send`), `!Sync`, and `!Clone`, statically
//!   enforcing single-producer / single-consumer ownership.
//! - Backing storage is allocated once at construction (`capacity + 1` slots); neither
//!   [`Producer::try_push`] nor [`Consumer::try_pop`] ever allocates on the heap.

use std::cell::{Cell, UnsafeCell};
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

/// Fixed-size, `Copy` per-tick telemetry record (zero heap allocations).
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct TelemetryRecord {
    /// Monotonic control-loop tick counter.
    pub tick: u64,
    /// Simulation or monotonic wall-clock timestamp `[s]`.
    pub t_s: f64,
    /// Control-loop iteration wall time `[ms]`.
    pub loop_ms: f64,
    /// Supervisor state code (`0..=7`).
    pub state_code: u8,
    /// Ego longitudinal speed `[m/s]`.
    pub speed_mps: f64,
    /// Commanded road-wheel steering angle `[rad]`.
    pub delta_rad: f64,
    /// Commanded longitudinal acceleration `[m/s^2]`.
    pub accel_mps2: f64,
    /// Bitmask of active/latched monitor faults (`M1`..`M9`).
    pub health_flags: u32,
    /// Latched CAN-FD DTC bitmask.
    pub can_dtc_mask: u32,
}

#[repr(align(64))]
struct CacheAligned<T>(T);

struct RingInner<T> {
    buf: Box<[UnsafeCell<MaybeUninit<T>>]>,
    head: CacheAligned<AtomicUsize>,
    tail: CacheAligned<AtomicUsize>,
    pushed: AtomicU64,
    dropped: AtomicU64,
}

// SAFETY: `RingInner<T>` is accessed exclusively through a single `Producer<T>` (writing `head`
// and `buf[head]`) and a single `Consumer<T>` (reading `buf[tail]` and writing `tail`),
// synchronized with `Acquire` / `Release` orderings. Moving `T` across threads requires `T: Send`.
unsafe impl<T: Send> Send for RingInner<T> {}
unsafe impl<T: Send> Sync for RingInner<T> {}

impl<T> RingInner<T> {
    fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "ring buffer capacity must be > 0");
        let slots = capacity
            .checked_add(1)
            .expect("ring buffer capacity overflow");
        let buf: Box<[UnsafeCell<MaybeUninit<T>>]> = (0..slots)
            .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
            .collect();
        Self {
            buf,
            head: CacheAligned(AtomicUsize::new(0)),
            tail: CacheAligned(AtomicUsize::new(0)),
            pushed: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
        }
    }

    #[inline]
    fn next(&self, idx: usize) -> usize {
        let n = idx + 1;
        if n == self.buf.len() {
            0
        } else {
            n
        }
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.buf.len() - 1
    }

    #[inline]
    fn len(&self) -> usize {
        let head = self.head.0.load(Ordering::Acquire);
        let tail = self.tail.0.load(Ordering::Acquire);
        if head >= tail {
            head - tail
        } else {
            self.buf.len() - tail + head
        }
    }
}

impl<T> Drop for RingInner<T> {
    fn drop(&mut self) {
        let mut tail = *self.tail.0.get_mut();
        let head = *self.head.0.get_mut();
        while tail != head {
            // SAFETY: Every slot in the active ring range `[tail, head)` was initialized by the
            // producer and has not yet been popped by the consumer. Exclusive `&mut self`
            // guarantees no other thread holds a reference to `RingInner`.
            unsafe {
                (*self.buf[tail].get()).assume_init_drop();
            }
            tail = self.next(tail);
        }
    }
}

/// Write endpoint of a lock-free bounded SPSC telemetry ring buffer.
pub struct Producer<T> {
    inner: Arc<RingInner<T>>,
    _not_sync: PhantomData<Cell<()>>,
}

/// Read endpoint of a lock-free bounded SPSC telemetry ring buffer.
pub struct Consumer<T> {
    inner: Arc<RingInner<T>>,
    _not_sync: PhantomData<Cell<()>>,
}

/// Create a bounded, lock-free SPSC telemetry queue with the given `capacity`.
///
/// # Panics
///
/// Panics if `capacity == 0` or `capacity == usize::MAX`.
#[must_use]
pub fn spsc_channel<T>(capacity: usize) -> (Producer<T>, Consumer<T>) {
    let inner = Arc::new(RingInner::new(capacity));
    let producer = Producer {
        inner: Arc::clone(&inner),
        _not_sync: PhantomData,
    };
    let consumer = Consumer {
        inner,
        _not_sync: PhantomData,
    };
    (producer, consumer)
}

impl<T> Producer<T> {
    /// Attempt to push `value` into the ring buffer without blocking or allocating.
    ///
    /// Returns `Err(value)` and increments [`Self::dropped_count`] if the buffer is full.
    pub fn try_push(&mut self, value: T) -> Result<(), T> {
        let head = self.inner.head.0.load(Ordering::Relaxed);
        let next_head = self.inner.next(head);
        let tail = self.inner.tail.0.load(Ordering::Acquire);
        if next_head == tail {
            self.inner.dropped.fetch_add(1, Ordering::Relaxed);
            return Err(value);
        }
        // SAFETY: `head` is exclusively owned by this `Producer` until `head` is published via the
        // `Release` store below, and `next_head != tail` guarantees `head` does not collide with
        // any unread slot owned by the `Consumer`.
        unsafe {
            (*self.inner.buf[head].get()).write(value);
        }
        self.inner.head.0.store(next_head, Ordering::Release);
        self.inner.pushed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Maximum number of records the ring buffer can hold concurrently.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    /// Approximate number of unread records currently buffered.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Return `true` if no unread records are currently buffered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return `true` if the ring buffer is currently at capacity.
    #[must_use]
    pub fn is_full(&self) -> bool {
        let head = self.inner.head.0.load(Ordering::Relaxed);
        let tail = self.inner.tail.0.load(Ordering::Acquire);
        self.inner.next(head) == tail
    }

    /// Total number of records successfully pushed.
    #[must_use]
    pub fn pushed_count(&self) -> u64 {
        self.inner.pushed.load(Ordering::Relaxed)
    }

    /// Total number of records dropped due to full buffer or overwrite.
    #[must_use]
    pub fn dropped_count(&self) -> u64 {
        self.inner.dropped.load(Ordering::Relaxed)
    }
}

impl<T> Consumer<T> {
    /// Attempt to pop the oldest buffered record without blocking or allocating.
    #[must_use]
    pub fn try_pop(&mut self) -> Option<T> {
        let tail = self.inner.tail.0.load(Ordering::Relaxed);
        let head = self.inner.head.0.load(Ordering::Acquire);
        if tail == head {
            return None;
        }
        // SAFETY: The `Acquire` load of `head` synchronizes with the producer's `Release` store,
        // guaranteeing `buf[tail]` is initialized and will not be touched by the producer until
        // `tail` is advanced below.
        let value = unsafe { (*self.inner.buf[tail].get()).assume_init_read() };
        let next_tail = self.inner.next(tail);
        self.inner.tail.0.store(next_tail, Ordering::Release);
        Some(value)
    }

    /// Drain up to `max_items` records into `out`, returning the number popped.
    pub fn drain_into(&mut self, out: &mut Vec<T>, max_items: usize) -> usize {
        let mut drained = 0;
        while drained < max_items {
            match self.try_pop() {
                Some(item) => {
                    out.push(item);
                    drained += 1;
                }
                None => break,
            }
        }
        drained
    }

    /// Maximum number of records the ring buffer can hold concurrently.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    /// Approximate number of unread records currently buffered.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Return `true` if no unread records are currently buffered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Total number of records successfully pushed.
    #[must_use]
    pub fn pushed_count(&self) -> u64 {
        self.inner.pushed.load(Ordering::Relaxed)
    }

    /// Total number of records dropped due to full buffer or overwrite.
    #[must_use]
    pub fn dropped_count(&self) -> u64 {
        self.inner.dropped.load(Ordering::Relaxed)
    }
}

/// Owned bounded ring buffer convenience wrapper that can also be [`Self::split`] for SPSC threads.
pub struct TelemetryRing<T> {
    producer: Producer<T>,
    consumer: Consumer<T>,
}

impl<T> TelemetryRing<T> {
    /// Allocate a new bounded ring buffer with capacity `capacity`.
    ///
    /// # Panics
    ///
    /// Panics if `capacity == 0` or `capacity == usize::MAX`.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let (producer, consumer) = spsc_channel(capacity);
        Self { producer, consumer }
    }

    /// Split into independent lock-free `(Producer<T>, Consumer<T>)` endpoints for SPSC threads.
    #[must_use]
    pub fn split(self) -> (Producer<T>, Consumer<T>) {
        (self.producer, self.consumer)
    }

    /// Push `value` without allocating; returns `Err(value)` if full.
    pub fn try_push(&mut self, value: T) -> Result<(), T> {
        self.producer.try_push(value)
    }

    /// Push `value`, evicting and returning the oldest entry if the buffer is full.
    pub fn push_overwrite(&mut self, value: T) -> Option<T> {
        let evicted = if self.producer.is_full() {
            let old = self.consumer.try_pop();
            if old.is_some() {
                self.producer.inner.dropped.fetch_add(1, Ordering::Relaxed);
            }
            old
        } else {
            None
        };
        let pushed = self.producer.try_push(value);
        debug_assert!(pushed.is_ok());
        evicted
    }

    /// Pop the oldest buffered record, if any.
    #[must_use]
    pub fn try_pop(&mut self) -> Option<T> {
        self.consumer.try_pop()
    }

    /// Maximum number of records the buffer can hold.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.producer.capacity()
    }

    /// Current number of buffered records.
    #[must_use]
    pub fn len(&self) -> usize {
        self.producer.len()
    }

    /// Return `true` if the buffer contains no records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.producer.is_empty()
    }

    /// Return `true` if the buffer is at full capacity.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.producer.is_full()
    }

    /// Total number of records pushed.
    #[must_use]
    pub fn pushed_count(&self) -> u64 {
        self.producer.pushed_count()
    }

    /// Total number of records dropped due to full buffer or overwrite.
    #[must_use]
    pub fn dropped_count(&self) -> u64 {
        self.producer.dropped_count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn assert_send<T: Send>() {}

    #[test]
    fn endpoints_are_send() {
        assert_send::<Producer<TelemetryRecord>>();
        assert_send::<Consumer<TelemetryRecord>>();
        assert_send::<TelemetryRing<TelemetryRecord>>();
    }

    #[test]
    #[should_panic(expected = "ring buffer capacity must be > 0")]
    fn zero_capacity_panics() {
        let _ = spsc_channel::<TelemetryRecord>(0);
    }

    #[test]
    fn fifo_wrap_around_and_drop_counting() {
        let mut ring = TelemetryRing::new(4);
        assert_eq!(ring.capacity(), 4);
        assert!(ring.is_empty());
        assert!(!ring.is_full());

        for tick in 0..4u64 {
            let rec = TelemetryRecord {
                tick,
                t_s: tick as f64 * 0.05,
                ..TelemetryRecord::default()
            };
            assert!(ring.try_push(rec).is_ok());
        }
        assert!(ring.is_full());
        assert_eq!(ring.len(), 4);

        // 5th push fails without allocating and increments dropped_count
        let overflow = TelemetryRecord {
            tick: 99,
            ..TelemetryRecord::default()
        };
        assert_eq!(ring.try_push(overflow), Err(overflow));
        assert_eq!(ring.dropped_count(), 1);
        assert_eq!(ring.pushed_count(), 4);

        // Pop two and push two more to exercise wrap-around
        assert_eq!(ring.try_pop().map(|r| r.tick), Some(0));
        assert_eq!(ring.try_pop().map(|r| r.tick), Some(1));
        assert_eq!(ring.len(), 2);

        for tick in 4..6u64 {
            assert!(ring
                .try_push(TelemetryRecord {
                    tick,
                    ..TelemetryRecord::default()
                })
                .is_ok());
        }
        assert!(ring.is_full());

        let mut popped = Vec::new();
        while let Some(r) = ring.try_pop() {
            popped.push(r.tick);
        }
        assert_eq!(popped, [2, 3, 4, 5]);
        assert!(ring.is_empty());
        assert_eq!(ring.try_pop(), None);
    }

    #[test]
    fn push_overwrite_evicts_oldest() {
        let mut ring = TelemetryRing::new(3);
        for v in 1..=5u64 {
            let evicted = ring.push_overwrite(v);
            if v <= 3 {
                assert_eq!(evicted, None);
            } else {
                assert_eq!(evicted, Some(v - 3));
            }
        }
        assert_eq!(ring.dropped_count(), 2);
        assert_eq!(ring.try_pop(), Some(3));
        assert_eq!(ring.try_pop(), Some(4));
        assert_eq!(ring.try_pop(), Some(5));
        assert_eq!(ring.try_pop(), None);
    }

    #[test]
    fn drop_cleans_up_remaining_non_copy_elements() {
        struct DropTracker(Arc<AtomicUsize>);
        impl Drop for DropTracker {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        {
            let mut ring = TelemetryRing::new(4);
            for _ in 0..4 {
                assert!(ring.try_push(DropTracker(Arc::clone(&drops))).is_ok());
            }
            // Pop 1 (dropped immediately), leave 3 inside ring across wrap boundary
            let _ = ring.try_pop();
            assert_eq!(drops.load(Ordering::SeqCst), 1);
            assert!(ring.try_push(DropTracker(Arc::clone(&drops))).is_ok());
            assert_eq!(ring.len(), 4);
        }
        assert_eq!(drops.load(Ordering::SeqCst), 5);
    }

    #[test]
    fn cross_thread_spsc_preserves_order_without_loss() {
        const TOTAL: u64 = 10_000;
        let (mut tx, mut rx) = spsc_channel::<TelemetryRecord>(64);

        let producer_handle = thread::spawn(move || {
            for tick in 0..TOTAL {
                let mut rec = TelemetryRecord {
                    tick,
                    t_s: tick as f64 * 0.05,
                    loop_ms: 12.5,
                    state_code: (tick % 8) as u8,
                    ..TelemetryRecord::default()
                };
                loop {
                    match tx.try_push(rec) {
                        Ok(()) => break,
                        Err(returned) => {
                            rec = returned;
                            thread::yield_now();
                        }
                    }
                }
            }
            tx.pushed_count()
        });

        let mut received = 0u64;
        let mut batch = Vec::with_capacity(32);
        while received < TOTAL {
            batch.clear();
            let n = rx.drain_into(&mut batch, 32);
            if n == 0 {
                thread::yield_now();
                continue;
            }
            for rec in &batch {
                assert_eq!(rec.tick, received);
                assert_eq!(rec.state_code, (received % 8) as u8);
                received += 1;
            }
        }

        let pushed = producer_handle.join().expect("producer thread panicked");
        assert_eq!(pushed, TOTAL);
        assert!(rx.is_empty());
    }
}
