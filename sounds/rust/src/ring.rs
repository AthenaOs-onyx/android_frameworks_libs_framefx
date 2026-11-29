//! The game's sound calls as fixed records in shared memory named "framefx-sounds", for whoever maps it:
//! Hentak, or root from outside through /proc/<pid>/mem.
//!
//! Header (4096 bytes):
//!   0 u32 magic "FXSN"  4 u32 version  8 u32 capacity (records, a power of two)  12 u32 record size
//!   64 u64 head: records claimed so far; record i lives in slot i % capacity
//! Record (128 bytes), slot by slot from 4096:
//!   0 u64 seq: i + 1 once record i is whole, 0 while a writer is in it
//!   8 u64 CLOCK_MONOTONIC ns  16 u32 kind  20 u32 a  24 u64 object  32 u64 b  40 [u8; 88] text

use std::sync::atomic::{fence, AtomicU64, Ordering};

/// Header word 0 once the writer set the header up.
pub const MAGIC: u32 = u32::from_le_bytes(*b"FXSN");
/// Layout version.
pub const VERSION: u32 = 1;
/// Bytes before the first record.
pub const HEADER: usize = 4096;
/// Bytes per record.
pub const RECORD: usize = 128;
/// Records the ring holds.
pub const CAPACITY: usize = 1 << 14;
/// The whole mapping.
pub const BYTES: usize = HEADER + CAPACITY * RECORD;
/// Bytes of a record's text.
pub const TEXT: usize = 88;

/// What the game called. `a`, `object`, `b` and `text` per kind; a call naming its ids by string
/// carries the ids the engine hashes them to (FNV-1 of the lowercased string) and the string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Kind {
    /// a event id, object.
    Post = 1,
    /// a event id, object, b action (0 stop, 1 pause, 2 resume, 3 break, 4 release envelope).
    Action = 2,
    /// a state group, b state.
    State = 3,
    /// a switch group, object, b switch.
    Switch = 4,
    /// object, text its name.
    Register = 5,
    /// object.
    Unregister = 6,
    /// object, or 0 for every object.
    StopAll = 7,
    /// a its id, text the string: a name the game hashed, recorded once per process.
    Name = 8,
}

impl Kind {
    /// The kind a record's word names.
    pub fn from_u32(v: u32) -> Option<Self> {
        use Kind::*;
        [Post, Action, State, Switch, Register, Unregister, StopAll, Name].into_iter().find(|k| *k as u32 == v)
    }
}

/// One call, as [`Kind`] lays its fields out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record {
    /// When the game made the call, CLOCK_MONOTONIC.
    pub t_ns: u64,
    /// A [`Kind`] as a number.
    pub kind: u32,
    /// The call's id.
    pub a: u32,
    /// The game object it is on.
    pub object: u64,
    /// The call's second value.
    pub b: u64,
    /// NUL-padded.
    pub text: [u8; TEXT],
}

impl Record {
    /// The text up to its first NUL.
    pub fn text(&self) -> &str {
        let n = self.text.iter().position(|&c| c == 0).unwrap_or(TEXT);
        std::str::from_utf8(&self.text[..n]).unwrap_or("")
    }
}

/// Writes records into a mapping laid out as above. Any thread may write at any time.
pub struct Writer {
    base: *mut u8,
}

// SAFETY: every slot is claimed by one writer through `head`; the shared header is atomics.
unsafe impl Send for Writer {}
// SAFETY: as for Send.
unsafe impl Sync for Writer {}

impl Writer {
    /// # Safety
    /// `base` points to `BYTES` zeroed, writable bytes that outlive the writer.
    pub unsafe fn new(base: *mut u8) -> Self {
        // SAFETY: header fields inside the mapping the caller vouches for.
        let w = |at: usize, v: u32| unsafe { (base.add(at) as *mut u32).write(v) };
        w(4, VERSION);
        w(8, CAPACITY as u32);
        w(12, RECORD as u32);
        fence(Ordering::Release);
        w(0, MAGIC);
        Self { base }
    }

    fn head(&self) -> &AtomicU64 {
        // SAFETY: offset 64 is 8-aligned in a page-aligned mapping.
        unsafe { &*(self.base.add(64) as *const AtomicU64) }
    }

    /// Claims the next slot and fills it; never blocks.
    pub fn write(&self, r: &Record) {
        let i = self.head().fetch_add(1, Ordering::Relaxed);
        // SAFETY: the slot is inside the mapping; no other writer holds index i.
        unsafe {
            let slot = self.base.add(HEADER + (i as usize & (CAPACITY - 1)) * RECORD);
            let seq = &*(slot as *const AtomicU64);
            seq.store(0, Ordering::Relaxed);
            fence(Ordering::Release);
            (slot.add(8) as *mut u64).write_volatile(r.t_ns);
            (slot.add(16) as *mut u32).write_volatile(r.kind);
            (slot.add(20) as *mut u32).write_volatile(r.a);
            (slot.add(24) as *mut u64).write_volatile(r.object);
            (slot.add(32) as *mut u64).write_volatile(r.b);
            std::ptr::copy_nonoverlapping(r.text.as_ptr(), slot.add(40), TEXT);
            seq.store(i + 1, Ordering::Release);
        }
    }
}

/// Records `from..` out of a copy of the mapping, oldest first, and the index to continue from.
/// A record overwritten or still being written is skipped.
pub fn read(mem: &[u8], from: u64) -> (Vec<Record>, u64) {
    let u32_at = |at: usize| u32::from_le_bytes(mem[at..at + 4].try_into().unwrap());
    let u64_at = |at: usize| u64::from_le_bytes(mem[at..at + 8].try_into().unwrap());
    if mem.len() < BYTES || u32_at(0) != MAGIC || u32_at(4) != VERSION {
        return (Vec::new(), from);
    }
    let head = u64_at(64);
    let start = from.max(head.saturating_sub(CAPACITY as u64));
    let mut out = Vec::new();
    for i in start..head {
        let s = HEADER + (i as usize & (CAPACITY - 1)) * RECORD;
        if u64_at(s) != i + 1 {
            continue;
        }
        out.push(Record {
            t_ns: u64_at(s + 8),
            kind: u32_at(s + 16),
            a: u32_at(s + 20),
            object: u64_at(s + 24),
            b: u64_at(s + 32),
            text: mem[s + 40..s + 40 + TEXT].try_into().unwrap(),
        });
    }
    (out, head)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(words: &[u64]) -> &[u8] {
        // SAFETY: plain integers viewed as their bytes.
        unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 8) }
    }

    #[test]
    fn writes_wraps_and_reads() {
        let mut words = vec![0u64; BYTES / 8];
        // SAFETY: BYTES zeroed, 8-aligned bytes that outlive the writer.
        let w = unsafe { Writer::new(words.as_mut_ptr() as *mut u8) };
        let mut text = [0u8; TEXT];
        text[..6].copy_from_slice(b"Avatar");
        for i in 0..(CAPACITY as u64 + 5) {
            w.write(&Record { t_ns: i, kind: Kind::Post as u32, a: i as u32, object: 7, b: 0, text });
        }
        let mem = bytes(&words);
        let (all, next) = read(mem, 0);
        assert_eq!(next, CAPACITY as u64 + 5);
        assert_eq!(all.len(), CAPACITY);
        assert_eq!(all[0].t_ns, 5);
        assert_eq!(all.last().unwrap().a, CAPACITY as u32 + 4);
        assert_eq!(all[0].text(), "Avatar");
        let (tail, _) = read(mem, next - 2);
        assert_eq!(tail.len(), 2);
    }

    #[test]
    fn skips_a_record_being_written() {
        let mut words = vec![0u64; BYTES / 8];
        // SAFETY: BYTES zeroed, 8-aligned bytes that outlive the writer.
        let w = unsafe { Writer::new(words.as_mut_ptr() as *mut u8) };
        let r = Record { t_ns: 1, kind: 1, a: 2, object: 3, b: 4, text: [0; TEXT] };
        w.write(&r);
        w.write(&r);
        words[(HEADER + RECORD) / 8] = 0;
        assert_eq!(read(bytes(&words), 0).0.len(), 1);
    }
}
