//! Taps a game's calls into its sound engine: the engine's exports are reached through
//! function-pointer slots the game's own modules fill on first use (IL2CPP's P/Invoke cache), and
//! the slots are swapped for trampolines that record the call and branch on to the engine with
//! every register as it came. A stripped engine with no slot to swap is patched inline instead,
//! one known build at a time.

use std::ffi::c_char;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use crate::modules::{self, Module};
use crate::ring::{self, Kind, Record, Writer};

/// Where a call keeps what is recorded of it, by argument register.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Shape {
    /// x0 event id, x1 object.
    Event = 0,
    /// x0 event name, x1 object.
    EventName,
    /// x0 event id, x1 action, x2 object.
    Action,
    /// x0 event id, x1 action.
    ActionGlobal,
    /// x0 event name, x1 action, x2 object.
    ActionName,
    /// x0 event name, x1 action.
    ActionNameGlobal,
    /// x0 group id, x1 value id.
    Group,
    /// x0 group name, x1 value name.
    GroupName,
    /// x0 group id, x1 value id, x2 object.
    GroupOn,
    /// x0 group name, x1 value name, x2 object.
    GroupNameOn,
    /// x0 object, x1 name.
    Register,
    /// x0 object.
    Object,
    /// Nothing.
    Global,
    /// x0 a string the game hashes.
    Name,
}

const SHAPES: [Shape; 14] = [
    Shape::Event,
    Shape::EventName,
    Shape::Action,
    Shape::ActionGlobal,
    Shape::ActionName,
    Shape::ActionNameGlobal,
    Shape::Group,
    Shape::GroupName,
    Shape::GroupOn,
    Shape::GroupNameOn,
    Shape::Register,
    Shape::Object,
    Shape::Global,
    Shape::Name,
];

/// One engine build: its library and the exports tapped.
struct Engine {
    library: &'static str,
    exports: &'static [(&'static str, Kind, Shape)],
    /// The exports are methods (x0 is `this`) reached through this vtable, in the library's own
    /// RELRO, instead of slots in the game's modules.
    vtable: Option<&'static str>,
}

const ENGINES: &[Engine] = &[
    // Wwise behind miHoYo's flat C API (Genshin Impact).
    Engine {
        library: "libMmoron.so",
        exports: &[
            ("PostEvent", Kind::Post, Shape::Event),
            ("ExecuteActionOnEvent", Kind::Action, Shape::Action),
            ("SetState", Kind::State, Shape::Group),
            ("SetSwitch", Kind::Switch, Shape::GroupOn),
            ("RegisterGameObjectWithName", Kind::Register, Shape::Register),
            ("UnregisterGameObject", Kind::Unregister, Shape::Object),
            ("StopAllOnGameObject", Kind::StopAll, Shape::Object),
        ],
        vtable: None,
    },
    // Wwise's Unity integration, SWIG bindings (Honkai: Star Rail and most Unity games on Wwise).
    Engine {
        library: "libAkSoundEngine.so",
        exports: &[
            ("CSharp_PostEvent__SWIG_0", Kind::Post, Shape::Event),
            ("CSharp_PostEvent__SWIG_1", Kind::Post, Shape::Event),
            ("CSharp_PostEvent__SWIG_2", Kind::Post, Shape::Event),
            ("CSharp_PostEvent__SWIG_3", Kind::Post, Shape::Event),
            ("CSharp_PostEvent__SWIG_4", Kind::Post, Shape::EventName),
            ("CSharp_PostEvent__SWIG_5", Kind::Post, Shape::EventName),
            ("CSharp_PostEvent__SWIG_6", Kind::Post, Shape::EventName),
            ("CSharp_PostEvent__SWIG_7", Kind::Post, Shape::EventName),
            ("CSharp_ExecuteActionOnEvent__SWIG_0", Kind::Action, Shape::Action),
            ("CSharp_ExecuteActionOnEvent__SWIG_1", Kind::Action, Shape::Action),
            ("CSharp_ExecuteActionOnEvent__SWIG_2", Kind::Action, Shape::Action),
            ("CSharp_ExecuteActionOnEvent__SWIG_3", Kind::Action, Shape::Action),
            ("CSharp_ExecuteActionOnEvent__SWIG_4", Kind::Action, Shape::ActionGlobal),
            ("CSharp_ExecuteActionOnEvent__SWIG_5", Kind::Action, Shape::ActionName),
            ("CSharp_ExecuteActionOnEvent__SWIG_6", Kind::Action, Shape::ActionName),
            ("CSharp_ExecuteActionOnEvent__SWIG_7", Kind::Action, Shape::ActionName),
            ("CSharp_ExecuteActionOnEvent__SWIG_8", Kind::Action, Shape::ActionName),
            ("CSharp_ExecuteActionOnEvent__SWIG_9", Kind::Action, Shape::ActionNameGlobal),
            ("CSharp_SetState__SWIG_0", Kind::State, Shape::Group),
            ("CSharp_SetState__SWIG_1", Kind::State, Shape::GroupName),
            ("CSharp_SetSwitch__SWIG_0", Kind::Switch, Shape::GroupOn),
            ("CSharp_SetSwitch__SWIG_1", Kind::Switch, Shape::GroupNameOn),
            ("CSharp_RegisterGameObjInternal_WithName", Kind::Register, Shape::Register),
            ("CSharp_UnregisterGameObjInternal", Kind::Unregister, Shape::Object),
            ("CSharp_StopAll__SWIG_0", Kind::StopAll, Shape::Object),
            ("CSharp_StopAll__SWIG_1", Kind::StopAll, Shape::Global),
            ("CSharp_GetIDFromString", Kind::Name, Shape::Name),
        ],
        vtable: None,
    },
    // Wwise 2025.1's Unreal integration: every call goes through IWwiseSoundEngineAPI (Wuthering
    // Waves).
    Engine {
        library: "libUE4.so",
        exports: &[
            ("_ZN27FWwiseSoundEngineAPI_2025_19PostEventEjmjPFv14AkCallbackTypeP19AkEventCallbackInfoPvS3_ES3_jP20AkExternalSourceInfoj", Kind::Post, Shape::Event),
            ("_ZN27FWwiseSoundEngineAPI_2025_19PostEventEPKcmjPFv14AkCallbackTypeP19AkEventCallbackInfoPvS5_ES5_jP20AkExternalSourceInfoj", Kind::Post, Shape::EventName),
            ("_ZN27FWwiseSoundEngineAPI_2025_120ExecuteActionOnEventEj19AkActionOnEventTypemi20AkCurveInterpolationj", Kind::Action, Shape::Action),
            ("_ZN27FWwiseSoundEngineAPI_2025_120ExecuteActionOnEventEPKc19AkActionOnEventTypemi20AkCurveInterpolationj", Kind::Action, Shape::ActionName),
            ("_ZN27FWwiseSoundEngineAPI_2025_18SetStateEjj", Kind::State, Shape::Group),
            ("_ZN27FWwiseSoundEngineAPI_2025_18SetStateEPKcS1_", Kind::State, Shape::GroupName),
            ("_ZN27FWwiseSoundEngineAPI_2025_19SetSwitchEjjm", Kind::Switch, Shape::GroupOn),
            ("_ZN27FWwiseSoundEngineAPI_2025_19SetSwitchEPKcS1_m", Kind::Switch, Shape::GroupNameOn),
            ("_ZN27FWwiseSoundEngineAPI_2025_115RegisterGameObjEmPKc", Kind::Register, Shape::Register),
            ("_ZN27FWwiseSoundEngineAPI_2025_117UnregisterGameObjEm", Kind::Unregister, Shape::Object),
            ("_ZN27FWwiseSoundEngineAPI_2025_17StopAllEm", Kind::StopAll, Shape::Object),
            ("_ZN27FWwiseSoundEngineAPI_2025_115GetIDFromStringEPKc", Kind::Name, Shape::Name),
        ],
        vtable: Some("_ZTV27FWwiseSoundEngineAPI_2025_1"),
    },
];

/// A function of a stripped engine, entered through a jump written over its first instructions.
struct Patch {
    library: &'static str,
    /// Image address of the function.
    at: usize,
    /// Its first bytes in the build known: the first STOLEN of them move to a stub, so they must
    /// not be PC-relative.
    expect: [u8; 32],
    kind: Kind,
    shape: Shape,
}

/// Bytes moved from a patched function's entry: `ldr x16, #8; br x16; .quad trampoline`.
const STOLEN: usize = 16;

const PATCHES: &[Patch] = &[
    // Delta Force 1.203.37119 (Garena, libUE4.so build a25348de): AK::SoundEngine::PostEvent(id,
    // object, flags, callback, cookie, external count, externals, playing id).
    Patch {
        library: "libUE4.so",
        at: 0x110b_6930,
        expect: *b"\xff\xc3\x01\xd1\xfd\x7b\x02\xa9\xfa\x67\x03\xa9\xf8\x5f\x04\xa9\
                   \xf6\x57\x05\xa9\xf4\x4f\x06\xa9\xfd\x83\x00\x91\x5a\xd0\x3b\xd5",
        kind: Kind::Post,
        shape: Shape::Event,
    },
];

/// SPECS: the call is a method, its arguments from x1.
const MEMBER: u32 = 1 << 16;

const HOOKS: usize = 32;

static ORIGINALS: [AtomicUsize; HOOKS] = [const { AtomicUsize::new(0) }; HOOKS];
/// Kind | shape << 8, per trampoline.
static SPECS: [AtomicU32; HOOKS] = [const { AtomicU32::new(0) }; HOOKS];
static WRITER: OnceLock<Writer> = OnceLock::new();
/// Ids of the names already recorded, open addressing; 0 is empty.
static NAMES: [AtomicU32; 8192] = [const { AtomicU32::new(0) }; 8192];

fn now_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: a valid out pointer.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// Appends the NUL-terminated string at `p` to `text` from `at`, keeping a NUL at the end, and
/// returns the id Wwise hashes it to (FNV-1 32 over its lowercased bytes) with the new length.
fn take_name(p: u64, text: &mut [u8; ring::TEXT], mut at: usize) -> (u32, usize) {
    let p = p as *const u8;
    let mut h: u32 = 2_166_136_261;
    if p.is_null() {
        return (0, at);
    }
    for i in 0..4096 {
        // SAFETY: the NUL-terminated string the game hands the engine, read as the engine would.
        let c = unsafe { *p.add(i) };
        if c == 0 {
            break;
        }
        h = h.wrapping_mul(16_777_619) ^ c.to_ascii_lowercase() as u32;
        if at < ring::TEXT - 1 {
            text[at] = c;
            at += 1;
        }
    }
    (h, at)
}

/// Whether `id` is recorded for the first time; a full table counts every name as new.
fn first_name(id: u32) -> bool {
    let id = id.max(1);
    let mask = NAMES.len() - 1;
    let mut i = id as usize & mask;
    for _ in 0..64 {
        match NAMES[i].compare_exchange(0, id, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(v) if v == id => return false,
            Err(_) => i = (i + 1) & mask,
        }
    }
    true
}

/// Called by trampoline `hook` with the caller's x0..x7, before the engine runs.
extern "C" fn record(hook: usize, x: *const u64) {
    let Some(w) = WRITER.get() else { return };
    // SAFETY: the trampoline passes its 8 saved registers.
    let x = unsafe { std::slice::from_raw_parts(x, 8) };
    let spec = SPECS[hook].load(Ordering::Relaxed);
    let (Some(kind), Some(&shape)) = (Kind::from_u32(spec & 0xFF), SHAPES.get((spec >> 8 & 0xFF) as usize)) else {
        return;
    };
    let x = if spec & MEMBER != 0 { &x[1..] } else { x };
    let mut r = Record { t_ns: now_ns(), kind: kind as u32, a: 0, object: 0, b: 0, text: [0; ring::TEXT] };
    let id = |v: u64| v as u32;
    match shape {
        Shape::Event => (r.a, r.object) = (id(x[0]), x[1]),
        Shape::EventName => {
            r.a = take_name(x[0], &mut r.text, 0).0;
            r.object = x[1];
        }
        Shape::Action => (r.a, r.b, r.object) = (id(x[0]), id(x[1]) as u64, x[2]),
        Shape::ActionGlobal => (r.a, r.b) = (id(x[0]), id(x[1]) as u64),
        Shape::ActionName | Shape::ActionNameGlobal => {
            r.a = take_name(x[0], &mut r.text, 0).0;
            r.b = id(x[1]) as u64;
            if shape == Shape::ActionName {
                r.object = x[2];
            }
        }
        Shape::Group => (r.a, r.b) = (id(x[0]), id(x[1]) as u64),
        Shape::GroupOn => (r.a, r.b, r.object) = (id(x[0]), id(x[1]) as u64, x[2]),
        Shape::GroupName | Shape::GroupNameOn => {
            let (group, at) = take_name(x[0], &mut r.text, 0);
            if at < ring::TEXT - 1 {
                r.text[at] = b'/';
            }
            r.a = group;
            r.b = take_name(x[1], &mut r.text, at + 1).0 as u64;
            if shape == Shape::GroupNameOn {
                r.object = x[2];
            }
        }
        Shape::Register => {
            r.object = x[0];
            take_name(x[1], &mut r.text, 0);
        }
        Shape::Object => r.object = x[0],
        Shape::Global => {}
        Shape::Name => {
            r.a = take_name(x[0], &mut r.text, 0).0;
            if !first_name(r.a) {
                return;
            }
        }
    }
    w.write(&r);
}

macro_rules! trampolines {
    ($($k:literal => $name:ident),*) => {
        $(
            // bti c; save fp, lr, x0..x8, q0..q7; record(k, &x0); restore; branch to the original.
            std::arch::global_asm!(
                concat!(".globl ", stringify!($name)),
                concat!(".hidden ", stringify!($name)),
                concat!(".type ", stringify!($name), ", %function"),
                ".p2align 2",
                concat!(stringify!($name), ":"),
                "hint #34",
                "sub sp, sp, #224",
                "stp x29, x30, [sp]",
                "mov x29, sp",
                "stp x0, x1, [sp, #16]",
                "stp x2, x3, [sp, #32]",
                "stp x4, x5, [sp, #48]",
                "stp x6, x7, [sp, #64]",
                "str x8, [sp, #80]",
                "stp q0, q1, [sp, #96]",
                "stp q2, q3, [sp, #128]",
                "stp q4, q5, [sp, #160]",
                "stp q6, q7, [sp, #192]",
                "mov x0, #{k}",
                "add x1, sp, #16",
                "bl {record}",
                "ldp q6, q7, [sp, #192]",
                "ldp q4, q5, [sp, #160]",
                "ldp q2, q3, [sp, #128]",
                "ldp q0, q1, [sp, #96]",
                "ldr x8, [sp, #80]",
                "ldp x6, x7, [sp, #64]",
                "ldp x4, x5, [sp, #48]",
                "ldp x2, x3, [sp, #32]",
                "ldp x0, x1, [sp, #16]",
                "ldp x29, x30, [sp]",
                "add sp, sp, #224",
                "adrp x16, {originals}",
                "add x16, x16, :lo12:{originals}",
                "ldr x16, [x16, #{k} * 8]",
                "br x16",
                k = const $k,
                record = sym record,
                originals = sym ORIGINALS,
            );
        )*
        unsafe extern "C" {
            $(fn $name();)*
        }
        fn trampoline(k: usize) -> usize {
            [$($name as *const () as usize),*][k]
        }
    };
}

trampolines!(
    0 => framefx_sounds_trampoline_0, 1 => framefx_sounds_trampoline_1,
    2 => framefx_sounds_trampoline_2, 3 => framefx_sounds_trampoline_3,
    4 => framefx_sounds_trampoline_4, 5 => framefx_sounds_trampoline_5,
    6 => framefx_sounds_trampoline_6, 7 => framefx_sounds_trampoline_7,
    8 => framefx_sounds_trampoline_8, 9 => framefx_sounds_trampoline_9,
    10 => framefx_sounds_trampoline_10, 11 => framefx_sounds_trampoline_11,
    12 => framefx_sounds_trampoline_12, 13 => framefx_sounds_trampoline_13,
    14 => framefx_sounds_trampoline_14, 15 => framefx_sounds_trampoline_15,
    16 => framefx_sounds_trampoline_16, 17 => framefx_sounds_trampoline_17,
    18 => framefx_sounds_trampoline_18, 19 => framefx_sounds_trampoline_19,
    20 => framefx_sounds_trampoline_20, 21 => framefx_sounds_trampoline_21,
    22 => framefx_sounds_trampoline_22, 23 => framefx_sounds_trampoline_23,
    24 => framefx_sounds_trampoline_24, 25 => framefx_sounds_trampoline_25,
    26 => framefx_sounds_trampoline_26, 27 => framefx_sounds_trampoline_27,
    28 => framefx_sounds_trampoline_28, 29 => framefx_sounds_trampoline_29,
    30 => framefx_sounds_trampoline_30, 31 => framefx_sounds_trampoline_31
);

fn log(text: &str) {
    unsafe extern "C" {
        fn __android_log_write(prio: i32, tag: *const c_char, text: *const c_char) -> i32;
    }
    let text = std::ffi::CString::new(text).unwrap_or_default();
    // SAFETY: NUL-terminated strings; 4 = ANDROID_LOG_INFO.
    unsafe { __android_log_write(4, c"framefx-sounds".as_ptr(), text.as_ptr()) };
}

/// The ring: shared memory of this process's own, handed to the broker for Hentak when the game
/// taps its sounds for it (read from outside through /proc either way). libcutils' region is
/// ashmem, or a memfd sealed at its size where the kernel labels memfds by class: one every reader
/// may already map from an app, and none can be made to fault past its end.
fn map_ring() -> Option<*mut u8> {
    unsafe extern "C" {
        fn ashmem_create_region(name: *const libc::c_char, size: usize) -> libc::c_int;
        // src/engine.cpp
        fn framefx_sounds_share(fd: i32) -> bool;
    }
    // SAFETY: a NUL-terminated name; plain syscalls on a descriptor this function owns until it
    // closes it.
    unsafe {
        let fd = ashmem_create_region(c"framefx-sounds".as_ptr(), ring::BYTES);
        if fd < 0 {
            return None;
        }
        let p = libc::mmap(std::ptr::null_mut(), ring::BYTES, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
        let mapped = p != libc::MAP_FAILED;
        if mapped && framefx_sounds_share(fd) {
            log("ring shared with Hentak");
        }
        libc::close(fd);
        mapped.then_some(p as *mut u8)
    }
}

/// Whether the page holding `addr` is mapped writable now: the game may have protected it since
/// it loaded.
fn writable(addr: usize) -> bool {
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else { return false };
    maps.lines().any(|l| {
        let mut f = l.split_whitespace();
        let (Some(range), Some(perms)) = (f.next(), f.next()) else { return false };
        let Some((s, e)) = range.split_once('-') else { return false };
        let (Ok(s), Ok(e)) = (usize::from_str_radix(s, 16), usize::from_str_radix(e, 16)) else { return false };
        (s..e).contains(&addr) && perms.as_bytes().get(1) == Some(&b'w')
    })
}

/// Swaps the entries of a vtable in RELRO that hold a tapped export, opening each page for the
/// store alone.
fn swap_vtable((start, size): (usize, usize), targets: &[usize]) -> usize {
    // SAFETY: sysconf has no preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let mut swapped = 0;
    for at in (start..start + size).step_by(8) {
        // SAFETY: an 8-aligned word of the vtable, readable as RELRO is.
        let w = unsafe { &*(at as *const AtomicU64) };
        let v = w.load(Ordering::Relaxed) as usize;
        let Some(k) = targets.iter().position(|&t| t != 0 && t == v) else { continue };
        let p = (at & !(page - 1)) as *mut libc::c_void;
        // SAFETY: the vtable's own page, made writable for one store and read-only again.
        unsafe {
            if libc::mprotect(p, page, libc::PROT_READ | libc::PROT_WRITE) != 0 {
                continue;
            }
            if w.compare_exchange(v as u64, trampoline(k) as u64, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
                swapped += 1;
            }
            libc::mprotect(p, page, libc::PROT_READ);
        }
    }
    swapped
}

/// Swaps every slot in the game's own writable memory that holds a tapped export (`targets[k]`,
/// 0 for none). Returns how many it swapped.
fn swap(mods: &[Module], engine: &Module, targets: &[usize]) -> usize {
    let mut swapped = 0;
    for m in mods {
        // The game's libraries alone: system ones never hold these, and the engine's own data
        // holds its internal calls.
        if !m.path.starts_with("/data/") || m.base == engine.base {
            continue;
        }
        for &(start, end) in &m.writable {
            let start = (start + 7) & !7;
            // SAFETY: a writable load of a loaded image is mapped readable for its whole span.
            let words = unsafe { std::slice::from_raw_parts(start as *const AtomicU64, (end - start) / 8) };
            for w in words {
                let v = w.load(Ordering::Relaxed) as usize;
                if v == 0 {
                    continue;
                }
                let Some(k) = targets.iter().position(|&t| t == v) else { continue };
                if !writable(w as *const _ as usize) {
                    continue;
                }
                if w.compare_exchange(v as u64, trampoline(k) as u64, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
                    swapped += 1;
                }
            }
        }
    }
    swapped
}

/// Makes freshly written code at `start..start + len` visible to instruction fetch.
fn sync_code(start: usize, len: usize) {
    let mut at = start & !63;
    while at < start + len {
        // SAFETY: cache maintenance by address on memory this process maps.
        unsafe { std::arch::asm!("dc cvau, {0}", in(reg) at) };
        at += 64;
    }
    // SAFETY: barriers only.
    unsafe { std::arch::asm!("dsb ish") };
    let mut at = start & !63;
    while at < start + len {
        // SAFETY: as above.
        unsafe { std::arch::asm!("ic ivau, {0}", in(reg) at) };
        at += 64;
    }
    // SAFETY: barriers only.
    unsafe { std::arch::asm!("dsb ish", "isb") };
}

/// `ldr x16, #8; br x16; .quad to`.
fn jump(to: usize) -> [u8; STOLEN] {
    let mut j = [0u8; STOLEN];
    j[..4].copy_from_slice(&0x5800_0050u32.to_le_bytes());
    j[4..8].copy_from_slice(&0xd61f_0200u32.to_le_bytes());
    j[8..].copy_from_slice(&(to as u64).to_le_bytes());
    j
}

/// Enters `func` through trampoline `k`: its first STOLEN bytes move to an executable stub that
/// jumps back past them, and the page holding them is replaced, in one mremap, by a copy with a
/// jump to the trampoline written over them. Text stays as mapped; the copy is anonymous.
fn patch_inline(func: usize, k: usize) -> bool {
    // SAFETY: sysconf has no preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let page_at = func & !(page - 1);
    if func + STOLEN > page_at + page {
        return false;
    }
    let rw = libc::PROT_READ | libc::PROT_WRITE;
    let anon = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
    // SAFETY: fresh private mappings this function owns until they are published; `func`'s page is
    // mapped executable and so readable.
    unsafe {
        let stub = libc::mmap(std::ptr::null_mut(), page, rw, anon, -1, 0);
        if stub == libc::MAP_FAILED {
            return false;
        }
        let stub = stub as *mut u8;
        std::ptr::copy_nonoverlapping(func as *const u8, stub, STOLEN);
        std::ptr::copy_nonoverlapping(jump(func + STOLEN).as_ptr(), stub.add(STOLEN), STOLEN);
        if libc::mprotect(stub as *mut _, page, libc::PROT_READ | libc::PROT_EXEC) != 0 {
            libc::munmap(stub as *mut _, page);
            return false;
        }
        sync_code(stub as usize, 2 * STOLEN);
        ORIGINALS[k].store(stub as usize, Ordering::Release);

        let copy = libc::mmap(std::ptr::null_mut(), page, rw, anon, -1, 0);
        if copy == libc::MAP_FAILED {
            return false;
        }
        let copy = copy as *mut u8;
        std::ptr::copy_nonoverlapping(page_at as *const u8, copy, page);
        std::ptr::copy_nonoverlapping(jump(trampoline(k)).as_ptr(), copy.add(func - page_at), STOLEN);
        let fixed = libc::mprotect(copy as *mut _, page, libc::PROT_READ | libc::PROT_EXEC) == 0
            // MREMAP_MAYMOVE | MREMAP_FIXED; bionic's libc crate has no binding.
            && libc::syscall(libc::SYS_mremap, copy, page, page, 3, page_at) == page_at as libc::c_long;
        if !fixed {
            libc::munmap(copy as *mut _, page);
            return false;
        }
        sync_code(func, STOLEN);
    }
    true
}

/// Patches the known builds loaded here; true once one is in. Returns false, touching nothing,
/// for a library whose bytes differ from the build known.
fn patch_known(mods: &[Module]) -> bool {
    let mut done = false;
    for (k, p) in PATCHES.iter().enumerate() {
        let Some(m) = mods.iter().find(|m| m.file_name() == p.library) else { continue };
        let func = m.base + p.at;
        let loaded = m.executable.iter().any(|&(s, e)| s <= func && func + 32 <= e);
        // SAFETY: inside the library's executable load, so mapped and readable.
        if !loaded || unsafe { std::slice::from_raw_parts(func as *const u8, 32) } != p.expect {
            log(&format!("{}: not the build known at {:#x}; staying off", p.library, p.at));
            continue;
        }
        if WRITER.get().is_none() {
            let Some(base) = map_ring() else { return false };
            // SAFETY: a fresh zeroed mapping of ring::BYTES that lives for the process.
            let _ = WRITER.set(unsafe { Writer::new(base) });
        }
        SPECS[k].store(p.kind as u32 | (p.shape as u32) << 8, Ordering::Relaxed);
        if patch_inline(func, k) {
            log(&format!("{}: patched {:#x} inline", p.library, p.at));
            done = true;
        } else {
            log(&format!("{}: patching {:#x} failed (errno {})", p.library, p.at, std::io::Error::last_os_error()));
        }
    }
    done
}

/// What to swap once the engine is loaded.
struct Plan {
    engine: &'static Engine,
    /// Export addresses by trampoline, 0 where missing.
    targets: Vec<usize>,
    /// The vtable's address and size, for an engine reached through one.
    vtable: Option<(usize, usize)>,
}

/// The first engine loaded here whose exports (and vtable) are all where it expects them.
fn find(mods: &[Module]) -> Option<Plan> {
    for e in ENGINES {
        let Some(m) = mods.iter().find(|m| m.file_name() == e.library) else { continue };
        let vtable = match e.vtable {
            Some(name) => match m.sized_symbol(name) {
                Some(v) => Some(v),
                None => continue,
            },
            None => None,
        };
        let targets: Vec<usize> = e.exports.iter().map(|(s, _, _)| m.symbol(s).unwrap_or(0)).collect();
        if !targets.iter().zip(e.exports).any(|(&t, (_, k, _))| t != 0 && *k == Kind::Post) {
            continue;
        }
        return Some(Plan { engine: e, targets, vtable });
    }
    None
}

fn run() {
    let started = Instant::now();
    let mut ready: Option<Plan> = None;
    let mut total = 0;
    loop {
        let mods = modules::loaded();
        if let Some(plan) = &ready {
            // A pass after the originals were published, so no game thread can reach a
            // trampoline before its original is visible.
            let n = match plan.vtable {
                // Entries never move back: one pass is all a vtable needs.
                Some(v) if total == 0 => swap_vtable(v, &plan.targets),
                Some(_) => return,
                None => match mods.iter().find(|m| m.file_name() == plan.engine.library) {
                    Some(engine) => swap(&mods, engine, &plan.targets),
                    None => 0,
                },
            };
            if n > 0 {
                total += n;
                log(&format!("{n} slots swapped, {total} in all"));
            } else if plan.vtable.is_some() {
                log("vtable holds none of the exports; staying off");
                return;
            }
        } else if let Some(plan) = find(&mods) {
            let Some(base) = map_ring() else { return };
            // SAFETY: a fresh zeroed mapping of ring::BYTES that lives for the process.
            let _ = WRITER.set(unsafe { Writer::new(base) });
            let member = if plan.engine.vtable.is_some() { MEMBER } else { 0 };
            for (k, (&t, (_, kind, shape))) in plan.targets.iter().zip(plan.engine.exports).enumerate() {
                SPECS[k].store(*kind as u32 | (*shape as u32) << 8 | member, Ordering::Relaxed);
                ORIGINALS[k].store(t, Ordering::Release);
            }
            let found = plan.targets.iter().filter(|&&t| t != 0).count();
            log(&format!("{}: {found} of {} exports", plan.engine.library, plan.targets.len()));
            ready = Some(plan);
        } else if mods.iter().any(|m| PATCHES.iter().any(|p| m.file_name() == p.library)) {
            // A stripped engine: one go, patched or not.
            if ALLOW_PATCH.load(Ordering::Relaxed) {
                patch_known(&mods);
            } else {
                log("stripped engine: code patching not allowed; staying off");
            }
            return;
        } else if started.elapsed() > Duration::from_secs(600) {
            return;
        }
        // P/Invoke slots fill on each binding's first call: look often early, then rarely.
        let early = started.elapsed() < Duration::from_secs(60);
        std::thread::sleep(Duration::from_secs(if early { 2 } else { 10 }));
    }
}

/// Whether the game's settings let the tap patch code.
static ALLOW_PATCH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn start(allow_patch: bool) {
    ALLOW_PATCH.store(allow_patch, Ordering::Relaxed);
    const _: () = {
        let mut i = 0;
        while i < ENGINES.len() {
            assert!(ENGINES[i].exports.len() <= HOOKS);
            i += 1;
        }
    };
    static STARTED: OnceLock<()> = OnceLock::new();
    if STARTED.set(()).is_ok() {
        let _ = std::thread::Builder::new().name("framefx-sounds".into()).spawn(|| {
            // SAFETY: lowers this thread alone.
            unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 10) };
            run();
        });
    }
}
