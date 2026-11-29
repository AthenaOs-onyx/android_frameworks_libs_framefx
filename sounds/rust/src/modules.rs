//! The libraries loaded in this process, read from the linker's own list, and their exported
//! symbols read from the loaded image: no dlopen, so another linker namespace's library is found
//! the same way.

use std::ffi::{c_int, c_void, CStr};

/// One loaded library.
pub struct Module {
    /// As the linker names it.
    pub path: String,
    /// Load bias: an image address plus this is where it lives.
    pub base: usize,
    dynamic: Option<usize>,
    /// Writable after relocation: the PF_W loads less their RELRO part.
    pub writable: Vec<(usize, usize)>,
    /// The PF_X loads.
    pub executable: Vec<(usize, usize)>,
}

/// Every library loaded now, the executable first.
pub fn loaded() -> Vec<Module> {
    unsafe extern "C" fn each(info: *mut libc::dl_phdr_info, _: usize, out: *mut c_void) -> c_int {
        // SAFETY: the linker hands a valid entry; `out` is the Vec below.
        let (info, out) = unsafe { (&*info, &mut *(out as *mut Vec<Module>)) };
        let path = if info.dlpi_name.is_null() {
            String::new()
        } else {
            // SAFETY: the linker's NUL-terminated path for this entry.
            unsafe { CStr::from_ptr(info.dlpi_name) }.to_string_lossy().into_owned()
        };
        let base = info.dlpi_addr as usize;
        // SAFETY: the entry's program headers, dlpi_phnum of them.
        let phdrs = unsafe { std::slice::from_raw_parts(info.dlpi_phdr, info.dlpi_phnum as usize) };
        let mut m = Module { path, base, dynamic: None, writable: Vec::new(), executable: Vec::new() };
        let mut relro = (0, 0);
        for p in phdrs {
            let (start, end) = (base + p.p_vaddr as usize, base + (p.p_vaddr + p.p_memsz) as usize);
            match p.p_type {
                libc::PT_DYNAMIC => m.dynamic = Some(start),
                libc::PT_GNU_RELRO => relro = (start, end),
                libc::PT_LOAD if p.p_flags & 2 != 0 => m.writable.push((start, end)),
                libc::PT_LOAD if p.p_flags & 1 != 0 => m.executable.push((start, end)),
                _ => {}
            }
        }
        m.writable = m.writable.iter().flat_map(|&r| subtract(r, relro)).collect();
        out.push(m);
        0
    }
    let mut out: Vec<Module> = Vec::new();
    // SAFETY: the callback only reads what the linker hands it.
    unsafe { libc::dl_iterate_phdr(Some(each), &mut out as *mut _ as *mut c_void) };
    out
}

fn subtract((s, e): (usize, usize), (rs, re): (usize, usize)) -> Vec<(usize, usize)> {
    [(s, e.min(rs)), (s.max(re), e)].into_iter().filter(|&(a, b)| a < b).collect()
}

const DT_STRTAB: i64 = 5;
const DT_SYMTAB: i64 = 6;
const DT_HASH: i64 = 4;
const DT_GNU_HASH: i64 = 0x6fff_fef5;
const SYM: usize = 24;

fn gnu_hash(name: &[u8]) -> u32 {
    name.iter().fold(5381u32, |h, &c| h.wrapping_mul(33).wrapping_add(c as u32))
}

impl Module {
    /// The path's last component.
    pub fn file_name(&self) -> &str {
        self.path.rsplit('/').next().unwrap_or("")
    }

    /// The address of a defined dynamic symbol.
    pub fn symbol(&self, name: &str) -> Option<usize> {
        self.sized_symbol(name).map(|(a, _)| a)
    }

    /// The address and size of a defined dynamic symbol.
    pub fn sized_symbol(&self, name: &str) -> Option<(usize, usize)> {
        let dynamic = self.dynamic?;
        let (mut strtab, mut symtab, mut gnu, mut sysv) = (0, 0, 0, 0);
        // SAFETY: PT_DYNAMIC of a loaded image, terminated by DT_NULL.
        unsafe {
            let mut d = dynamic as *const [u64; 2];
            while (*d)[0] != 0 {
                let v = (*d)[1] as usize;
                match (*d)[0] as i64 {
                    DT_STRTAB => strtab = v,
                    DT_SYMTAB => symtab = v,
                    DT_GNU_HASH => gnu = v,
                    DT_HASH => sysv = v,
                    _ => {}
                }
                d = d.add(1);
            }
        }
        // glibc rewrites these to addresses, bionic leaves them image-relative.
        let at = |v: usize| if v != 0 && v < self.base { self.base + v } else { v };
        let (strtab, symtab, gnu, sysv) = (at(strtab), at(symtab), at(gnu), at(sysv));
        if strtab == 0 || symtab == 0 {
            return None;
        }
        let want = name.as_bytes();
        // SAFETY: the tables of a loaded image; indices come from its own hash tables.
        let matches = |i: usize| unsafe {
            let s = symtab + i * SYM;
            let value = *((s + 8) as *const u64) as usize;
            let size = *((s + 16) as *const u64) as usize;
            let shndx = *((s + 6) as *const u16);
            let n = CStr::from_ptr((strtab + *(s as *const u32) as usize) as *const _);
            (shndx != 0 && value != 0 && n.to_bytes() == want).then(|| (self.base + value, size))
        };
        if gnu != 0 {
            // SAFETY: as above.
            unsafe {
                let t = gnu as *const u32;
                let (buckets, offset, bloom) = (*t as usize, *t.add(1) as usize, *t.add(2) as usize);
                let bucket = t.add(4 + bloom * 2);
                let chain = bucket.add(buckets);
                let h = gnu_hash(want);
                let mut i = *bucket.add(h as usize % buckets) as usize;
                if i < offset {
                    return None;
                }
                loop {
                    let c = *chain.add(i - offset);
                    if c | 1 == h | 1 {
                        if let Some(a) = matches(i) {
                            return Some(a);
                        }
                    }
                    if c & 1 != 0 {
                        return None;
                    }
                    i += 1;
                }
            }
        }
        if sysv != 0 {
            // SAFETY: as above; nchain counts the symbols.
            let n = unsafe { *(sysv as *const u32).add(1) } as usize;
            return (1..n).find_map(matches);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_libc_symbols() {
        let mods = loaded();
        let libc_mod = mods.iter().find(|m| m.file_name().starts_with("libc.so")).expect("libc");
        assert_eq!(libc_mod.symbol("getpid"), Some(libc::getpid as *const () as usize));
        assert_eq!(libc_mod.symbol("no_such_symbol_here"), None);
    }

    #[test]
    fn relro_is_cut_out() {
        assert_eq!(subtract((0, 100), (0, 40)), vec![(40, 100)]);
        assert_eq!(subtract((0, 100), (200, 300)), vec![(0, 100)]);
        assert_eq!(subtract((0, 100), (10, 20)), vec![(0, 10), (20, 100)]);
    }
}
