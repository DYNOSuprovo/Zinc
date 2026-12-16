//! mmap/munmap/madvise: std.posix on POSIX; VirtualAlloc and file views on Windows.
const std = @import("std");
const builtin = @import("builtin");
const win = builtin.os.tag == .windows;
const posix = std.posix;
const W = @import("win_mem.zig");

pub const page = std.heap.page_size_min;
pub const PROT = posix.PROT;
pub const MAP = if (win) packed struct(u32) {
    TYPE: enum(u4) { SHARED = 1, PRIVATE = 2 } = .PRIVATE,
    FIXED: bool = false,
    ANONYMOUS: bool = false,
    _: u26 = 0,
} else posix.MAP;
pub const MADV = if (win) struct {
    pub const NORMAL = 0;
    pub const RANDOM = 1;
    pub const SEQUENTIAL = 2;
    pub const WILLNEED = 3;
    pub const DONTNEED = 4;
    pub const HUGEPAGE = 14;
    pub const NOHUGEPAGE = 15;
} else posix.MADV;

pub const mmap = if (win) winMmap else posix.mmap;
pub const munmap = if (win) W.unmap else posix.munmap;
pub const madvise = if (win) winMadvise else posix.madvise;

/// Anonymous: committed private memory. A file (a HANDLE, or a CRT fd): a view of `len`
/// bytes from `off` (64 KiB aligned), copy-on-write when PRIVATE and writable. No FIXED.
fn winMmap(ptr: ?[*]align(page) u8, len: usize, prot: PROT, flags: MAP, fd: anytype, off: u64) error{ MemoryMappingNotSupported, OutOfMemory, AccessDenied }![]align(page) u8 {
    if (ptr != null or flags.FIXED) return error.MemoryMappingNotSupported;
    if (flags.ANONYMOUS) return W.alloc(len, prot.READ or prot.WRITE) orelse error.OutOfMemory;
    const h: *anyopaque = switch (@TypeOf(fd)) {
        c_int, comptime_int => W.osHandle(fd) orelse return error.AccessDenied,
        else => fd,
    };
    const cow = flags.TYPE == .PRIVATE and prot.WRITE;
    return W.view(h, len, off, prot.WRITE and !cow, cow) orelse error.AccessDenied;
}

/// WILLNEED prefetches; DONTNEED on private memory gives zero pages back, as on Linux.
fn winMadvise(p: [*]align(page) u8, len: usize, advice: u32) error{Unsupported}!void {
    switch (advice) {
        MADV.WILLNEED => W.prefetch(p, len),
        MADV.DONTNEED => W.zeroPrivate(p, len),
        else => {},
    }
}
