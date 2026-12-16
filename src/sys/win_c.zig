//! The POSIX calls ZInC uses, on Windows: int fds, where a socket is its SOCKET value and
//! anything else a CRT fd. Handles are created non-inheritable (the CLOEXEC equivalent).
const std = @import("std");
const sc = std.c;
const w = std.os.windows;
const sock = @import("win_sock.zig");

pub const fd_t = c_int;
pub const pid_t = c_int;
pub const mode_t = u32;
pub const off_t = i64;
pub const E = sc.E;
pub const timespec = extern struct { sec: i64, nsec: i64 };
pub const FILE = sc.FILE;
pub const _exit = sc._exit;
pub const exit = sc.exit;
pub const fopen = sc.fopen;
pub const fclose = sc.fclose;
pub const fread = sc.fread;
pub const fwrite = sc.fwrite;
pub const fflush = sc.fflush;
pub const malloc = sc.malloc;
pub const free = sc.free;
pub const _errno = sc._errno;
pub const errno = sc.errno;

pub const timeval = sock.timeval;
pub const socklen_t = sock.socklen_t;
pub const sockaddr = sock.sockaddr;
pub const AF = sock.AF;
pub const SOCK = sock.SOCK;
pub const SOL = sock.SOL;
pub const SO = sock.SO;
pub const SHUT = sock.SHUT;
pub const POLL = sock.POLL;
pub const pollfd = sock.pollfd;
pub const socket = sock.socket;
pub const socketpair = sock.socketpair;
pub const bind = sock.bind;
pub const listen = sock.listen;
pub const accept = sock.accept;
pub const connect = sock.connect;
pub const shutdown = sock.shutdown;
pub const setsockopt = sock.setsockopt;
pub const getsockname = sock.getsockname;
pub const getpeername = sock.getpeername;
pub const poll = sock.poll;

extern "c" fn _wopen(path: [*:0]const u16, flags: c_int, ...) c_int;
extern "c" fn _read(fd: c_int, buf: [*]u8, n: c_uint) c_int;
extern "c" fn _write(fd: c_int, buf: [*]const u8, n: c_uint) c_int;
extern "c" fn _close(fd: c_int) c_int;
extern "c" fn _lseeki64(fd: c_int, off: i64, whence: c_int) i64;
extern "c" fn _isatty(fd: c_int) c_int;
extern "c" fn _getpid() c_int;
extern "c" fn _wunlink(path: [*:0]const u16) c_int;
extern "c" fn _waccess(path: [*:0]const u16, mode: c_int) c_int;
pub fn dup(fd: fd_t) c_int {
    return _dup(fd);
}

pub fn dup2(oldfd: fd_t, newfd: fd_t) c_int {
    return _dup2(oldfd, newfd);
}

extern "c" fn _dup2(fd: c_int, other: c_int) c_int;

extern "c" fn _dup(fd: c_int) c_int;

pub const O = packed struct(u32) {
    ACCMODE: enum(u2) { RDONLY = 0, WRONLY = 1, RDWR = 2 } = .RDONLY,
    CREAT: bool = false,
    EXCL: bool = false,
    TRUNC: bool = false,
    APPEND: bool = false,
    NONBLOCK: bool = false,
    CLOEXEC: bool = false,
    NOFOLLOW: bool = false,
    DIRECTORY: bool = false,
    DIRECT: bool = false, // ignored: buffered reads on Windows
    _: u21 = 0,
};
pub const SEEK = struct {
    pub const SET = 0;
    pub const CUR = 1;
    pub const END = 2;
};
pub const F = struct {
    pub const GETFD = 1;
    pub const SETFD = 2;
    pub const DUPFD_CLOEXEC = 1030;
};
pub const FD_CLOEXEC = 1;
pub const X_OK = 1;

/// UTF-8 to a NUL-terminated UTF-16 path in `buf`.
fn wide(path: [*:0]const u8, buf: *[w.PATH_MAX_WIDE:0]u16) ?[*:0]const u16 {
    const n = std.unicode.wtf8ToWtf16Le(buf, std.mem.span(path)) catch return null;
    if (n >= buf.len) return null;
    buf[n] = 0;
    return buf[0..n :0];
}

pub fn open(path: [*:0]const u8, o: O, ...) callconv(.c) c_int {
    var wb: [w.PATH_MAX_WIDE:0]u16 = undefined;
    const tty = std.mem.eql(u8, std.mem.span(path), "/dev/tty");
    const p = wide(if (tty) "CONIN$" else path, &wb) orelse return -1;
    var f: c_int = @as(c_int, @backingInt(o.ACCMODE)) | 0x8000 | 0x0080; // _O_BINARY | _O_NOINHERIT
    if (o.CREAT) f |= 0x0100;
    if (o.TRUNC) f |= 0x0200;
    if (o.EXCL) f |= 0x0400;
    if (o.APPEND) f |= 0x0008;
    return _wopen(p, f, @as(c_int, 0o600));
}

// The fd calls take an int fd (socket or CRT) or a HANDLE (std.Io.File's, a child's pipe).
fn isHandle(comptime T: type) bool {
    return @typeInfo(T) == .pointer or @typeInfo(T) == .optional;
}

pub fn read(fd: anytype, buf: [*]u8, n: usize) isize {
    if (comptime isHandle(@TypeOf(fd))) return hread(fd, buf, n, null);
    if (sock.isSock(fd)) return sock.recv(fd, buf, n);
    return _read(fd, buf, @intCast(@min(n, 1 << 30)));
}

pub fn write(fd: anytype, buf: [*]const u8, n: usize) isize {
    if (comptime isHandle(@TypeOf(fd))) return hwrite(fd, buf, n, null);
    if (sock.isSock(fd)) return sock.send(fd, buf, n);
    return _write(fd, buf, @intCast(@min(n, 1 << 30)));
}

pub fn pread(fd: anytype, buf: [*]u8, n: usize, off: off_t) isize {
    return hread(handle(fd) orelse return -1, buf, n, @intCast(off));
}

pub fn pwrite(fd: anytype, buf: [*]const u8, n: usize, off: off_t) isize {
    return hwrite(handle(fd) orelse return -1, buf, n, @intCast(off));
}

pub fn close(fd: anytype) c_int {
    if (comptime isHandle(@TypeOf(fd))) return if (CloseHandle(fd) != 0) 0 else -1;
    if (sock.isSock(fd)) return sock.closesocket(fd);
    return _close(fd);
}

pub fn fsync(fd: anytype) c_int {
    return if (FlushFileBuffers(handle(fd) orelse return -1) != 0) 0 else -1;
}

fn handle(fd: anytype) ?*anyopaque {
    if (comptime isHandle(@TypeOf(fd))) return fd;
    const h = _get_osfhandle(fd);
    return if (h == -1) null else @ptrFromInt(@as(usize, @bitCast(h)));
}

const Overlapped = extern struct { internal: usize = 0, high: usize = 0, off: u64, event: ?*anyopaque = null };

fn hread(h: *anyopaque, buf: [*]u8, n: usize, off: ?u64) isize {
    var got: u32 = 0;
    var ov: Overlapped = .{ .off = off orelse 0 };
    if (ReadFile(h, buf, @intCast(@min(n, 1 << 30)), &got, if (off != null) &ov else null) == 0)
        return if (w.GetLastError() == .BROKEN_PIPE or w.GetLastError() == .HANDLE_EOF) 0 else -1;
    return got;
}

fn hwrite(h: *anyopaque, buf: [*]const u8, n: usize, off: ?u64) isize {
    var put: u32 = 0;
    var ov: Overlapped = .{ .off = off orelse 0 };
    if (WriteFile(h, buf, @intCast(@min(n, 1 << 30)), &put, if (off != null) &ov else null) == 0) return -1;
    return put;
}

extern "c" fn _get_osfhandle(fd: c_int) isize;
extern "kernel32" fn ReadFile(h: *anyopaque, buf: [*]u8, n: u32, got: *u32, ov: ?*Overlapped) callconv(.winapi) c_int;
extern "kernel32" fn WriteFile(h: *anyopaque, buf: [*]const u8, n: u32, put: *u32, ov: ?*Overlapped) callconv(.winapi) c_int;
extern "kernel32" fn FlushFileBuffers(h: *anyopaque) callconv(.winapi) c_int;

pub fn lseek(fd: fd_t, off: off_t, whence: c_int) off_t {
    return _lseeki64(fd, off, whence);
}
pub fn isatty(fd: fd_t) c_int {
    return @intFromBool(_isatty(fd) != 0);
}
pub fn getpid() pid_t {
    return _getpid();
}
pub fn getuid() u32 {
    return 0;
}
pub fn unlink(path: [*:0]const u8) c_int {
    var wb: [w.PATH_MAX_WIDE:0]u16 = undefined;
    return _wunlink(wide(path, &wb) orelse return -1);
}
/// X_OK means "exists" (Windows has no execute bit).
pub fn access(path: [*:0]const u8, mode: c_int) c_int {
    var wb: [w.PATH_MAX_WIDE:0]u16 = undefined;
    return _waccess(wide(path, &wb) orelse return -1, mode & 6);
}
pub fn fcntl(fd: fd_t, cmd: c_int, ...) callconv(.c) c_int {
    return switch (cmd) {
        F.GETFD => FD_CLOEXEC,
        F.DUPFD_CLOEXEC => _dup(fd),
        else => 0,
    };
}

/// HOME is %LOCALAPPDATA% (the data dir is %LOCALAPPDATA%\zinc, config.dataDirName).
pub fn getenv(name: [*:0]const u8) ?[*:0]u8 {
    if (std.mem.eql(u8, std.mem.span(name), "HOME")) return sc.getenv("LOCALAPPDATA");
    return sc.getenv(name);
}

/// cwd as UTF-8 (GetCurrentDirectoryW, converted back); null on failure.
pub fn getcwd(buf: [*]u8, size: usize) ?[*]u8 {
    var wb: [w.PATH_MAX_WIDE:0]u16 = undefined;
    const n = GetCurrentDirectoryW(wb.len, &wb);
    if (n == 0 or n >= wb.len) return null;
    const out_len = std.unicode.utf16LeToUtf8(buf[0..size], wb[0..n]) catch return null;
    if (out_len >= size) return null;
    buf[out_len] = 0;
    return buf;
}

/// Only _SC_CLK_TCK (2) is asked: 100 ticks a second (the CRT's CLOCKS_PER_SEC).
pub fn sysconf(name: c_int) c_long {
    return if (name == 2) 100 else -1;
}

extern "kernel32" fn GetCurrentDirectoryW(n: u32, buf: [*]u16) callconv(.winapi) u32;
extern "kernel32" fn GetModuleFileNameA(m: ?*anyopaque, buf: [*]u8, n: u32) callconv(.winapi) u32;

/// Only "/proc/self/exe" resolves (to the running .exe); the rest fail.
pub fn readlink(path: [*:0]const u8, buf: [*]u8, n: usize) isize {
    if (!std.mem.eql(u8, std.mem.span(path), "/proc/self/exe")) return -1;
    const got = GetModuleFileNameA(null, buf, @intCast(@min(n, std.math.maxInt(u32))));
    return if (got == 0 or got >= n) -1 else @intCast(got);
}

pub const clockid_t = enum(u8) { REALTIME, MONOTONIC };

pub fn clock_gettime(id: clockid_t, ts: *timespec) c_int {
    const t: u64 = switch (id) {
        .MONOTONIC => blk: {
            var f: i64 = 1;
            var q: i64 = 0;
            _ = QueryPerformanceFrequency(&f);
            _ = QueryPerformanceCounter(&q);
            break :blk @intCast(@as(u128, @intCast(q)) * std.time.ns_per_s / @as(u128, @intCast(f)));
        },
        .REALTIME => blk: {
            var ft: w.FILETIME = undefined;
            GetSystemTimePreciseAsFileTime(&ft);
            const v = (@as(u64, ft.dwHighDateTime) << 32) | ft.dwLowDateTime;
            break :blk (v - 116444736000000000) * 100; // 100 ns ticks since 1601
        },
    };
    ts.* = .{ .sec = @intCast(t / std.time.ns_per_s), .nsec = @intCast(t % std.time.ns_per_s) };
    return 0;
}
extern "kernel32" fn QueryPerformanceFrequency(f: *i64) callconv(.winapi) c_int;
extern "kernel32" fn QueryPerformanceCounter(q: *i64) callconv(.winapi) c_int;
extern "kernel32" fn GetSystemTimePreciseAsFileTime(ft: *w.FILETIME) callconv(.winapi) void;
extern "kernel32" fn Sleep(ms: u32) callconv(.winapi) void;

pub fn nanosleep(req: *const timespec, rem: ?*timespec) c_int {
    _ = rem;
    const ms = @as(u64, @intCast(req.sec)) * 1000 + @as(u64, @intCast(req.nsec)) / std.time.ns_per_ms;
    Sleep(@intCast(@min(ms, std.math.maxInt(u32) - 1)));
    return 0;
}

pub const RTLD = packed struct(u32) { LAZY: bool = false, NOW: bool = false, _: u30 = 0 };
extern "kernel32" fn LoadLibraryExA(name: [*:0]const u8, file: ?*anyopaque, flags: u32) callconv(.winapi) ?*anyopaque;
fn LoadLibraryA(name: [*:0]const u8) ?*anyopaque {
    return LoadLibraryExA(name, null, 0x1000); // LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
}
extern "kernel32" fn GetProcAddress(m: *anyopaque, name: [*:0]const u8) callconv(.winapi) ?*anyopaque;

/// The Linux library names map to their Windows DLLs; ".so.N" spellings fail.
pub fn dlopen(name: [*:0]const u8, _: RTLD) ?*anyopaque {
    const map = [_][2][:0]const u8{ .{ "libnvidia-ml.so", "nvml.dll" }, .{ "libcuda.so", "nvcuda.dll" } };
    const n = std.mem.span(name);
    for (map) |m| if (std.mem.eql(u8, n, m[0])) return LoadLibraryA(m[1].ptr);
    if (std.mem.endsWith(u8, n, ".dll")) return LoadLibraryA(name);
    return null;
}
pub fn dlsym(lib: ?*anyopaque, name: [*:0]const u8) ?*anyopaque {
    return GetProcAddress(lib orelse return null, name);
}

// Signals: none to catch here (Ctrl+C goes through SetConsoleCtrlHandler, shutdown.zig)
pub const SIG = struct {
    pub const DFL: ?Sigaction.handler_fn = null;
    pub const IGN: ?Sigaction.handler_fn = @ptrFromInt(1);
};
pub const SIGNAL = enum(c_int) { INT = 2, TERM = 15, PIPE = 13, HUP = 1, CHLD = 17, _ };
pub const SA = struct {
    pub const RESTART = 0;
};
pub const sigset_t = u32;
pub const Sigaction = extern struct {
    pub const handler_fn = *align(1) const fn (SIGNAL) callconv(.c) void;
    handler: extern union { handler: ?handler_fn },
    mask: sigset_t = 0,
    flags: c_uint = 0,
};
pub fn sigaction(_: SIGNAL, _: ?*const Sigaction, old: ?*Sigaction) c_int {
    if (old) |o| o.* = .{ .handler = .{ .handler = null } };
    return 0;
}

pub const rlimit = extern struct { cur: u64, max: u64 };
pub fn getrlimit(_: enum { MEMLOCK, NOFILE }, _: *rlimit) c_int {
    return -1;
}

/// No exec on Windows: callers fall back (`environ` is empty).
pub const environ: [*:null]const ?[*:0]const u8 = &[_:null]?[*:0]const u8{};
pub fn execve(_: [*:0]const u8, _: [*:null]const ?[*:0]const u8, _: [*:null]const ?[*:0]const u8) c_int {
    return -1;
}

extern "kernel32" fn OpenProcess(access: u32, inherit: c_int, pid: u32) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn TerminateProcess(h: *anyopaque, code: u32) callconv(.winapi) c_int;
extern "kernel32" fn GetExitCodeProcess(h: *anyopaque, code: *u32) callconv(.winapi) c_int;
extern "kernel32" fn CloseHandle(h: *anyopaque) callconv(.winapi) c_int;

/// Signal 0 asks whether `pid` runs; any other ends it (TerminateProcess: no graceful stop).
pub fn kill(pid: anytype, sig: SIGNAL) c_int {
    if (comptime isHandle(@TypeOf(pid))) return if (@backingInt(sig) == 0 or TerminateProcess(pid, 1) != 0) 0 else -1;
    const h = OpenProcess(if (@backingInt(sig) == 0) 0x1000 else 0x1001, 0, @bitCast(pid)) orelse return -1; // QUERY_LIMITED, + TERMINATE
    defer _ = CloseHandle(h);
    if (@backingInt(sig) == 0) {
        var code: u32 = 0;
        return if (GetExitCodeProcess(h, &code) != 0 and code == 259) 0 else -1; // STILL_ACTIVE
    }
    return if (TerminateProcess(h, 1) != 0) 0 else -1;
}

extern "kernel32" fn MoveFileExW(from: [*:0]const u16, to: [*:0]const u16, flags: u32) callconv(.winapi) c_int;

/// Replaces `to` like POSIX rename (MOVEFILE_REPLACE_EXISTING); fails while `to` is open.
pub fn rename(from: [*:0]const u8, to: [*:0]const u8) c_int {
    var a: [w.PATH_MAX_WIDE:0]u16 = undefined;
    var b: [w.PATH_MAX_WIDE:0]u16 = undefined;
    const fa = wide(from, &a) orelse return -1;
    const fb = wide(to, &b) orelse return -1;
    return if (MoveFileExW(fa, fb, 1) != 0) 0 else -1;
}

/// struct tm (9 ints on Windows) padded to the 11-field POSIX layout callers use.
pub const Tm = extern struct { sec: c_int, min: c_int, hour: c_int, mday: c_int, mon: c_int, year: c_int, wday: c_int, yday: c_int, isdst: c_int, gmtoff: c_long, zone: ?[*:0]const u8 };

extern "c" fn _localtime64_s(tm: *Tm, t: *const i64) c_int;

/// Windows has no localtime_r; _localtime64_s fills the first 9 fields (gmtoff/zone stay 0).
pub fn localtime_r(t: *const i64, tm: *Tm) ?*Tm {
    if (_localtime64_s(tm, t) != 0) return null;
    tm.gmtoff = 0;
    tm.zone = null;
    return tm;
}

extern "c" fn _putenv_s(name: [*:0]const u8, value: [*:0]const u8) c_int;
extern "kernel32" fn SetEnvironmentVariableA(name: [*:0]const u8, value: ?[*:0]const u8) callconv(.winapi) c_int;
extern "advapi32" fn SystemFunction036(buf: [*]u8, n: u32) callconv(.winapi) u8; // RtlGenRandom

/// The CRT's copy and the process block (what spawned children inherit).
pub fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int {
    if (overwrite == 0 and sc.getenv(name) != null) return 0;
    _ = SetEnvironmentVariableA(name, value);
    return _putenv_s(name, value);
}

pub fn getentropy(buf: [*]u8, n: usize) c_int {
    return if (n <= 256 and SystemFunction036(buf, @intCast(n)) != 0) 0 else -1;
}
