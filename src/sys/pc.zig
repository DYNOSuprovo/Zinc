//! `pc.c` is std.c on POSIX and a small int-fd shim over the CRT and Winsock on Windows.
const builtin = @import("builtin");

pub const c = if (builtin.os.tag == .windows) @import("win_c.zig") else @import("std").c;
pub const windows = builtin.os.tag == .windows;

/// A socket handle from std.Io.net as a `c.fd_t` (on Windows the SOCKET's value).
pub fn fdOf(h: anytype) c.fd_t {
    return if (windows) @intCast(@intFromPtr(h)) else h;
}

pub const Tm = if (windows) c.Tm else PosixTm;
const PosixTm = extern struct { sec: c_int, min: c_int, hour: c_int, mday: c_int, mon: c_int, year: c_int, wday: c_int, yday: c_int, isdst: c_int, gmtoff: c_long, zone: ?[*:0]const u8 };

/// localtime_r: the CRT's _localtime64_s on Windows, libc's elsewhere.
pub const localtime_r = if (windows) c.localtime_r else posix_localtime_r;

fn posix_localtime_r(t: *const i64, tm: *Tm) callconv(.c) ?*Tm {
    const impl = struct {
        extern "c" fn localtime_r(t: *const i64, tm: *Tm) ?*Tm;
    };
    return impl.localtime_r(t, tm);
}

const posix_c = struct {
    extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    extern "c" fn getentropy(buf: [*]u8, len: usize) c_int;
};
pub const setenv = if (windows) c.setenv else posix_c.setenv;
pub const getentropy = if (windows) c.getentropy else posix_c.getentropy;

/// Windows: escape sequences and UTF-8 on the console (no-op elsewhere or when redirected).
pub fn initConsole() void {
    if (!windows) return;
    const con = @import("win_con.zig");
    _ = con.enableVt(1);
    _ = con.enableVt(2);
}
