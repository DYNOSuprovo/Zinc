//! The Windows console: VT colors, raw input, size, waiting for keys, Ctrl+C.
const std = @import("std");

const H = *anyopaque;
const k = struct {
    extern "kernel32" fn GetStdHandle(n: u32) callconv(.winapi) ?H;
    extern "kernel32" fn GetConsoleMode(h: H, m: *u32) callconv(.winapi) c_int;
    extern "kernel32" fn SetConsoleMode(h: H, m: u32) callconv(.winapi) c_int;
    extern "kernel32" fn SetConsoleOutputCP(cp: u32) callconv(.winapi) c_int;
    extern "kernel32" fn SetConsoleCtrlHandler(f: ?*const fn (u32) callconv(.winapi) c_int, add: c_int) callconv(.winapi) c_int;
    extern "kernel32" fn GetConsoleScreenBufferInfo(h: H, i: *[22]u8) callconv(.winapi) c_int;
    extern "kernel32" fn WaitForSingleObject(h: H, ms: u32) callconv(.winapi) u32;
    extern "kernel32" fn PeekConsoleInputW(h: H, r: *[20]u8, n: u32, got: *u32) callconv(.winapi) c_int;
    extern "kernel32" fn GetTickCount64() callconv(.winapi) u64;
    extern "kernel32" fn Sleep(ms: u32) callconv(.winapi) void;
    extern "kernel32" fn ReadConsoleInputW(h: H, r: *[20]u8, n: u32, got: *u32) callconv(.winapi) c_int;
};

/// fd 0, 1, 2 to the console handle.
fn std_handle(fd: c_int) ?H {
    const n: u32 = switch (fd) {
        0 => @bitCast(@as(i32, -10)),
        1 => @bitCast(@as(i32, -11)),
        else => @bitCast(@as(i32, -12)),
    };
    const h = k.GetStdHandle(n) orelse return null;
    return if (@intFromPtr(h) == std.math.maxInt(usize)) null else h;
}

pub fn mode(fd: c_int) ?u32 {
    var m: u32 = 0;
    return if (k.GetConsoleMode(std_handle(fd) orelse return null, &m) != 0) m else null;
}

pub fn setMode(fd: c_int, m: u32) bool {
    return k.SetConsoleMode(std_handle(fd) orelse return false, m) != 0;
}

/// Escape sequences on (ENABLE_VIRTUAL_TERMINAL_PROCESSING) and UTF-8 output.
pub fn enableVt(fd: c_int) bool {
    const m = mode(fd) orelse return false;
    _ = k.SetConsoleOutputCP(65001);
    return setMode(fd, m | 0x0004);
}

/// Input as VT bytes: no line editing, echo or Ctrl+C processing. Returns the old mode.
pub fn rawIn() ?u32 {
    const m = mode(0) orelse return null;
    const raw = (m & ~@as(u32, 0x0001 | 0x0002 | 0x0004)) | 0x0200; // -PROCESSED -LINE -ECHO +VT
    return if (setMode(0, raw)) m else null;
}

pub fn width(fd: c_int) usize {
    var i: [22]u8 align(4) = undefined;
    if (k.GetConsoleScreenBufferInfo(std_handle(fd) orelse return 80, &i) == 0) return 80;
    const left = std.mem.readInt(i16, i[10..12], .little);
    const right = std.mem.readInt(i16, i[14..16], .little);
    return if (right > left) @intCast(right - left + 1) else 80;
}

/// Wait up to `ms` (-1: forever) for a key on stdin; other console events are dropped.
/// A pipe or file counts as ready.
pub fn waitKey(ms: i32) bool {
    const h = std_handle(0) orelse return true;
    if (mode(0) == null) return true;
    const t0 = @as(i64, @intCast(k.GetTickCount64()));
    while (true) {
        const left: i64 = if (ms < 0) -1 else ms - (@as(i64, @intCast(k.GetTickCount64())) - t0);
        if (ms >= 0 and left < 0) return false;
        if (k.WaitForSingleObject(h, if (left < 0) 0xFFFFFFFF else @intCast(left)) != 0) return false;
        var r: [20]u8 align(4) = undefined;
        var got: u32 = 0;
        if (k.PeekConsoleInputW(h, &r, 1, &got) == 0 or got == 0) continue;
        const key = std.mem.readInt(u16, r[0..2], .little) == 1;
        const down = std.mem.readInt(i32, r[4..8], .little) != 0;
        const vk = std.mem.readInt(u16, r[10..12], .little);
        if (key and down and (vk < 0x10 or vk > 0x12)) return true; // not Shift/Ctrl/Alt alone
        _ = k.ReadConsoleInputW(h, &r, 1, &got);
    }
}

/// Ctrl+C, Ctrl+Break, closing the window, logoff, shutdown all call `f`; on the last
/// three Windows ends the process when the handler returns, so it waits `hold_ms` first.
pub fn onCtrl(f: ?*const fn () void, hold_ms: u32) void {
    handler = f;
    hold = hold_ms;
    _ = k.SetConsoleCtrlHandler(route, @intFromBool(f != null));
}

var handler: ?*const fn () void = null;
var hold: u32 = 0;

fn route(ev: u32) callconv(.winapi) c_int {
    const f = handler orelse return 0;
    f();
    if (ev >= 2) k.Sleep(hold);
    return 1;
}
