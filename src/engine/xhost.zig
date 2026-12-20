//! Page-locks (registers with the GPU driver) the expert RAM once, shared by every user of
//! the same bytes: the cache's fills copy straight from it, and xpf's prefill streaming
//! reads it. Registering a range twice fails, so a request inside a held range shares it.

const std = @import("std");
const hal = @import("../gpu/hal.zig");

const max_ranges = 4;

const Held = struct { r: []const u8, refs: usize };

var held: [max_ranges]?Held = @splat(null);
var mu: std.atomic.Mutex = .unlocked;

fn lock() void {
    while (!mu.tryLock()) std.atomic.spinLoopHint();
}

/// r is page-locked until the matching release (a held range around it is shared).
pub fn acquire(r: []const u8) bool {
    lock();
    defer mu.unlock();
    const lo = @intFromPtr(r.ptr);
    const hi = lo + r.len;
    for (&held) |*h| if (h.*) |*v| {
        const a = @intFromPtr(v.r.ptr);
        if (lo >= a and hi <= a + v.r.len) {
            v.refs += 1;
            return true;
        }
    };
    for (&held) |*h| if (h.* == null) {
        if (!hal.Backend.hostRegister(r)) return false;
        h.* = .{ .r = r, .refs = 1 };
        return true;
    };
    return false;
}

/// One acquire's end; the last one unregisters the range.
pub fn release(r: []const u8) void {
    lock();
    defer mu.unlock();
    const lo = @intFromPtr(r.ptr);
    const hi = lo + r.len;
    for (&held) |*h| if (h.*) |*v| {
        const a = @intFromPtr(v.r.ptr);
        if (lo >= a and hi <= a + v.r.len) {
            v.refs -= 1;
            if (v.refs == 0) {
                hal.Backend.hostUnregister(v.r);
                h.* = null;
            }
            return;
        }
    };
}

/// Ranges held now (tests).
pub fn count() usize {
    lock();
    defer mu.unlock();
    var n: usize = 0;
    for (held) |h| n += @intFromBool(h != null);
    return n;
}
