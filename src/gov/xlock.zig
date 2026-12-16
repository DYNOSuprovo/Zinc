//! The experts' lock while serve idles (docs/26 §5.1 item 5): munlock gives the pages back
//! to the kernel to reclaim if it must; relock is mlock2 ONFAULT (it faults nothing) plus a
//! background WILLNEED so evicted pages start coming back before the experts are read.
//! Under a cgroup floor instead of a lock, unlock lowers memory.min/low to 0 and relock
//! sets them back.
const std = @import("std");
const vmem = @import("../sys/vmem.zig");
const builtin = @import("builtin");
const linux = std.os.linux;
const prio = @import("prio.zig");
const Cg = @import("../sys/cgroup.zig").Cg;

pub const XLock = struct {
    bytes: []const u8,
    /// The floored cgroup and its floor (null: an mlock).
    cg: ?Cg = null,
    floor: u64 = 0,
    locked: std.atomic.Value(bool) = .init(true),
    unlocks: u64 = 0,
    relocks: u64 = 0,
    warm: ?std.Thread = null,

    pub fn unlock(x: *XLock) bool {
        if (!x.locked.load(.acquire)) return true;
        if (!(if (x.cg) |*g| g.setFloor(0) else munlock(x.bytes))) return false;
        x.locked.store(false, .release);
        x.unlocks += 1;
        return true;
    }

    /// Lock again; with `prefetch`, WILLNEED on a background thread (skip it under
    /// pressure: read-ahead then evicts other pages, docs/21).
    pub fn relock(x: *XLock, prefetch: bool) bool {
        if (x.locked.load(.acquire)) return true;
        if (!(if (x.cg) |*g| g.setFloor(x.floor) else lockOnFault(x.bytes))) return false;
        x.locked.store(true, .release);
        x.relocks += 1;
        if (prefetch) x.startWarm();
        return true;
    }

    fn startWarm(x: *XLock) void {
        if (x.warm) |t| t.join(); // the last one finished long ago, or soon will
        x.warm = std.Thread.spawn(.{}, willneed, .{x.bytes}) catch null;
    }

    pub fn deinit(x: *XLock) void {
        if (x.warm) |t| t.join();
        x.warm = null;
    }
};

fn willneed(b: []const u8) void {
    _ = prio.set(.background);
    const a = std.mem.alignBackward(usize, @intFromPtr(b.ptr), std.heap.page_size_min);
    vmem.madvise(@ptrFromInt(a), b.len + (@intFromPtr(b.ptr) - a), vmem.MADV.WILLNEED) catch {};
}

pub fn lockOnFault(b: []const u8) bool {
    if (builtin.os.tag != .linux) return false;
    return linux.errno(linux.mlock2(b.ptr, b.len, .{ .ONFAULT = true })) == .SUCCESS;
}

pub fn munlock(b: []const u8) bool {
    if (builtin.os.tag != .linux) return false;
    return linux.errno(linux.munlock(b.ptr, b.len)) == .SUCCESS;
}

/// VmLck from /proc/self/status, bytes.
fn vmLck(io: std.Io) ?u64 {
    var buf: [8192]u8 = undefined;
    const s = std.Io.Dir.cwd().readFile(io, "/proc/self/status", &buf) catch return null;
    const i = std.mem.indexOf(u8, s, "VmLck:") orelse return null;
    var it = std.mem.tokenizeAny(u8, s[i + 6 ..], " \t\n");
    return (std.fmt.parseInt(u64, it.next() orelse return null, 10) catch return null) * 1024;
}

test "unlock and relock a small buffer" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const io = std.testing.io;
    const len = 1 << 20; // under the default 8 MiB memlock limit
    const m = try vmem.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer vmem.munmap(m);
    const before = vmLck(io) orelse return error.SkipZigTest;
    if (!lockOnFault(m)) return error.SkipZigTest; // no memlock allowance here
    var x: XLock = .{ .bytes = m };
    defer x.deinit();
    try std.testing.expect(vmLck(io).? >= before + len);
    try std.testing.expect(x.unlock());
    try std.testing.expect(x.unlock()); // idempotent
    try std.testing.expectEqual(before, vmLck(io).?);
    @memset(m, 7); // still usable unlocked
    try std.testing.expect(x.relock(true));
    try std.testing.expect(vmLck(io).? >= before + len);
    try std.testing.expectEqual(@as(u8, 7), m[len - 1]);
    try std.testing.expectEqual(@as(u64, 1), x.unlocks);
    try std.testing.expectEqual(@as(u64, 1), x.relocks);
    try std.testing.expect(munlock(m));
}
