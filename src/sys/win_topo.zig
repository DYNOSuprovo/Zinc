//! Windows CPU topology: cores and L3 (CCD) groups from GetLogicalProcessorInformationEx,
//! CPUs numbered across processor groups in group order (as hw_probe_win.c pins).
const std = @import("std");

const GroupAffinity = extern struct { mask: usize, group: u16, reserved: [3]u16 };
const k = struct {
    extern "kernel32" fn GetLogicalProcessorInformationEx(rel: u32, buf: ?[*]u8, len: *u32) callconv(.winapi) c_int;
    extern "kernel32" fn GetActiveProcessorGroupCount() callconv(.winapi) u16;
    extern "kernel32" fn GetActiveProcessorCount(g: u16) callconv(.winapi) u32;
    extern "kernel32" fn SetThreadGroupAffinity(t: *anyopaque, ga: *const GroupAffinity, old: ?*GroupAffinity) callconv(.winapi) c_int;
    extern "kernel32" fn GetCurrentThread() callconv(.winapi) *anyopaque;
};

/// The first global CPU number of group `g`.
fn base(g: u16) usize {
    var n: usize = 0;
    for (0..g) |i| n += k.GetActiveProcessorCount(@intCast(i));
    return n;
}

/// Each core's (rel 0) or L3 cache's (rel 2, level 3) CPUs as global numbers; at most `out.len`.
pub fn sets(comptime Mask: type, rel: u32, out: []Mask) usize {
    var buf: [64 << 10]u8 align(8) = undefined;
    var len: u32 = buf.len;
    if (k.GetLogicalProcessorInformationEx(rel, &buf, &len) == 0) return 0;
    var n: usize = 0;
    var off: usize = 0;
    while (off + 8 <= len and n < out.len) {
        const r = buf[off..];
        const size = std.mem.readInt(u32, r[4..8], .little);
        if (size == 0) break;
        defer off += size;
        // core: group count at 30, masks at 32; cache: level at 8, count at 38 (0 before
        // Windows 11), masks at 40
        if (rel == 2 and r[8] != 3) continue;
        const ga_off: usize = if (rel == 0) 32 else 40;
        const count: usize = @max(1, std.mem.readInt(u16, if (rel == 0) r[30..32] else r[38..40], .little));
        var m: Mask = .empty;
        for (0..count) |i| {
            const at = ga_off + i * @sizeOf(GroupAffinity);
            const mask = std.mem.readInt(usize, r[at..][0..8], .little);
            const g = std.mem.readInt(u16, r[at + 8 ..][0..2], .little);
            const b = base(g);
            for (0..64) |bit| if (mask >> @intCast(bit) & 1 != 0 and b + bit < Mask.bit_length) m.set(b + bit);
        }
        if (m.count() > 0) {
            out[n] = m;
            n += 1;
        }
    }
    return n;
}

/// Pin the calling thread to the CPUs of `m` in its first CPU's group.
pub fn pin(m: anytype) bool {
    const first = m.findFirstSet() orelse return false;
    var g: u16 = 0;
    var b: usize = 0;
    while (g < k.GetActiveProcessorGroupCount()) : (g += 1) {
        const n = k.GetActiveProcessorCount(g);
        if (first < b + n) break;
        b += n;
    }
    var mask: usize = 0;
    var it = m.iterator(.{});
    while (it.next()) |c| if (c >= b and c < b + 64) {
        mask |= @as(usize, 1) << @intCast(c - b);
    };
    const ga: GroupAffinity = .{ .mask = mask, .group = g, .reserved = .{ 0, 0, 0 } };
    return k.SetThreadGroupAffinity(k.GetCurrentThread(), &ga, null) != 0;
}
