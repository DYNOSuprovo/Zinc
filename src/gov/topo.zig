//! Physical cores from /sys/devices/system/cpu/cpu*/topology/thread_siblings_list, and
//! pinning a thread to one core's SMT siblings (ZINC_PIN, pool.zig).
const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const win = builtin.os.tag == .windows;
const wt = @import("../sys/win_topo.zig");

pub const max_cpus = 256;
pub const Mask = std.bit_set.StaticBitSet(max_cpus);

/// "0,8", "2-3" or "0-1,8-9" as a set of CPUs.
pub fn parseList(text: []const u8) ?Mask {
    var m = Mask.empty;
    var parts = std.mem.tokenizeAny(u8, text, ", \n");
    while (parts.next()) |p| {
        const dash = std.mem.indexOfScalar(u8, p, '-');
        const a = std.fmt.parseInt(usize, p[0 .. dash orelse p.len], 10) catch return null;
        const b = if (dash) |d| std.fmt.parseInt(usize, p[d + 1 ..], 10) catch return null else a;
        if (b < a or b >= max_cpus) return null;
        for (a..b + 1) |c| m.set(c);
    }
    return if (m.count() == 0) null else m;
}

/// Each physical core's siblings that this process may run on (taskset, cpuset), in order of
/// their first CPU; at most `out.len`.
pub fn cores(io: std.Io, out: []Mask) usize {
    if (win) return wt.sets(Mask, 0, out);
    const Sys = struct {
        io: std.Io,
        fn of(s: @This(), c: usize) ?Mask {
            var pbuf: [96]u8 = undefined;
            const path = std.fmt.bufPrint(&pbuf, "/sys/devices/system/cpu/cpu{d}/topology/thread_siblings_list", .{c}) catch return null;
            var buf: [128]u8 = undefined;
            return parseList(std.Io.Dir.cwd().readFile(s.io, path, &buf) catch return null);
        }
    };
    return coresIn(allowed(), out, Sys{ .io = io });
}

/// cores with the allowed CPUs `ok` and each CPU's siblings from `sib.of(c)`.
fn coresIn(ok: Mask, out: []Mask, sib: anytype) usize {
    var n: usize = 0;
    var seen = Mask.empty;
    var it = ok.iterator(.{});
    while (it.next()) |c| {
        if (seen.isSet(c) or n == out.len) continue;
        const m = sib.of(c) orelse continue;
        seen.setUnion(m);
        out[n] = m.intersectWith(ok); // a pinned thread stays inside the inherited mask
        n += 1;
    }
    return n;
}

/// The CPUs this process may run on; the first getCpuCount() if the kernel will not say.
fn allowed() Mask {
    var m = Mask.empty;
    if (builtin.os.tag == .linux) {
        var set = std.mem.zeroes(linux.cpu_set_t); // the kernel fills only its mask's bytes
        if (linux.errno(linux.sched_getaffinity(0, @sizeOf(linux.cpu_set_t), &set)) == .SUCCESS) {
            for (0..max_cpus) |c| if (set[c / @bitSizeOf(usize)] >> @intCast(c % @bitSizeOf(usize)) & 1 != 0) m.set(c);
            if (m.count() > 0) return m;
        }
    }
    for (0..@min(std.Thread.getCpuCount() catch 0, max_cpus)) |c| m.set(c);
    return m;
}

/// Pin the calling thread to `m`; false if refused.
pub fn pin(m: Mask) bool {
    if (win) return wt.pin(m);
    if (builtin.os.tag != .linux) return false;
    var set = std.mem.zeroes(linux.cpu_set_t);
    var it = m.iterator(.{});
    while (it.next()) |c| set[c / @bitSizeOf(usize)] |= @as(usize, 1) << @intCast(c % @bitSizeOf(usize));
    linux.sched_setaffinity(0, &set) catch return false;
    return true;
}

/// The CPUs sharing each L3 cache (a CCD on Zen); at most `out.len`.
pub fn l3(io: std.Io, out: []Mask) usize {
    if (win) return wt.sets(Mask, 2, out);
    var n: usize = 0;
    var seen = Mask.empty;
    const cpus = std.Thread.getCpuCount() catch return 0;
    for (0..@min(cpus, max_cpus)) |c| {
        if (seen.isSet(c) or n == out.len) continue;
        var pbuf: [96]u8 = undefined;
        const path = std.fmt.bufPrint(&pbuf, "/sys/devices/system/cpu/cpu{d}/cache/index3/shared_cpu_list", .{c}) catch continue;
        var buf: [128]u8 = undefined;
        const m = parseList(std.Io.Dir.cwd().readFile(io, path, &buf) catch continue) orelse continue;
        seen.setUnion(m);
        out[n] = m;
        n += 1;
    }
    return n;
}

pub fn first(m: Mask) Mask {
    var one = Mask.empty;
    one.set(m.findFirstSet().?);
    return one;
}

test "sibling lists from fixture files" {
    const t = std.testing;
    const a = parseList(@embedFile("testdata/siblings_comma")).?;
    try t.expect(a.isSet(0) and a.isSet(8) and a.count() == 2);
    const b = parseList(@embedFile("testdata/siblings_range")).?;
    try t.expect(b.isSet(2) and b.isSet(3) and b.count() == 2);
    try t.expectEqual(@as(usize, 4), parseList("0-1,8-9").?.count());
    try t.expect(parseList("3-1") == null);
    try t.expect(parseList("x") == null);
    try t.expectEqual(@as(usize, 1), first(a).count());
    var cs: [max_cpus]Mask = undefined;
    const groups = l3(t.io, &cs);
    for (cs[0..groups]) |m| try t.expect(m.count() > 0);
    const n = cores(t.io, &cs);
    if (n == 0) return; // no sysfs here
    var all = Mask.empty;
    for (cs[0..n]) |m| {
        try t.expect(all.intersectWith(m).count() == 0); // cores are disjoint
        all.setUnion(m);
    }
}

test "cores stay inside the allowed CPUs (taskset -c 8-15 on 8 cores x 2 threads)" {
    const t = std.testing;
    const Fake = struct {
        fn of(_: @This(), c: usize) ?Mask {
            if (c >= 16) return null; // no such CPU
            var m = Mask.empty;
            m.set(c % 8);
            m.set(c % 8 + 8);
            return m;
        }
    };
    var ok = Mask.empty;
    for (8..16) |c| ok.set(c);
    var cs: [max_cpus]Mask = undefined;
    const n = coresIn(ok, &cs, Fake{});
    try t.expectEqual(@as(usize, 8), n);
    for (cs[0..n], 8..) |m, c| try t.expect(m.count() == 1 and m.isSet(c));
    // every CPU allowed: both siblings, cores in order
    try t.expectEqual(@as(usize, 8), coresIn(Mask.full, &cs, Fake{}));
    try t.expect(cs[3].count() == 2 and cs[3].isSet(3) and cs[3].isSet(11));
}
