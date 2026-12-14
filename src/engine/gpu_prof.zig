//! ZINC_GPU_PROF=1: time every kernel with CUDA events (graphs off; each run of launches
//! queued behind a short spin, so none waits on the host) and print totals per kernel and
//! grid width (the width tells matrices apart) when the GPU closes. ZINC_GPU_PROF=2: graphs
//! stay on and each graph segment is timed whole (waited on by a copy, or beside the CPU).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;

const a = std.heap.c_allocator;
pub var on = false;
pub var segs = false;
/// A spin is queued ahead of this run of launches (cleared at each segment's end).
pub var primed = false;
var names: std.AutoHashMapUnmanaged(hal.Func, [*:0]const u8) = .empty;
const Tot = struct { ms: f64 = 0, n: u64 = 0 };
var tot: std.StringHashMapUnmanaged(Tot) = .empty;
const Rec = struct { key: []const u8, s: hal.Event, e: hal.Event };
var pend: std.ArrayList(Rec) = .empty;
var spare: std.ArrayList(hal.Event) = .empty;

pub fn init() void {
    const v = if (libc.getenv("ZINC_GPU_PROF")) |x| std.mem.span(x) else "";
    on = std.mem.eql(u8, v, "1");
    segs = std.mem.eql(u8, v, "2");
}

var next_shape: ?[2]usize = null;

/// The matrix of the next launch (matvecs share kernels, so their shape names them).
pub fn shape(rows: usize, cols: usize) void {
    next_shape = .{ rows, cols };
}

pub fn name(f: hal.Func, n: [*:0]const u8) void {
    names.put(a, f, n) catch {};
}

fn ev() hal.Event {
    return spare.pop() orelse B.createTimedEvent();
}

/// Around a launch: `before` returns a record to finish with `after`.
pub fn before(f: hal.Func, grid: [3]u32, s: hal.Stream) ?Rec {
    var buf: [96]u8 = undefined;
    const n = std.mem.span(names.get(f) orelse "?");
    defer next_shape = null;
    const k = (if (next_shape) |sh| std.fmt.bufPrint(&buf, "{s} {d}x{d}", .{ n, sh[0], sh[1] }) else std.fmt.bufPrint(&buf, "{s} x{d}", .{ n, grid[0] })) catch return null;
    const key = (tot.getKey(k)) orelse (a.dupe(u8, k) catch return null);
    const r: Rec = .{ .key = key, .s = ev(), .e = ev() };
    B.recordEvent(r.s, s) catch return null;
    return r;
}

/// Around a graph segment's launch (ZINC_GPU_PROF=2).
pub fn segBefore(s: hal.Stream) ?Rec {
    const r: Rec = .{ .key = "", .s = ev(), .e = ev() };
    B.recordEvent(r.s, s) catch return null;
    return r;
}

pub fn segAfter(r: ?Rec, waited: bool, s: hal.Stream) void {
    var rec = r orelse return;
    const k = if (waited) "graph segment, waited on" else "graph segment, beside the CPU";
    rec.key = tot.getKey(k) orelse k;
    after(rec, s);
}

pub fn after(r: ?Rec, s: hal.Stream) void {
    const rec = r orelse return;
    B.recordEvent(rec.e, s) catch return;
    pend.append(a, rec) catch {};
}

/// After the stream synced: add up what finished.
pub fn collect() void {
    for (pend.items) |r| {
        const g = tot.getOrPut(a, r.key) catch continue;
        if (!g.found_existing) g.value_ptr.* = .{};
        g.value_ptr.ms += B.elapsedMs(r.s, r.e);
        g.value_ptr.n += 1;
        spare.appendSlice(a, &.{ r.s, r.e }) catch {};
    }
    pend.clearRetainingCapacity();
}

pub fn report() void {
    if (!on or tot.count() == 0) return;
    collect();
    const Row = struct { k: []const u8, t: Tot };
    var rows: std.ArrayList(Row) = .empty;
    defer rows.deinit(a);
    var all: f64 = 0;
    var it = tot.iterator();
    while (it.next()) |kv| {
        rows.append(a, .{ .k = kv.key_ptr.*, .t = kv.value_ptr.* }) catch return;
        all += kv.value_ptr.ms;
    }
    std.mem.sort(Row, rows.items, {}, struct {
        fn lt(_: void, x: Row, y: Row) bool {
            return x.t.ms > y.t.ms;
        }
    }.lt);
    std.debug.print("GPU kernels: {d:.1} ms in all\n", .{all});
    for (rows.items[0..@min(30, rows.items.len)]) |r| {
        std.debug.print("  {d:>8.1} ms {d:>4.1}% {d:>8} calls {d:>6.1} us  {s}\n", .{ r.t.ms, 100 * r.t.ms / all, r.t.n, 1000 * r.t.ms / @as(f64, @floatFromInt(r.t.n)), r.k });
    }
}

pub const Entry = struct { k: []const u8, t: Tot };

/// The totals so far, slowest first (caller frees).
pub fn entries(al: std.mem.Allocator) ![]Entry {
    var out = try al.alloc(Entry, tot.count());
    var it = tot.iterator();
    var i: usize = 0;
    while (it.next()) |kv| : (i += 1) out[i] = .{ .k = kv.key_ptr.*, .t = kv.value_ptr.* };
    std.mem.sort(Entry, out, {}, struct {
        fn lt(_: void, x: Entry, y: Entry) bool {
            return x.t.ms > y.t.ms;
        }
    }.lt);
    return out;
}

/// Forget the totals (keys stay allocated).
pub fn reset() void {
    var it = tot.valueIterator();
    while (it.next()) |v| v.* = .{};
}
